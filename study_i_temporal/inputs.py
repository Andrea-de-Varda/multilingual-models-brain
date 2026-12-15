"""Verify earlier snapshots and join word/sentence annotations by stable ID."""

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from study_i_common.io import digest
from study_i_common.configs import POSITIVITY, exact_local_file
from study_i_common.runs import ACTIVE, upstream
from study_i_pos.alignment import CONTENT, LANGUAGES, LEXICAL
from study_i_valence.contextual.data import Sentence, inventory, read_csv
from study_i_valence.positivity_probe import embeddings
from study_i_valence.positivity_probe.inputs import keyed, proxy, sentence_keys
from study_i_valence.snapshot import SNAPSHOT_FILES, WORD_FIELDS, load_snapshot

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "annotations/study_i"
VALENCE = PHASE1 / "valence"
LOCAL = VALENCE / ".local/temporal"
PUBLIC = PHASE1 / "temporal"
METHODS = {"val4": "VAL-4", "val5": "VAL-5", "xlmr": "VAL-7D", "mbert": "VAL-7E"}
POS_WARNINGS = {"mr": "external_pos_both_thresholds_failed", "ta": "external_pos_both_thresholds_failed",
                "vi": "vietnamese_word_boundary_warning"}


@dataclass(frozen=True)
class Score:
    """Keep unavailable values distinct from valid neutral values."""

    value: float | None
    status: str


@dataclass
class Frozen:
    """Fully joined frozen annotations and the provenance measured at load time."""

    sources: dict[str, list[dict]]
    words: dict[str, list[dict]]
    sentences: list[Sentence]
    lexical: dict[tuple[str, str], Score]
    scores: dict[str, dict[tuple[str, str], Score]]
    language_quality: dict[str, dict]
    provenance: dict


def load_json(path: Path) -> dict:
    """Read an immutable UTF-8 manifest."""
    return json.loads(path.read_text(encoding="utf-8"))


def score_value(value: str, bounds: tuple[float, float]) -> float | None:
    """Validate the frozen rating scale without imputing a missing score."""
    if value == "":
        return None
    result = float(value)
    if not math.isfinite(result) or not bounds[0] <= result <= bounds[1]:
        raise ValueError(f"Score outside {bounds}: {value!r}")
    return result


def verify_word_timing(word: dict, sources: dict[str, dict], resolved: list[dict]) -> None:
    """Require the original inherited min-start/max-end timestamps for every mapped word."""
    if not resolved:
        if word["start"] or word["end"] or word["mapping_status"] == "mapped":
            raise ValueError(f"Word lacks resolved links: {word['word_id']}")
        return
    rows = [sources[link["source_row_id"]] for link in resolved]
    expected = min(float(row["start"]) for row in rows), max(float(row["end"]) for row in rows)
    actual = float(word["start"]), float(word["end"])
    split = any(link["relationship"] in ("one_row_to_many_words", "many_to_many") for link in resolved)
    merged = len(rows) > 1
    if actual != expected or word["mapping_status"] != "mapped" or (word["approximate_timing"] == "True") != (split or merged):
        raise ValueError(f"Frozen word timing or mapping differs: {word['word_id']}")


def load_lexical(path: Path, expected: str, words: dict[str, list[dict]]) -> dict[tuple[str, str], Score]:
    """Join VAL-2 by language/word ID and verify full word and lookup identity."""
    if not path.is_file():
        return {}
    if digest(path) != expected:
        raise ValueError("Frozen VAL-2 export hash mismatch")
    lexical = keyed(read_csv(path), ("language", "word_id"))
    originals = keyed((word for group in words.values() for word in group), ("language", "word_id"))
    if lexical.keys() != originals.keys():
        raise ValueError("VAL-2 and Phase 1 word IDs differ")
    result = {}
    for key, word in originals.items():
        local = lexical[key]
        if (any(word[field] != local[field] for field in WORD_FIELDS)
                or json.loads(local["source_row_ids"]) != [int(x) for x in word["source_row_ids"]]
                or (word["upos"] in LEXICAL) != (local["eligible"] == "True")
                or (word["upos"] in CONTENT) != (local["content_word"] == "True")):
            raise ValueError(f"VAL-2 word identity differs: {key}")
        value = score_value(local["fallback_normalized_valence"], (-1, 1))
        status = local["fallback_status"]
        if (value is not None) != (status in {"surface_match", "lemma_match"}):
            raise ValueError(f"VAL-2 score availability mismatch: {key}")
        result[key] = Score(value, status)
    return result


def verify_sentence_row(row: dict, sentence: Sentence) -> None:
    """Check original text and interval on joined sentence exports."""
    if (row["text"], float(row["start"]), float(row["end"])) != (sentence.text, sentence.start, sentence.end):
        raise ValueError(f"Frozen sentence identity differs: {sentence.language}/{sentence.sentence_id}")


def load_polarity(path: Path, expected: str, sentences: dict, manifest: dict) -> dict[str, dict]:
    """Check Cardiff/NLLB provenance and recreate the original probability contrast."""
    if not path.is_file():
        return {"val4": {}, "val5": {}}
    if digest(path) != expected:
        raise ValueError("Frozen contextual sentence export hash mismatch")
    table = keyed(read_csv(path), ("language", "sentence_id", "method"))
    result = {}
    if set(table) != {key + (m,) for key in sentences for m in ("VAL-4", "VAL-5")}:
        raise ValueError("VAL-4/VAL-5 sentence keys differ from Phase 1")
    for name in ("val4", "val5"):
        result[name] = {}
        for key, sentence in sentences.items():
            row = table[key + (METHODS[name],)]
            verify_sentence_row(row, sentence)
            if (row["sentiment_revision"] != manifest["models"]["cardiff"]["revision"]
                    or (name == "val5" and row["translation_status"] == "ok" and
                        row["translation_revision"] != manifest["models"]["nllb"]["revision"])):
                raise ValueError(f"Contextual model provenance differs: {key}/{name}")
            value = proxy(row)
            result[name][key] = Score(value if math.isfinite(value) else None, row["status"])
    return result


def load_positivity(path: Path, local: Path, public: Path, manifest: dict,
                    sentences: dict) -> tuple[dict[str, dict], dict]:
    """Verify VAL-7 predictions, revisions and selected Ridge configuration."""
    result = {"xlmr": {}, "mbert": {}}
    evidence = {}
    if not path.is_file():
        return result, evidence
    selection = POSITIVITY / "selected_configurations.json"
    if (digest(selection) != manifest["selection_sha256"]
            or digest(POSITIVITY / "benchmark_split.csv") != manifest["split_sha256"]):
        raise ValueError("Frozen VAL-7 configuration or split hash differs")
    choices = {row["method"]: row for row in load_json(selection)["selected"]}
    table = keyed(read_csv(path), ("language", "sentence_id", "method"))
    keys = {key for key in table if key[-1] in (METHODS["xlmr"], METHODS["mbert"])}
    if keys != {key + (method,) for key in sentences for method in (METHODS["xlmr"], METHODS["mbert"])}:
        raise ValueError("Frozen positivity sentence keys differ from Phase 1")
    fitted_file = local / "fitted_regressors.joblib"
    fits = None
    if fitted_file.is_file():
        import joblib

        payload = joblib.load(fitted_file)  # Original local artifact written by VAL-7.
        if payload["configuration_sha256"] != manifest["selection_sha256"]:
            raise ValueError("Frozen VAL-7 fitted artifact does not match selection")
        fits = payload["models"]
        evidence["fitted_regressors_sha256"] = digest(fitted_file)
    for name in result:
        method = METHODS[name]
        choice, model = choices[method], manifest["models"][method]
        raws = []
        for key, sentence in sentences.items():
            row = table[key + (method,)]
            verify_sentence_row(row, sentence)
            if (row["model"], row["revision"], row["layer"], row["alpha"]) != (
                    model["model"], model["revision"], str(choice["layer"]), str(choice["alpha"])):
                raise ValueError(f"VAL-7 transfer settings differ at {key}/{method}")
            value = score_value(row["prediction"], (1, 7))
            raw = float(row["raw_prediction"]) if row["raw_prediction"] else None
            valid_status = (value is not None) == (row["status"] == "ok") and (raw is None) == (value is None)
            valid_value = raw is None or (math.isfinite(raw) and float(np.clip(raw, 1, 7)) == value
                                          and (raw != value) == (row["clipped"] == "True"))
            if not valid_status or not valid_value:
                raise ValueError(f"VAL-7 bounded/unavailable prediction differs: {key}/{method}")
            raws.append(np.nan if raw is None else raw)
            result[name][key] = Score(value, row["status"])
        cache = local / "embeddings" / (model["cache_key"] + ".npz")
        if fits is None or not cache.is_file():
            evidence[method] = "verified against sentence identity, model revision and selected configuration only"
            continue
        with np.load(cache, allow_pickle=False) as archive:
            if json.loads(archive["provenance"].item()) != model:
                raise ValueError(f"Frozen pooled cache provenance differs: {method}")
            start = manifest["benchmark_count"]
            x = archive["vectors"][start:start + len(sentences), embeddings.LAYERS.index(choice["layer"])]
        valid = np.isfinite(x).all(axis=1)
        expected = np.full(len(sentences), np.nan)
        expected[valid] = fits[method].predict(x[valid].astype(np.float64))
        np.testing.assert_allclose(raws, expected, rtol=0, atol=1e-10, equal_nan=True)
        evidence[method] = {"cache_sha256": digest(cache), "raw_predictions_reproduced": int(valid.sum()),
                            "layer": choice["layer"], "alpha": choice["alpha"], "revision": model["revision"]}
    return result, evidence


def load() -> Frozen:
    """Verify the complete annotation chain and fingerprint inputs before aggregation."""
    phase1 = upstream("pos", PHASE1, *SNAPSHOT_FILES, "run_manifest.json", private=True)
    lexical_reports = upstream("lexical", VALENCE/"full", "valence_run_manifest.json","valence_summary.csv")
    validation_reports = upstream("validation", VALENCE/"validation", "validation_manifest.json","criteria.csv")
    lexical_manifest = lexical_reports / "valence_run_manifest.json"
    audit_path = validation_reports / "validation_manifest.json"
    contextual_manifest = upstream("contextual", VALENCE/"contextual/full", "contextual_run_manifest.json")/"contextual_run_manifest.json"
    positivity_public = upstream("positivity", VALENCE/"positivity_probe", "run_manifest.json")
    positivity_manifest = positivity_public / "run_manifest.json"
    lexical_meta, context_meta, positivity_meta = map(load_json, (lexical_manifest, contextual_manifest, positivity_manifest))
    frozen = load_snapshot(phase1)
    if frozen.errors or frozen.hashes != lexical_meta["phase1_input_sha256"]:
        raise ValueError(f"Invalid Phase 1 snapshot: {frozen.errors}")
    sentences, reconstruction = inventory(phase1, lexical_manifest)
    if (reconstruction != context_meta["inventory"] or reconstruction != positivity_meta["inventory"]
            or digest(contextual_manifest) != positivity_meta["contextual_manifest_sha256"]):
        raise ValueError("Earlier sentence inventories disagree")
    reconstruction_hash = embeddings.json_hash([
        [s.language, s.sentence_id, s.text, s.char_start, s.char_end, s.start, s.end, s.source_row_ids] for s in sentences])
    if reconstruction_hash != positivity_meta["reconstructed_sentences_sha256"]:
        raise ValueError("Reconstructed sentence content, time or source IDs differ")
    sentence_map = {(s.language, str(s.sentence_id)): s for s in sentences}
    sources = defaultdict(list)
    words = defaultdict(list)
    links = defaultdict(list)
    for row in read_csv(phase1 / "source_rows.csv"):
        if row["in_scanned_window"] == "True":
            sources[row["language"]].append(row)
    for row in read_csv(phase1 / "word_source_links.csv"):
        if row["relationship"] != "ambiguous_candidate":
            links[row["language"], row["word_id"]].append(row)
    phase1_manifest = load_json(phase1 / "run_manifest.json")
    source_hashes = {}
    for language, data in frozen.languages.items():
        original = ROOT / "transcribed" / phase1_manifest["languages"][language]["input"]
        source_hashes[language] = phase1_manifest["languages"][language]["source_sha256"]
        exact_local_file(original, source_hashes[language], PHASE1/".cache/exact")
        index = {row["source_row_id"]: row for row in sources[language]}
        for word in data.words:
            resolved = links[language, word["word_id"]]
            verify_word_timing(word, index, resolved)
            relationships = {link["relationship"] for link in resolved}
            words[language].append(word | {
                "source_row_ids": data.associations.get(word["word_id"], []),
                "split": bool(relationships & {"one_row_to_many_words", "many_to_many"}),
                "merged": len(resolved) > 1,
            })
    local = VALENCE / ".local"
    def available(experiment: str, legacy: Path, name: str) -> Path:
        directory = upstream(experiment, legacy, private=True, optional=True)
        if (directory/name).is_file():
            return upstream(experiment, legacy, name, private=True)/name
        return directory/name
    lexical_path = available("lexical", local/"full", "lexical_valence.csv")
    sentences_path = available("contextual", local/"contextual/full", "sentences.csv")
    polar_path = available("contextual", local/"contextual/full", "contextual_valence.csv")
    positivity_path = available("positivity", local/"positivity_probe", "transfer_predictions.csv")
    lexical_hash = load_json(audit_path)["phase2_integrity"]["word_sha256"]
    audit = load_json(audit_path)["phase2_integrity"]
    if audit["phase2_manifest_sha256"] != digest(lexical_manifest):
        raise ValueError("Selected VAL-3 run was produced from a different lexical snapshot")
    if lexical_hash != context_meta["lexical_provenance"]:
        raise ValueError("Previous VAL-2 integrity references disagree")
    lexical = load_lexical(lexical_path, lexical_hash, words)
    context_hashes = positivity_meta["contextual_local_sha256"]
    if sentences_path.is_file():
        if digest(sentences_path) != context_hashes[sentences_path.name]:
            raise ValueError("Frozen reconstructed sentence CSV hash differs")
        sentence_keys(sentences, read_csv(sentences_path))
    scores = load_polarity(polar_path, context_hashes[polar_path.name], sentence_map, context_meta)
    if positivity_path.is_file():
        for name in ("fitted_regressors.joblib", *(f"embeddings/{meta['cache_key']}.npz" for meta in positivity_meta["models"].values())):
            if (positivity_path.parent/name).is_file():
                available("positivity", local/"positivity_probe", name)
    positivity, evidence = load_positivity(positivity_path, positivity_path.parent, positivity_public, positivity_meta, sentence_map)
    scores.update(positivity)
    detailed = {"val2": lexical_path, "reconstructed_csv": sentences_path, "val4_val5": polar_path, "val7": positivity_path}
    hashes = {key: digest(path) if path.is_file() else None for key, path in detailed.items()}
    criteria_path = validation_reports / "criteria.csv"
    pos_reports = upstream("pos_eval", PHASE1/"validation/pos", "metrics.csv","run_manifest.json")
    if load_json(pos_reports/"run_manifest.json")["phase1_manifest_sha256"] != digest(phase1/"run_manifest.json"):
        raise ValueError("Selected POS evaluation was produced from a different POS snapshot")
    pos_path = pos_reports/"metrics.csv"
    lexical_summary_path = lexical_reports / "valence_summary.csv"
    criteria = defaultdict(list)
    for row in read_csv(criteria_path):
        if row["method"] == "VAL-2":
            criteria[row["language"]].append(row)
    cover = {row["language"]: (row["token_coverage"], row["content_coverage"])
             for row in read_csv(lexical_summary_path) if row["method"] == "VAL-2"}
    pos = defaultdict(list)
    for row in read_csv(pos_path):
        pos[row["language"]].append(row)
    quality = {}
    for language in LANGUAGES:
        rows = pos[language]
        only_below = bool(rows) and all(row["upos_f1_at_least_085"] == row["macro_f1_at_least_075"] == "False" for row in rows)
        if only_below != (language in {"mr", "ta"}):
            raise ValueError(f"External POS quality flags differ for {language}")
        references = criteria[language]
        quality[language] = {"language": language, "pos_quality_flag": POS_WARNINGS.get(language, "none"),
                             "pos_sensitivity_included": language not in {"mr", "ta"},
                             "val2_original_token_coverage": cover[language][0],
                             "val2_original_content_coverage": cover[language][1],
                             "val2_prior_status": "; ".join(dict.fromkeys(r["statuses"] for r in references)),
                             "val2_prior_references": "|".join(r["dataset"] for r in references),
                             "val2_prior_all_criteria_met": any(all(r[field] == "True" for field in
                                  ("coverage_pass", "overlap_pass", "spearman_pass", "mae_pass")) for r in references)}
    count = {"languages": len(frozen.languages), "source_rows": sum(map(len, sources.values())),
             "ud_words": sum(map(len, words.values())), "sentences": len(sentences),
             "val2_scored": sum(item.value is not None for item in lexical.values()) if hashes["val2"] else None}
    count |= {key + "_scored": sum(item.value is not None for item in payload.values()) if payload else None
              for key, payload in scores.items()}
    expected = {"languages": 12, "source_rows": 7107, "ud_words": 8361, "sentences": 608,
                "val2_scored": 2627, "val4_scored": 608, "val5_scored": 607, "xlmr_scored": 608, "mbert_scored": 608}
    active = ACTIVE.get()
    if (active is None or active.historical) and any(value is not None and value != expected[key] for key, value in count.items()):
        raise ValueError(f"Frozen inventory differs from the reviewed runs: {count}")
    provenance = {"phase1_sha256": frozen.hashes, "source_transcription_sha256": source_hashes,
                  "upstream_manifest_sha256": {(path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)): digest(path) for path in
                                               (lexical_manifest, contextual_manifest, positivity_manifest,
                                                audit_path, criteria_path, pos_path, lexical_summary_path)},
                  "reconstructed_sentences_sha256": reconstruction_hash, "detailed_input_sha256": hashes,
                  "contextual_models": context_meta["models"], "value_checks": evidence, "counts": count,
                  "expected_counts": expected,
                  "available": {"val2": bool(hashes["val2"])} | {key: bool(values) for key, values in scores.items()},
                  "word_mapping_counts": dict(Counter(word["mapping_status"] for group in words.values() for word in group))}
    return Frozen(dict(sources), dict(words), sentences, lexical, scores, quality, provenance)
