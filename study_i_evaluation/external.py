"""VAL-8 evaluation on original continuous SemEval V-reg test annotations."""

import csv
import io
import math
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from study_i_common.io import digest, write_json
from study_i_common.io import export

from . import statistics as stats
from .frozen import CARDIFF, LOCAL, MODEL_DIR, VALENCE, Frozen, Predictors, contextual_assets, load_json
from .robustness import retry_translation
from .translation import Translator

PUBLIC = VALENCE / "external_validation"
CACHE = LOCAL / "external_validation"
RESOURCES = CACHE / "resources"
PAPER = "https://aclanthology.org/S18-1001/"
UMSAB_PAPER = "https://aclanthology.org/2022.lrec-1.27/"
TASK = "https://competitions.codalab.org/competitions/17751#learn_the_details-datasets"
LANGUAGES = ("arabic", "english", "french", "german", "hindi", "italian", "portuguese", "spanish")
NEAR_THRESHOLD = .85
GOLD_FILES = {"es": "2018-Valence-reg-Es-test-gold.txt", "en": "2018-Valence-reg-En-test-gold.txt"}
COUNTS = {"en": 937, "es": 648}


def gold_rows(payload: str) -> list[dict]:
    """Require the original valence identifier, tweet text and continuous human score."""
    reader = csv.reader(io.StringIO(payload), delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(reader, None)
    if not header or tuple(value.strip().lower() for value in header) != ("id", "tweet", "affect dimension", "intensity score"):
        raise ValueError(f"Unexpected V-reg header: {header}")
    output = []
    for row in reader:
        if not row:
            continue
        identifier, text, dimension, score = row
        if dimension.strip().lower() != "valence" or not text.strip():
            raise ValueError("V-reg row lacks valid affect dimension or original text")
        value = float(score)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Expected finite human BWS score in [0,1]")
        output.append({"id": identifier, "text": text, "human_bws": value})
    if len({r["id"] for r in output}) != len(output) or not output:
        raise ValueError("Missing or repeated gold IDs")
    return output


def acquire_gold(language: str) -> tuple[list[dict], dict]:
    """Load a labeled original test file supplied locally or found within an official archive."""
    expected = GOLD_FILES[language]
    local_file = RESOURCES / expected
    sources = []
    if local_file.is_file():
        sources.append((local_file, expected, local_file.read_bytes()))
    for path in sorted(RESOURCES.glob("*.zip")):
        if not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if Path(name).name.casefold() == expected.casefold()
                     and not name.startswith("__MACOSX")]
            if names:
                sources.append((path, names[0], archive.read(names[0])))
    if not sources:
        raise FileNotFoundError(f"Original labeled {expected} unavailable in {RESOURCES}")
    path, member, payload = sources[0]
    rows = gold_rows(payload.decode("utf-8-sig"))
    if len(rows) != COUNTS[language]:
        raise ValueError(f"Unexpected {language} test size: {len(rows)}, expected {COUNTS[language]}")
    if any(other != payload for _, _, other in sources[1:]):
        raise ValueError(f"Conflicting local versions of {expected}")
    import hashlib

    return rows, {"filename": path.name, "archive_member": member, "sha256": hashlib.sha256(payload).hexdigest(),
                  "container_sha256": digest(path), "test_count": len(rows)}


def canonical_tweet(text: str, placeholders: bool = False) -> str:
    """Standardize Unicode, case and whitespace; optionally align logged URL and mention placeholders."""
    norm = unicodedata.normalize("NFKC", text).casefold()
    if placeholders:
        norm = re.sub(r"https?://\S+|\bhttpurl\b|\bhttp\b", " httpurl ", norm)
        norm = re.sub(r"(?<!\w)@[\w_]+", " @user ", norm)
    return " ".join(norm.split())


def overlap(gold: list[dict], reference: list[dict]) -> list[dict]:
    """Audit available tweet IDs, normalized text and independent near-match candidates."""
    if not reference:
        return [{"id": row["id"], "status": "comparison_unavailable", "exclude": False} for row in gold]
    ids = {row["id"]: row for row in reference if row.get("id", "").isdigit()}
    exact = {canonical_tweet(row["text"]): row for row in reference}
    aliases = {canonical_tweet(row["text"], True): row for row in reference}
    left = [canonical_tweet(row["text"], True) for row in gold]
    right = list(aliases)
    vectorize = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, use_idf=False, binary=True)
    vectors = vectorize.fit_transform(left + right)
    report = []
    for offset in range(0, len(left), 32):
        x = vectors[offset:min(offset + 32, len(left))]
        candidates = (x @ vectors[len(left):].T).tocsr()
        for i in range(candidates.shape[0]):
            row = gold[offset + i]
            start, end = candidates.indptr[i:i + 2]
            scores = candidates.data[start:end]
            index = candidates.indices[start + int(np.argmax(scores))] if len(scores) else None
            nearest = aliases[right[index]] if index is not None else {}
            similarity = float(max(scores)) if len(scores) else 0.0
            match = ids.get(row["id"])
            status = "id_match" if match else "no_observed_overlap"
            if not match:
                match = exact.get(canonical_tweet(row["text"]))
                if match:
                    status = "normalized_text_match"
            if not match and len(left[offset + i].replace("@user", "").replace("httpurl", "").split()) >= 4:
                match = aliases.get(left[offset + i])
                if match:
                    status = "placeholder_text_match"
            exclude = bool(match)
            if not match and similarity >= NEAR_THRESHOLD:
                status = "near_duplicate_unconfirmed"
                match = nearest
            report.append({"id": row["id"], "text": row["text"], "status": status, "exclude": exclude,
                           "nearest_cosine": similarity, "candidate": (match or nearest).get("text"),
                           "candidate_split": (match or nearest).get("split"),
                           "candidate_language": (match or nearest).get("language")})
    return report


def supervised_text() -> tuple[list[dict], dict]:
    """Read the author's UMSAB train and development files and verify their Git blob ids."""
    import hashlib
    from collections import Counter

    tree_path = RESOURCES / "xlm-t-tree.json"
    if not tree_path.exists():
        return [], {"status": "published_repository_snapshot_unavailable", "citation": UMSAB_PAPER}
    tree = load_json(tree_path)
    index = {entry["path"]: entry["sha"] for entry in tree["tree"]}
    records, provenance, combined = [], {}, {}
    for language in (*LANGUAGES, "all"):
        for split in ("train", "val"):
            filename = f"{split}_text.txt"
            name = f"data/sentiment/{language}/{filename}"
            path = RESOURCES / "umsab" / language / filename
            if not path.is_file():
                provenance[name] = {"status": "unavailable"}
                continue
            content = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            if blob != index[name]:
                raise ValueError(f"UMSAB supervised split does not match the author repository: {name}")
            texts = content.decode("utf-8-sig").splitlines()
            provenance[name] = {"status": "available", "sha256": digest(path), "rows": len(texts), "git_blob": blob}
            if language != "all":
                records.extend({"text": text, "language": language, "split": split} for text in texts if text.strip())
            else:
                combined[split] = Counter(text for text in texts if text.strip())
    return records, {"repository": "https://github.com/cardiffnlp/xlm-t", "commit": tree["sha"], "citation": UMSAB_PAPER,
                     "tweet_ids": "absent from public supervised text files", "splits": provenance,
                     "combined_matches_language_union": {split: texts == Counter(
                         row["text"] for row in records if row["split"] == split) for split, texts in combined.items()}}


def external_score(human: np.ndarray, predicted: np.ndarray, polarity: bool) -> dict:
    """Report cross-construct correlations and optional endpoint-scale diagnostics."""
    result = {"pearson": stats.pearson(human, predicted), "spearman": stats.pearson(human, predicted, True)}
    if polarity:
        # A BWS endpoint mapping preserves rank. Zero denotes the operational midpoint.
        mapped = 2 * human - 1
        errors = predicted - mapped
        mae = np.nanmean(abs(errors), axis=1)
        neutral = np.nanmean(abs(mapped), axis=1)
        result |= {"endpoint_mae": mae, "endpoint_rmse": np.sqrt(np.nanmean(errors ** 2, axis=1)),
                   "constant_midpoint_mae": neutral, "constant_midpoint_rmse": np.sqrt(np.nanmean(mapped ** 2, axis=1)),
                   "delta_endpoint_mae_vs_midpoint": mae - neutral}
    return result


def run(device: str, offline: bool, batch: int, force: bool, output: Path = PUBLIC,
        *, private: Path = CACHE) -> None:
    """Evaluate native tweets where available and retain explicit blocked languages."""
    from collections import Counter

    matches, archived, dataset_info, metrics, comparisons, audit = {}, {}, {}, [], [], []
    reference, reference_provenance = supervised_text()
    for language in GOLD_FILES:
        try:
            rows, info = acquire_gold(language)
        except (FileNotFoundError, ValueError) as error:
            status = "gold_unavailable" if isinstance(error, FileNotFoundError) else "gold_failed_validation"
            dataset_info[language] = {"status": status, "reason": str(error).split(" unavailable")[0]}
            metrics.append({"language": language, "status": status})
            audit.append({"language": language, "status": f"not_evaluable_{status}",
                          "reference_texts": len(reference), "reference_has_tweet_ids": False})
            continue
        dataset_info[language] = {"status": "available"} | info
        groups = overlap(rows, reference)
        matches[language] = groups
        archived[language] = rows
        counts = Counter(group["status"] for group in groups)
        audit.append({"language": language, "status": "text_audit_with_provenance_limits" if reference else "training_comparison_unavailable",
                      "reference_texts": len(reference), "reference_has_tweet_ids": False, "gold_total": len(rows),
                      "excluded": sum(group["exclude"] for group in groups)} | dict(counts))
        export(private / "overlap" / f"{language}.csv", groups)
    provenance = {}
    if archived:
        import torch

        frozen = Frozen()
        provenance = frozen.provenance()
        translated, translation_meta = {}, None
        if "es" in archived:
            translation_meta = contextual_assets(frozen, "nllb", device, offline)
            engine = Translator(MODEL_DIR / "nllb", device)
            translated["es"] = retry_translation(private / "translations", engine, translation_meta, "es", "en",
                                                  [r["text"] for r in archived["es"]], batch, force)
            del engine
            if device == "cuda":
                torch.cuda.empty_cache()
        predictors = Predictors(frozen, device, offline, batch, force)
        for language, rows in archived.items():
            y = np.array([r["human_bws"] for r in rows])
            scores, detail = predictors.run(private, f"{language}-direct", [(language, r["text"]) for r in rows])
            del scores["VAL-7C"]
            if language in translated:
                valid = [i for i, row in enumerate(translated[language]) if row["status"] == "ok"]
                result, _ = predictors.run(private, f"{language}-translated",
                                           [("en", translated[language][i]["translation"]) for i in valid])
                values = np.full(len(rows), np.nan)
                values[valid] = result[CARDIFF]
                scores["VAL-5"] = values
            independent = np.array([not row["exclude"] for row in matches[language]])
            common = independent & np.logical_and.reduce([np.isfinite(values) for values in scores.values()])
            for method, raw in scores.items():
                polarity = method in ("VAL-4", "VAL-5")
                values = raw if polarity else np.clip(raw, 1, 7)
                for subset, mask in (("available", independent & np.isfinite(values)), ("common", common),
                                     ("near_match_sensitivity", common & np.array([
                                         r["status"] != "near_duplicate_unconfirmed" for r in matches[language]]))):
                    ids = np.flatnonzero(mask)
                    result = stats.summarize(ids, [y[mask], values[mask]],
                                             lambda a, b: external_score(a, b, polarity))
                    metrics.append({"language": language, "method": method, "subset": subset, "status": "scored",
                                    "original_test_n": len(rows), "independence_audit_n": int(independent.sum()),
                                    "valid_execution_coverage": float(mask.sum() / independent.sum())} | result)
            if "VAL-5" in scores:
                a, b, h = scores["VAL-4"][common], scores["VAL-5"][common], y[common]
                def paired(y: np.ndarray, direct: np.ndarray, via: np.ndarray) -> dict:
                    return {"delta_spearman": stats.pearson(y, direct, True) - stats.pearson(y, via, True),
                            "delta_pearson": stats.pearson(y, direct) - stats.pearson(y, via),
                            "delta_endpoint_mae": np.nanmean(abs(direct - (2 * y - 1)) - abs(via - (2 * y - 1)), axis=1)}
                comparisons.append({"language": language, "comparison": "direct minus translated"}
                                   | stats.summarize(np.flatnonzero(common), [h, a, b], paired))
            export(private / "predictions" / f"{language}.csv", [row | detail[i] | {
                f"{method}_raw": values[i] if np.isfinite(values[i]) else None for method, values in scores.items()}
                for i, row in enumerate(rows)])
            if language in translated:
                export(private / "predictions" / f"{language}-translations.csv",
                       [dict(result, id=row["id"]) for row, result in zip(rows, translated[language], strict=True)])
        provenance |= {"encoders": predictors.encoder_runs, "cardiff": predictors.cardiff_meta, "nllb": translation_meta}
    export(output / "metrics.csv", metrics)
    export(output / "training_overlap.csv", audit)
    export(output / "paired_comparisons.csv", comparisons)
    acquisition = load_json(CACHE / "acquisition.json") if (CACHE / "acquisition.json").exists() else []
    write_json(output / "resource_inventory.json", {"task": TASK, "paper": PAPER, "gold": dataset_info,
               "acquisition": acquisition,
               "supervised_overlap_reference": reference_provenance, "bounded_alternatives": [
                   {"resource": "TweetEval/UMSAB sentiment", "decision": "categorical and part of Cardiff supervised training"},
                   {"resource": "WASSA-2017 EmoInt", "decision": "emotion-specific intensity rather than bipolar V-reg"},
                   {"resource": "EmoEvent", "decision": "comparably annotated English/Spanish tweets but categorical emotions"},
                   {"resource": "WikiArt Emotions", "decision": "visual stimuli and artwork-liking ratings"},
                   {"resource": "SemEvalWorkshop/sem_eval_2018_task_1", "decision": "public loader implements multilabel E-c only"},
               ]})
    write_json(output / "run_manifest.json", provenance | {
        "status": "scored" if archived else "blocked_original_gold_unavailable", "datasets": dataset_info,
        "bootstrap_seed": stats.SEED, "bootstrap_draws": stats.DRAWS, "near_duplicate_threshold": NEAR_THRESHOLD,
        "positive_affect_metric": "correlations only", "cardiff_endpoint_diagnostic": "2 * BWS - 1; midpoint is operational",
        "supervised_provenance": "UMSAB published texts lack tweet IDs; pretraining overlap unresolved",
        "implementation_sha256": digest(Path(__file__)),
    })
