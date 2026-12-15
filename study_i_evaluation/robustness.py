"""VAL-9 fixed bilingual comparisons and round-trip behavior."""

import difflib
import gc
import time
from pathlib import Path

import numpy as np

from study_i_common.io import digest, write_json
from study_i_valence.contextual.__main__ import CHALLENGE
from study_i_common.io import export
from study_i_valence.positivity_probe.regression import clip
from study_i_valence.positivity_probe.transfer import prediction_fields

from . import statistics as stats
from .frozen import CARDIFF, LOCAL, MODEL_DIR, POSITIVITY, TRANSFER, VALENCE, Frozen, Predictors, contextual_assets
from .translation import Translator, canonical, collapse_flags, coverage, run_direction, settings

PUBLIC = VALENCE / "cross_lingual_robustness"
CACHE = LOCAL / "cross_lingual_robustness"

# A contrast is the second score minus the first. These authored expectations were
# fixed before running model inference on the diagnostic set.
RELATIONS = (
    ("affirmation_negation", CHALLENGE["en"][0], CHALLENGE["en"][1], "lower", "lower"),
    ("negated_negative", CHALLENGE["en"][2], CHALLENGE["en"][3], "higher", "descriptive"),
    ("lexical_substitution", "I feel delighted about the news.", "I feel miserable about the news.", "lower", "lower"),
    ("intensification", "I am a little happy about it.", "I am extremely happy about it.", "higher", "higher"),
    ("paraphrase", "She was pleased to hear the news.", "Hearing the news made her happy.", "approximately_equal", "approximately_equal"),
    ("sarcasm", "Wonderful, the train arrived right on time.", CHALLENGE["en"][4], "lower", "lower"),
    ("mixed_affect", "She was glad to leave and excited to start again.", CHALLENGE["en"][5], "lower", "lower"),
)


def retry_translation(directory: Path, engine: Translator, provenance: dict,
                      source: str, target: str, texts: list[str], batch: int, force: bool) -> list[dict]:
    """Recover Windows atomic-replace contention with partial cache reuse."""
    for attempt in range(6):
        try:
            return run_direction(directory, engine, provenance, source, target, texts, batch, force and attempt == 0)
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.2 * (attempt + 1))
    raise RuntimeError("Translation retry exhausted")


def normalized(method: str, values: np.ndarray) -> np.ndarray:
    """Clip supervised positivity and retain the original Cardiff polarity."""
    return clip(values) if method in POSITIVITY else values


def similarity(first: str, second: str) -> tuple[float, float]:
    """Use a character sequence ratio and word-set Jaccard for descriptive round-trip similarity."""
    first, second = canonical(first), canonical(second)
    a, b = set(first.split()), set(second.split())
    return difflib.SequenceMatcher(None, first, second, autojunk=False).ratio(), len(a & b) / len(a | b)


def direction_ok(expectation: str, difference: float, method: str) -> bool | None:
    """Score only preregistered qualitative expectations."""
    if expectation == "descriptive" or not np.isfinite(difference):
        return None
    if expectation == "approximately_equal":
        return bool(abs(difference) <= (.25 if method == CARDIFF else .4))
    return bool(difference > 0) if expectation == "higher" else bool(difference < 0)


def stage_translations(frozen: Frozen, languages: tuple[str, ...], device: str, offline: bool,
                       batch: int, force: bool, cache: Path = CACHE) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Translate the test items and authored contrast sentences with separate caches."""
    import torch

    texts = [row["text"] for row in frozen.test]
    authored = list(dict.fromkeys([*CHALLENGE["en"], *(text for relation in RELATIONS for text in relation[1:3])]))
    provenance = contextual_assets(frozen, "nllb", device, offline)
    engine = Translator(MODEL_DIR / "nllb", device)
    translations, quality, behavior = [], [], []
    for language in languages:
        forward = retry_translation(cache / "forward", engine, provenance, "en", language, texts, batch, force)
        indices = [i for i, record in enumerate(forward) if record["status"] == "ok"]
        supported = [forward[i]["translation"] for i in indices]
        back_valid = retry_translation(cache / "back", engine, provenance, language, "en", supported, batch, force)
        back = dict(zip(indices, back_valid, strict=True))
        collapsed = collapse_flags(texts, forward)
        back_collapsed = dict(zip(indices, collapse_flags(supported, back_valid), strict=True))
        for i, row in enumerate(frozen.test):
            previous = back.get(i, {"status": "forward_unavailable"})
            translations.append(dict(row, language=language, forward_collapsed=collapsed[i],
                                     back_collapsed=back_collapsed.get(i, False))
                                | {f"forward_{k}": v for k, v in forward[i].items()}
                                | {f"back_{k}": v for k, v in previous.items()})
        for label, records, collapse, source, target in (
                ("forward", forward, collapsed, "en", language),
                ("back", [back.get(i, {"status": "forward_unavailable"}) for i in range(len(texts))],
                 list(back_collapsed.values()), language, "en")):
            summary = coverage(records)
            status_names = ("ok", "forward_unavailable", "overlength", "execution_failed", "generation_limit", "empty")
            flag_names = ("unchanged", "repeated_phrase", "target_script_mismatch", "missing_terminal_mark", "non_latin_letters")
            quality.append({"language": language, "direction": label, "source": source, "target": target,
                            "n_total": summary["n_total"], "n_ok": summary["n_ok"],
                            "coverage": summary["n_ok"] / summary["n_total"], "collapsed_items": sum(collapse)}
                           | {f"status_{key}": summary["statuses"].get(key, 0) for key in status_names}
                           | {f"flag_{key}": summary["flags"].get(key, 0) for key in flag_names})
        translated = retry_translation(cache / "behavior_translations", engine, provenance, "en", language,
                                       authored, batch, force)
        behavior.extend({"language": language, "original": text, "source": "nllb_from_english"} | record
                        for text, record in zip(authored, translated, strict=True))
        behavior.extend({"language": language, "original": text, "source": "existing_native_authored",
                         "translation": text, "status": "ok"} for text in CHALLENGE.get(language, ()))
        print(f"VAL-9 {language} translations {len(indices)}/200, back {sum(r['status'] == 'ok' for r in back_valid)}/200",
              flush=True)
    behavior.extend({"language": "en", "original": text, "source": "authored_english", "translation": text, "status": "ok"}
                    for text in authored)
    del engine
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return translations, quality, behavior, provenance


def behavior_report(behavior: list[dict], estimates: dict, languages: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """Compare preregistered pairs and retain local original/translated probe observations."""
    lookup = {(row["language"], row["source"], row["original"]): i for i, row in enumerate(behavior)}
    details, contrasts = [], []
    for i, row in enumerate(behavior):
        for method in TRANSFER:
            raw = estimates[method][i]
            fields = prediction_fields(raw) if method in POSITIVITY else {
                "raw_prediction": raw if np.isfinite(raw) else None, "prediction": raw if np.isfinite(raw) else None,
            }
            details.append(row | {"method": method} | fields)
    for language in ("en", *languages):
        source = "authored_english" if language == "en" else "nllb_from_english"
        pairs = [(source, *item) for item in RELATIONS]
        if language != "en" and len(CHALLENGE.get(language, ())) == 2:
            pairs.append(("existing_native_authored", "affirmation_negation", *CHALLENGE[language], "lower", "lower"))
        for origin, category, first, second, polarity, positivity in pairs:
            i, j = lookup[language, origin, first], lookup[language, origin, second]
            for method in TRANSFER:
                a, b = normalized(method, estimates[method][[i, j]])
                difference = b - a
                expected = polarity if method == CARDIFF else positivity
                contrasts.append({"language": language, "source": origin, "relation": category, "method": method,
                                  "expected": expected, "score_difference": difference if np.isfinite(difference) else None,
                                  "status": "ok" if np.isfinite(difference) else "unavailable",
                                  "direction_consistent": direction_ok(expected, difference, method)})
    return contrasts, details


def prediction_tables(frozen: Frozen, translated: list[dict], arrays: dict[str, dict[str, np.ndarray]],
                      languages: tuple[str, ...]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Report primary target comparisons and complete-trip descriptive diagnostics."""
    lang = np.array([row["language"] for row in translated])
    ids = np.array([row["benchmark_id"] for row in translated])
    human = np.array([row["human_positivity"] for row in translated])
    join_index = {int(i): j for j, i in enumerate(frozen.test_ids)}
    positions = np.array([join_index[int(i)] for i in ids])
    english = {method: normalized(method, frozen.english[method][positions]) for method in TRANSFER}
    target = {method: normalized(method, arrays["forward"][method]) for method in TRANSFER}
    back = {method: normalized(method, arrays["back"][method]) for method in TRANSFER}
    masks = stats.cohorts(target, english, human)
    trip = {method: masks["available"][method] & np.isfinite(back[method]) for method in TRANSFER}
    trip_cohorts = {"available": trip, "common": dict.fromkeys(TRANSFER, np.logical_and.reduce(list(trip.values())))}
    inherited, consistent, rounds, reviews = [], [], [], []
    char_scores = np.full(len(ids), np.nan)
    token_scores = np.full(len(ids), np.nan)
    for i, row in enumerate(translated):
        if row["back_status"] == "ok":
            char_scores[i], token_scores[i] = similarity(row["text"], row["back_translation"])
    for language in (*languages, "ALL"):
        in_language = lang == language if language != "ALL" else np.ones(len(lang), dtype=bool)
        for subset, available in masks.items():
            for method in TRANSFER:
                shared = in_language & available[method]
                p, e, y = target[method][shared], english[method][shared], human[shared]
                clipping = arrays["forward"][method][shared] != p
                identity = {"language": language, "method": method, "subset": subset, "n_total": int(in_language.sum()),
                            "coverage": float(shared.sum() / in_language.sum()),
                            "clipped_fraction": float(clipping.mean()) if len(p) and method in POSITIVITY else None}
                inherited.append(identity | stats.summarize(ids[shared], [y, p, e],
                                 lambda human, predicted, original: stats.inherited(
                                     human, predicted, original, frozen.constant, method in POSITIVITY)))
                consistent.append(identity | stats.summarize(ids[shared], [p, e], stats.consistency)
                                  | stats.prediction_distribution(p, e))
        for subset, available in trip_cohorts.items():
            for method in TRANSFER:
                shared = in_language & available[method]
                a, b, e = target[method][shared], back[method][shared], english[method][shared]
                x, y = char_scores[shared], token_scores[shared]
                def trip_score(target_scores: np.ndarray, back_scores: np.ndarray, english_scores: np.ndarray,
                               chars: np.ndarray, words: np.ndarray) -> dict:
                    return {"target_to_original_mae": np.nanmean(abs(target_scores - english_scores), axis=1),
                            "back_to_original_mae": np.nanmean(abs(back_scores - english_scores), axis=1),
                            "back_to_target_mae": np.nanmean(abs(back_scores - target_scores), axis=1),
                            "back_minus_target_mae": np.nanmean(abs(back_scores - english_scores)
                                                               - abs(target_scores - english_scores), axis=1),
                            "back_to_original_spearman": stats.pearson(back_scores, english_scores, True),
                            "char_similarity": np.nanmean(chars, axis=1), "word_jaccard": np.nanmean(words, axis=1),
                            "back_shift_persists_fraction": np.nanmean(np.where(
                                np.isfinite(target_scores), ((back_scores - english_scores) * (target_scores - english_scores)) > 0,
                                np.nan), axis=1)}
                rounds.append({"language": language, "method": method, "subset": subset}
                              | stats.summarize(ids[shared], [a, b, e, x, y], trip_score))
        if language != "ALL":
            rng = np.random.default_rng(stats.SEED)
            for method in TRANSFER:
                gap = abs(target[method] - english[method])
                pool = np.flatnonzero(in_language & np.isfinite(gap))
                largest = pool[np.argsort(-gap[pool], kind="stable")[:3]]
                random = rng.choice(pool, size=min(3, len(pool)), replace=False)
                reviews.extend(translated[i] | {"method": method, "sample": kind, "shift": target[method][i] - english[method][i],
                                                "original_prediction": english[method][i], "target_prediction": target[method][i],
                                                "back_prediction": back[method][i]} for kind, choices in
                               (("largest", largest), ("seeded_random", random)) for i in choices)
    return inherited, consistent, rounds, reviews


def run(languages: tuple[str, ...], device: str, offline: bool, batch: int, force: bool,
        output: Path = PUBLIC, *, private: Path = CACHE) -> None:
    """Execute translation, intervention, fixed prediction and paired evaluation."""
    frozen = Frozen()
    write_json(output / "behavior_protocol.json", {"relations": RELATIONS, "authored_phase3": CHALLENGE,
               "approximate_equality_tolerance": {"polarity": .25, "positivity": .4}, "human_ratings": "none"})
    translated, quality, behavior, nllb = stage_translations(frozen, languages, device, offline, batch, force, private)
    predictors = Predictors(frozen, device, offline, batch, force)
    model_scores, detail = {}, []
    for stage, corpus in (("forward", translated), ("back", translated), ("behavior", behavior)):
        if stage == "behavior":
            useful = [(i, row["language"], row["translation"]) for i, row in enumerate(corpus) if row["status"] == "ok"]
        else:
            useful = [(i, row["language"] if stage == "forward" else "en", row[f"{stage}_translation"])
                      for i, row in enumerate(corpus) if row[f"{stage}_status"] == "ok"]
        values, statuses = predictors.run(private, stage, [(language, text) for _, language, text in useful])
        indices = [i for i, _, _ in useful]
        model_scores[stage] = {method: np.full(len(corpus), np.nan) for method in TRANSFER}
        for method in TRANSFER:
            model_scores[stage][method][indices] = values[method]
        if stage != "behavior":
            for j, (i, _, _) in enumerate(useful):
                detail.append({"benchmark_id": corpus[i]["benchmark_id"], "language": corpus[i]["language"],
                               "direction": stage} | statuses[j] | {
                    f"{m}_{key}": val for m in POSITIVITY for key, val in prediction_fields(values[m][j]).items()
                })
        print(f"VAL-9 frozen score pass: {stage}, {len(useful)} supplied texts", flush=True)
    inherited, consistent, rounds, reviews = prediction_tables(frozen, translated, model_scores, languages)
    contrasts, probes = behavior_report(behavior, model_scores["behavior"], languages)
    for table, records in (("translation_coverage", quality), ("inherited_label_agreement", inherited),
                           ("english_target_consistency", consistent), ("round_trip", rounds),
                           ("behavioral_contrasts", contrasts)):
        export(output / f"{table}.csv", records)
    artifacts = private / "results" / ("-".join(languages))
    export(artifacts / "translations.csv", translated)
    export(artifacts / "estimator_predictions.csv", detail)
    export(artifacts / "authored_probe_predictions.csv", probes)
    export(artifacts / "sampled_disagreements.csv", reviews)
    write_json(output / "run_manifest.json", frozen.provenance() | {
        "languages": languages, "nllb": nllb, "cardiff": predictors.cardiff_meta,
        "encoder_runs": predictors.encoder_runs, "device": device, "offline": offline,
        "translation_settings": {f"{a}/{b}": settings(a, b, nllb, batch)
                                 for l in languages for a, b in (("en", l), (l, "en"))},
        "output_sha256": {file.name: digest(file) for file in sorted(output.glob("*.csv"))},
        "bootstrap_seed": stats.SEED, "bootstrap_draws": stats.DRAWS, "bootstrap_unit": "original English benchmark ID",
        "implementation_sha256": {name: digest(Path(__file__).parent / name) for name in
                                  ("robustness.py", "frozen.py", "statistics.py", "translation.py")},
        "target_labels": "inherited, not annotated in target language", "use": "cross-lingual robustness diagnostics",
    })
