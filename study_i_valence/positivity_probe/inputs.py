"""Verify benchmark, reconstruction and reusable VAL-4/VAL-5 observations."""

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from study_i_common.io import digest
from study_i_common.configs import BENCHMARK_SHA, exact_local_file
from study_i_common.runs import ACTIVE, upstream
from study_i_valence.contextual.data import Sentence, benchmark, inventory, read_csv
from study_i_valence.contextual.models import MODELS as CONTEXTUAL_MODELS
from study_i_valence.snapshot import SNAPSHOT_FILES

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "annotations/study_i"
VALENCE = PHASE1 / "valence"
PUBLIC = VALENCE / "positivity_probe"
LOCAL = VALENCE / ".local/positivity_probe"
CONTEXT = VALENCE / ".local/contextual/full"
CONTEXT_MANIFEST = VALENCE / "contextual/full/contextual_run_manifest.json"
BENCHMARK = ROOT / "additional_analyses/residualize_info/features/features_semantics.csv"
CARDIFF_REVISION = "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8"
CONTEXT_TABLES = {
    "benchmark_predictions.csv": "8bd40310ee56c7eda0b5b127ea4d2d52d913ec67fb76e5e768a78d54ac50ce48",
    "constructed_challenges.csv": "86fe1591130ef1b8dd1acb6ad9c4ea80e513753af29df0506a87ec1b39d224ef",
    "contextual_valence.csv": "9e148f04d1c1881ff7ef53064f649d7ad95e5489aff568203615fdade767f84e",
    "lexical_sentence_stats.csv": "d8bbf838496e6bd31c631046bed8c55f823c938da80e4a9d4da14779088c9b30",
    "sentences.csv": "5a4601daced8f71f6750156927558d71fb623dfac8fb55a4f62416ce3265b9b9",
}


def keyed(rows: Iterable[dict], columns: tuple[str, ...]) -> dict[tuple[str, ...], dict]:
    """Build a strict composite-key map without silently overwriting duplicates."""
    result = {}
    for row in rows:
        key = tuple(str(row[col]) for col in columns)
        if key in result:
            raise ValueError(f"Duplicate row key: {key}")
        result[key] = row
    return result


def sentence_keys(sentences: list[Sentence], rows: list[dict]) -> list[tuple[str, str]]:
    """Validate the unique IDs, exact original text, time, offsets and fragment flags."""
    old = keyed(rows, ("language", "sentence_id"))
    keys = [(s.language, str(s.sentence_id)) for s in sentences]
    if len(set(keys)) != len(keys) or set(keys) != set(old):
        raise ValueError("Reconstructed sentence IDs differ from VAL-4")
    for sentence, key in zip(sentences, keys, strict=True):
        row = old[key]
        for field in ("text", "start", "end", "char_start", "char_end", "potential_truncation"):
            value = getattr(sentence, field)
            if row[field] != (str(value) if value is not None else ""):
                raise ValueError(f"Frozen sentence field {field} differs at {key}")
    return keys


def proxy(row: dict) -> float:
    """Recover the signed probability contrast and verify the stored value."""
    if row["status"] != "ok":
        if row["sentiment_proxy"]:
            raise ValueError("A failed contextual record has a sentiment proxy")
        return math.nan
    positive, neutral, negative = (float(row[f"p_{label}"]) for label in ("positive", "neutral", "negative"))
    if (not all(0 <= p <= 1 for p in (positive, neutral, negative))
            or not math.isclose(positive + neutral + negative, 1, abs_tol=1e-6)
            or not math.isclose(positive - negative, float(row["sentiment_proxy"]), abs_tol=1e-10)):
        raise ValueError("Invalid frozen Cardiff probabilities")
    return positive - negative


def benchmark_rows() -> list[dict]:
    """Verify immutable benchmark identity independently of contextual inference."""
    path = exact_local_file(BENCHMARK, BENCHMARK_SHA, PHASE1/".cache/exact")
    rows = benchmark(path)
    if len(rows) != 1000:
        raise ValueError("Frozen VAL-7 benchmark must contain 1,000 ordered items")
    return rows


def context_manifest_path() -> Path:
    return upstream("contextual", CONTEXT_MANIFEST.parent, CONTEXT_MANIFEST.name) / CONTEXT_MANIFEST.name


def verified_benchmark() -> tuple[list[dict], dict]:
    """Load the original checksummed benchmark and validate its stable row identity."""
    manifest = json.loads(context_manifest_path().read_text(encoding="utf-8"))
    rows = benchmark_rows()
    if BENCHMARK_SHA != manifest["benchmark_sha256"] or manifest["benchmark_count"] != len(rows):
        raise ValueError("Benchmark is incompatible with the frozen contextual manifest")
    cardiff = manifest["models"]["cardiff"]
    if (cardiff["model"], cardiff["revision"], cardiff["sha256"]["pytorch_model.bin"]) != CONTEXTUAL_MODELS["cardiff"]:
        raise ValueError("Unexpected contextual classifier")
    return rows, manifest


def contextual(rows: list[dict], manifest: dict) -> tuple[list[Sentence], list[dict], np.ndarray, dict[str, Any]]:
    """Validate linked inventory and bind contextual records by stable keys."""
    folder = upstream("contextual", CONTEXT, *CONTEXT_TABLES, private=True)
    reference = CONTEXT_TABLES if ACTIVE.get() is None or ACTIVE.get().historical and "contextual" not in ACTIVE.get().inputs else manifest["detail_sha256"]
    for name in CONTEXT_TABLES:
        if digest(folder / name) != reference[name]:
            raise ValueError(f"VAL-7 frozen contextual table hash mismatch: {name}")
    phase1 = upstream("pos", PHASE1, *SNAPSHOT_FILES, "run_manifest.json", private=True)
    lexical = upstream("lexical", VALENCE/"full", "valence_run_manifest.json")
    sentences, audit = inventory(phase1, lexical/"valence_run_manifest.json")
    languages = {sentence.language for sentence in sentences}
    if (audit != manifest["inventory"] or languages != set(manifest["languages"])
            or (len(sentences), len(languages), audit["linked_rows"]) != (608, 12, 7107)):
        raise ValueError("Reconstruction does not match the VAL-4 inventory")
    keys = sentence_keys(sentences, read_csv(folder / "sentences.csv"))
    cardiff = keyed(read_csv(folder / "benchmark_predictions.csv"), ("benchmark_id",))
    if set(cardiff) != {(str(row["benchmark_id"]),) for row in rows}:
        raise ValueError("Missing or unexpected Cardiff benchmark IDs")
    ordered = [cardiff[(str(row["benchmark_id"]),)] for row in rows]
    for new, old in zip(rows, ordered, strict=True):
        if new["text"] != old["text"] or new["human_positivity"] != float(old["human_positivity"]):
            raise ValueError("Cardiff benchmark identity mismatch")
    scores = np.array([proxy(row) for row in ordered])
    methods = ("VAL-4", "VAL-5")
    prior = keyed(read_csv(folder / "contextual_valence.csv"), ("language", "sentence_id", "method"))
    if set(prior) != {key + (method,) for key in keys for method in methods}:
        raise ValueError("Unexpected contextual sentence coverage")
    lexical = keyed(read_csv(folder / "lexical_sentence_stats.csv"), ("language", "sentence_id"))
    if set(lexical) != set(keys):
        raise ValueError("Unexpected lexical sentence coverage")
    for s, key in zip(sentences, keys, strict=True):
        for method in methods:
            row = prior[key + (method,)]
            translation_ok = (method == "VAL-4" or row["translation_status"] != "ok" or
                              row["translation_revision"] == manifest["models"]["nllb"]["revision"])
            if row["text"] != s.text or row["sentiment_revision"] != CARDIFF_REVISION or not translation_ok:
                raise ValueError(f"Contextual identity or provenance mismatch at {key}")
    challenges = keyed(read_csv(folder / "constructed_challenges.csv"), ("language", "text", "method"))
    challenge_rows = [row for key, row in challenges.items() if key[-1] == "VAL-4"]
    if set(challenges) != {(row["language"], row["text"], method) for row in challenge_rows for method in methods}:
        raise ValueError("Constructed challenge key mismatch")
    return sentences, challenge_rows, scores, {
        "audit": audit, "keys": keys, "contextual": prior, "lexical": lexical, "challenges": challenges,
        "detail_sha256":{name:reference[name] for name in CONTEXT_TABLES},
    }
