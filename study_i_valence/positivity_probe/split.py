"""Freeze a reproducible, text-only grouping and development/test assignment."""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from study_i_common.io import digest, write_csv, write_json
from study_i_valence.contextual.data import read_csv

SEED = 42
THRESHOLD = 0.80
FIELDS = ["benchmark_id", "group_id", "partition", "fold"]
CONFIG = {
    "seed": SEED, "test_group_fraction": .2, "development_folds": 5,
    "normalization": "Unicode NFKC, casefold, replace punctuation with spaces, collapse whitespace",
    "similarity": "binary L2-normalized character 3–5 gram counts with boundary padding (char_wb)",
    "threshold_inclusive": THRESHOLD, "grouping": "connected components; smallest positional ID names group",
    "splitter": "GroupShuffleSplit; unshuffled GroupKFold in development",
}


def normalize(text: str) -> str:
    """Canonical text used exclusively for leakage control."""
    value = unicodedata.normalize("NFKC", text).casefold()
    value = "".join(" " if unicodedata.category(char).startswith("P") else char for char in value)
    return re.sub(r"\s+", " ", value).strip()


def generate(texts: list[str]) -> tuple[list[dict], list[dict]]:
    """Find similar texts before making any use of ratings or predictions."""
    normalized = [normalize(value) for value in texts]
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                              use_idf=False, binary=True).fit_transform(normalized)
    scores = (vectors @ vectors.T).tocoo()
    edges = {(int(i), int(j)): float(score) for i, j, score in zip(scores.row, scores.col, scores.data)
             if i < j and score >= THRESHOLD}
    identical: dict[str, int] = {}
    for i, value in enumerate(normalized):
        if value in identical:
            edges[identical[value], i] = 1.0
        identical.setdefault(value, i)

    parents = list(range(len(texts)))

    def root(index: int) -> int:
        while parents[index] != index:
            index = parents[index]
        return index

    pairs = []
    for (i, j), score in sorted(edges.items()):
        left, right = sorted((root(i), root(j)))
        parents[right] = left
        pairs.append({"left_id": i, "right_id": j, "similarity": score,
                      "normalized_exact": normalized[i] == normalized[j]})

    groups = np.array([root(i) for i in range(len(texts))])
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                     .split(groups, groups=groups))
    folds = dict.fromkeys(map(int, test), None)
    for fold, (_, validation) in enumerate(GroupKFold(n_splits=5).split(dev, groups=groups[dev])):
        folds.update(dict.fromkeys(map(int, dev[validation]), fold))
    rows = [{"benchmark_id": i, "group_id": int(group), "partition": "test" if folds[i] is None else "development",
             "fold": folds[i]} for i, group in enumerate(groups)]
    return rows, pairs


def freeze(directory: Path, texts: list[str], benchmark_sha256: str, *, allow_creation: bool = True) -> list[dict]:
    """Create the split once, then require the original bytes and benchmark."""
    path = directory / "benchmark_split.csv"
    audit = directory / "split_manifest.json"
    pairs_path = directory / "grouping_pairs.csv"
    if not any(item.exists() for item in (path, audit, pairs_path)):
        if not allow_creation:
            raise FileNotFoundError(f"Missing immutable VAL-7 split bundle in {directory}")
        rows, pairs = generate(texts)
        write_csv(path, rows, FIELDS)
        write_csv(pairs_path, pairs, ["left_id", "right_id", "similarity", "normalized_exact"])
        sizes = Counter(row["group_id"] for row in rows)
        write_json(audit, {
            "benchmark_sha256": benchmark_sha256, "benchmark_count": len(texts),
            "benchmark_id": "zero-based row index in checksum-verified CSV",
            "configuration": CONFIG, "split_sha256": digest(path), "grouping_pairs_sha256": digest(pairs_path),
            "group_size_histogram": dict(sorted(Counter(sizes.values()).items())),
            "near_duplicate_edges": len(pairs), "normalized_duplicate_edges": sum(p["normalized_exact"] for p in pairs),
            "partition_sizes": dict(Counter(row["partition"] for row in rows)),
            "development_fold_sizes": dict(sorted(Counter(row["fold"] for row in rows if row["fold"] is not None).items())),
        })
    meta = json.loads(audit.read_text(encoding="utf-8"))
    if (meta["benchmark_sha256"], meta["benchmark_count"], meta["configuration"],
        meta["split_sha256"], meta["grouping_pairs_sha256"]) != (
            benchmark_sha256, len(texts), CONFIG, digest(path), digest(pairs_path)):
        raise ValueError("Frozen VAL-7 split or input integrity check failed")
    rows = [{"benchmark_id": int(row["benchmark_id"]), "group_id": int(row["group_id"]),
             "partition": row["partition"], "fold": int(row["fold"]) if row["fold"] else None}
            for row in read_csv(path)]
    if [row["benchmark_id"] for row in rows] != list(range(len(texts))):
        raise ValueError("Frozen VAL-7 split IDs are out of sequence")
    membership = {(row["group_id"], row["partition"], row["fold"]) for row in rows}
    if len(membership) != len({row["group_id"] for row in rows}):
        raise ValueError("Frozen VAL-7 split divides a similarity group")
    return rows
