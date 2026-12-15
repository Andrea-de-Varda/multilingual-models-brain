"""Recover original sentence substrings and temporal provenance from frozen tables."""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from study_i_common.io import digest
from study_i_valence.snapshot import load_snapshot


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a frozen UTF-8 table."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class Sentence:
    language: str
    sentence_id: int
    text: str
    char_start: int
    char_end: int
    source_row_ids: tuple[int, ...]
    start: float | None
    end: float | None
    word_count: int
    source_row_count: int
    alignment_status: str
    final_segment: bool
    terminal_punctuation: bool
    potential_truncation: bool
    dialogue_marker: bool
    boundary_status: str


def recover(language: str, words: list[dict], rows: list[dict], associations: dict,
            expected_hash: str) -> list[Sentence]:
    """Slice the original contiguous text using the outermost parser token offsets."""
    rows = sorted((r for r in rows if r["in_scanned_window"] == "True"), key=lambda r: int(r["source_row_id"]))
    source = {}
    offset = 0
    for row in rows:
        edge = offset + len(row["raw_text"])
        if (int(row["char_start"]), int(row["char_end"])) != (offset, edge):
            raise ValueError(f"{language}: source character offsets differ from Phase 1 reconstruction")
        source[int(row["source_row_id"])] = row
        offset = edge + 1
    text = " ".join(r["raw_text"] for r in rows)
    if hashlib.sha256(text.encode()).hexdigest() != expected_hash:
        raise ValueError(f"{language}: reconstructed text hash mismatch")
    grouped = defaultdict(list)
    for word in words:
        grouped[int(word["sentence_id"])].append(word)
    result = []
    previous_end = 0
    for sentence_id, group in sorted(grouped.items()):
        spans = [(int(w["char_start"]), int(w["char_end"])) for w in group if w["char_start"] and w["char_end"]]
        if not spans:
            raise ValueError(f"{language}/{sentence_id}: no recoverable character spans")
        left, right = min(a for a, _ in spans), max(b for _, b in spans)
        if not 0 <= left < right <= len(text):
            raise ValueError(f"{language}/{sentence_id}: out-of-bounds sentence span")
        ids = tuple(sorted({int(i) for w in group for i in associations.get(w["word_id"], [])}))
        has_boundary_crossing = any(int(source[i]["char_start"]) < left or int(source[i]["char_end"]) > right for i in ids)
        alignment = "mapped" if ids and all(w["mapping_status"] == "mapped" for w in group) else "review_alignment"
        boundary = ("overlapping_sentence_spans" if left < previous_end else
                    "crosses_source_row_boundary" if has_boundary_crossing else
                    "uncovered_preceding_text" if text[previous_end:left].strip() else "source_row_boundaries")
        value = text[left:right]
        terminal = bool(re.search(r"""[.!?…。！？؟।॥]['"’”»）)\]]*\s*$""", value))
        final = sentence_id == max(grouped)
        result.append(Sentence(language, sentence_id, value, left, right, ids,
                               min(float(source[i]["start"]) for i in ids) if ids else None,
                               max(float(source[i]["end"]) for i in ids) if ids else None,
                               len(group), len(ids), alignment, final, terminal, final and not terminal,
                               bool(re.search(r"""["«»“”]|(?:^|\s)[—–-](?:\s|$)""", value)), boundary))
        previous_end = max(previous_end, right)
    return result


def inventory(directory: Path, phase2_manifest: Path) -> tuple[list[Sentence], dict]:
    """Validate all joins and compare frozen Phase 1 file hashes to the Phase 2 manifest."""
    phase1 = load_snapshot(directory)
    expected = json.loads(phase2_manifest.read_text(encoding="utf-8"))["phase1_input_sha256"]
    if phase1.errors or phase1.hashes != expected:
        raise ValueError(f"Frozen Phase 1 validation or manifest check failed: {phase1.errors}")
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    rows = read_csv(directory / "source_rows.csv")
    sentences = [
        sentence for language, data in phase1.languages.items()
        for sentence in recover(language, data.words, [r for r in rows if r["language"] == language],
                                data.associations, manifest["languages"][language]["text_sha256"])
    ]
    owners = defaultdict(set)
    for sentence in sentences:
        for row_id in sentence.source_row_ids:
            owners[sentence.language, row_id].add(sentence.sentence_id)
    return sentences, {
        "phase1_sha256": phase1.hashes, "phase2_manifest_sha256": digest(phase2_manifest),
        "eligible_rows": sum(r["in_scanned_window"] == "True" for r in rows),
        "ud_words": sum(len(d.words) for d in phase1.languages.values()), "sentences": len(sentences),
        "linked_rows": len(owners), "rows_with_multiple_sentences": sum(len(v) > 1 for v in owners.values()),
    }


def benchmark(path: Path) -> list[dict]:
    """Check independent Tuckute positivity scores against their theoretical 1–7 bounds."""
    output = [{"benchmark_id": i, "text": r["sentence"], "human_positivity": float(r["rating_valence_mean"])}
              for i, r in enumerate(read_csv(path))]
    if len({r["text"] for r in output}) != len(output) or any(
        not r["text"].strip() or not math.isfinite(r["human_positivity"]) or not 1 <= r["human_positivity"] <= 7
        for r in output
    ):
        raise ValueError("Invalid benchmark text, duplicate sentence or positivity score")
    return output
