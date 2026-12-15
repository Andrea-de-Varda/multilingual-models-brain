"""Verify the frozen Phase 2 manifest and reproduce the word scores for integrity checks."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from study_i_common.io import digest, write_csv, write_json
from study_i_common.runs import ACTIVE, HISTORICAL, verify_history
from study_i_pos.alignment import LANGUAGES
from study_i_valence import analysis, lexicon, review, snapshot

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "annotations" / "study_i"
VALENCE = PHASE1 / "valence"


@dataclass
class Verified:
    words: dict[str, list[dict[str, str]]]
    lexicons: dict[str, lexicon.Lexicon]
    coverage: dict[tuple[str, str], float]
    provenance: dict


def csv_value(value: Any) -> str:
    """Recreate CSV's representation of one Phase 2 output value for exact comparison."""
    return "" if value is None else str(value)


def verify_rows(actual: list[dict[str, str]], expected: list[dict]) -> None:
    """Check all columns and all word IDs, regardless of record ordering."""
    key = lambda row: (row["language"], row["word_id"])
    index = {key(row): row for row in actual}
    if len(index) != len(actual) or len(index) != len(expected):
        raise ValueError("Phase 2 word counts or word ID uniqueness differ from offline reproduction")
    for row in expected:
        if index.get(key(row)) != {column: csv_value(value) for column, value in row.items()}:
            raise ValueError(f"Phase 2 candidate, score, status, or metadata differs for word {key(row)}")


def validate_parameters(manifest: dict) -> None:
    """Reject changes to the fixed Phase 2 archive and annotation configuration."""
    expected = {
        "normalization": lexicon.NORMALIZATION, "severe_normalized_range_above": float(lexicon.SEVERE_RANGE),
        "aggregation": "mean across distinct (English source form, raw valence) pairs",
        "fallback": "only when normalized surface is absent", "score_transform": "2 * raw_valence - 1",
        "content_target": analysis.CONTENT_TARGET, "review_seed": review.REVIEW_SEED,
    }
    if manifest.get("parameters") != expected or manifest.get("selected_languages") != list(LANGUAGES):
        raise ValueError("Phase 2 manifest does not describe the original full annotation configuration")
    resource = manifest["resource"]
    if (resource["archive_sha256"] != lexicon.OFFICIAL_SHA256 or resource["version"] != "1"
            or resource["translations"] != "August 2022"):
        raise ValueError("Phase 2 resource provenance does not identify the verified NRC VAD release")
    files = manifest["implementation_files_sha256"]
    active = ACTIVE.get()
    selected = active.inputs.get("lexical") if active is not None else None
    source = verify_history() if selected is None and (HISTORICAL / "snapshot.json").is_file() else ROOT
    for name, sha256 in files.items():
        relative = name if name.startswith("study_i_pos/") else f"study_i_valence/{name}"
        observed = selected[1]["implementation_sha256"].get(relative) if selected else digest(source/relative)
        if observed != sha256:
            raise ValueError(f"The fixed Phase 2 implementation differs at {name}")
    sha256 = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if sha256 != manifest["implementation_sha256"]:
        raise ValueError("Phase 2 implementation fingerprint differs from its member hashes")


def verify(
    archive_path: Path, phase1_dir: Path, phase2_dir: Path, original_words: Path,
    private: Path, keep_lexicons: set[str],
) -> Verified:
    """Replay the verified pipeline in memory and compare every existing word record."""
    manifest_path = phase2_dir / "valence_run_manifest.json"
    summary_path = phase2_dir / "valence_summary.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    validate_parameters(manifest)
    if digest(archive_path) != lexicon.OFFICIAL_SHA256:
        raise ValueError("Local NRC archive SHA-256 differs from the Phase 2 manifest")
    phase1 = snapshot.load_snapshot(phase1_dir)
    if phase1.errors or phase1.hashes != manifest["phase1_input_sha256"]:
        raise ValueError("Phase 1 input validation or manifest hash comparison failed")
    with summary_path.open(encoding="utf-8-sig", newline="") as stream:
        aggregate = list(csv.DictReader(stream))
    summary = {(r["language"], r["method"]): r for r in aggregate}
    if len(summary) != len(aggregate) or set(summary) != {
        (language, method) for language in LANGUAGES for method in analysis.METHODS
    }:
        raise ValueError("Phase 2 summary lacks complete, unique language-method pairs")
    lexicons, expected_rows, coverage = {}, [], {}
    with lexicon.open_resource(archive_path) as resource:
        for language in LANGUAGES:
            source = phase1.languages[language]
            translated = resource.translation(language)
            if language in keep_lexicons:
                lexicons[language] = translated
            results = analysis.annotate(source.words, translated)
            for method in analysis.METHODS:
                expected = analysis.summarize(method, results, True)
                previous = summary[language, method]
                if (previous["execution_status"] != "executed"
                        or any(previous.get(k) != csv_value(v) for k, v in expected.items())):
                    raise ValueError(f"Phase 2 summary differs from offline verification for {language}/{method}")
                coverage[language, method] = expected["content_coverage"]
            expected_rows.extend(analysis.word_exports(results, source))
        if resource.hashes != manifest["resource"]["members_sha256"]:
            raise ValueError("NRC language-file or README hashes differ from the Phase 2 manifest")
    provenance = {
        "phase1_sha256": phase1.hashes, "phase2_manifest_sha256": digest(manifest_path),
        "phase2_summary_sha256": digest(summary_path), "phase2_implementation_sha256": manifest["implementation_sha256"],
        "nrc_archive_sha256": lexicon.OFFICIAL_SHA256, "nrc_member_sha256": manifest["resource"]["members_sha256"],
        "phase2_parameters": manifest["parameters"], "words_verified": len(expected_rows),
    }
    path = original_words
    if not path.exists():
        path = private / "phase2-verification" / "lexical_valence.csv"
        write_csv(path, expected_rows, list(analysis.WORD_EXPORT_FIELDS))
        write_json(path.with_name("manifest.json"), provenance | {"word_sha256": digest(path)})
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    verify_rows(records, expected_rows)
    provenance.update({"word_sha256": digest(path), "word_source": "fixed_export" if path == original_words
                       else "separate_offline_verification_snapshot"})
    words = {language: [] for language in LANGUAGES}
    for row in records:
        words[row["language"]].append(row)
    return Verified(words, lexicons, coverage, provenance)
