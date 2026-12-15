"""Verify and read the fixed Phase 1 annotation snapshot without running Stanza."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from study_i_pos.alignment import CONTENT, LANGUAGES, LEXICAL, METHOD, UPOS

WORD_FIELDS = (
    "language", "sentence_id", "word_id", "token_id", "surface", "lemma", "upos", "token_surface",
    "char_start", "char_end", "is_mwt", "start", "end", "mapping_status", "mapping_detail",
    "approximate_timing", "annotation_method", "model_package",
)
SOURCE_FIELDS = ("language", "source_row_id", "in_scanned_window")
LINK_FIELDS = ("language", "word_id", "source_row_id", "relationship")
COUNT_FIELDS = ("original_rows", "eligible_rows", "linguistic_words", "lexical_words", "content_words")
SUMMARY_FIELDS = ("language", *COUNT_FIELDS, "execution_status", "research_status", *(f"{tag}_count" for tag in UPOS))
SNAPSHOT_FILES = ("linguistic_words.csv", "source_rows.csv", "word_source_links.csv", "pos_summary.csv")
KINDS = {"one_to_one", "one_row_to_many_words", "many_rows_to_one_word", "many_to_many", "ambiguous_candidate"}
SUCCESS = {"executed", "cache_hit"}


@dataclass
class LanguageSnapshot:
    words: list[dict[str, str]]
    associations: dict[str, list[str]]
    counts: dict[str, int]
    phase1_execution: str
    phase1_research: str


@dataclass
class Snapshot:
    languages: dict[str, LanguageSnapshot]
    errors: dict[str, str]
    hashes: dict[str, str]


def read_table(data: bytes, columns: tuple[str, ...], filename: str) -> dict[str, list[dict[str, str]]]:
    """Read UTF-8 CSV bytes into language groups and enforce the expected columns."""
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if not set(columns).issubset(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f"{filename}: missing or duplicate columns")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in reader:
        language = row.get("language")
        if language not in LANGUAGES:
            raise ValueError(f"{filename} record ending at line {reader.line_num}: unexpected language {language!r}")
        groups[language].append(row)
    return groups


def identifier(value: str) -> int:
    """Validate a canonical zero-based integer ID used in Phase 1 joins."""
    if value is None or not value.isascii() or not value.isdecimal() or str(int(value)) != value:
        raise ValueError(f"invalid identifier {value!r}")
    return int(value)


def unique_rows(records: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    """Index a language-local source or word table, rejecting duplicate identifiers."""
    indexed = {}
    for row in records:
        if None in row or None in row.values():
            raise ValueError(f"malformed CSV record for {key} {row.get(key)!r}")
        value = row[key]
        identifier(value)
        if value in indexed:
            raise ValueError(f"duplicate {key} {value}")
        indexed[value] = row
    return indexed


def validate_language(
    words: list[dict[str, str]], rows: list[dict[str, str]], links: list[dict[str, str]],
    summaries: list[dict[str, str]], report: dict, selected: bool,
) -> LanguageSnapshot:
    """Compare recomputed counts and ensure every link has a valid eligible endpoint."""
    if len(summaries) != 1 or not selected:
        raise ValueError("Phase 1 language was not selected or has missing/duplicate summary records")
    summary = summaries[0]
    execution, research = summary["execution_status"], summary["research_status"]
    if (execution not in SUCCESS or report.get("execution_status") not in SUCCESS
            or research != "unvalidated" or research != report.get("research_status")):
        raise ValueError(f"Phase 1 status is unusable ({execution}, {research}) or disagrees with its manifest")
    if not words or not rows:
        raise ValueError("Phase 1 word or source table is empty for this language")
    word_index = unique_rows(words, "word_id")
    sources = unique_rows(rows, "source_row_id")
    if any(row["in_scanned_window"] not in {"True", "False"} for row in rows):
        raise ValueError("unknown scanned-window membership")
    for word in words:
        identifier(word["sentence_id"])
        identifier(word["token_id"])
        if word["annotation_method"] != METHOD or word["mapping_status"] not in {"mapped", "unmapped", "ambiguous"}:
            raise ValueError(f"unexpected annotation method or mapping status at word {word['word_id']}")

    associations: dict[str, list[str]] = defaultdict(list)
    resolved: set[str] = set()
    seen = set()
    for link in links:
        word_id, source_id = link["word_id"], link["source_row_id"]
        relationship = link["relationship"]
        pair = word_id, source_id
        if (None in link or None in link.values() or pair in seen or word_id not in word_index or source_id not in sources
                or sources[source_id]["in_scanned_window"] != "True" or relationship not in KINDS):
            raise ValueError(f"duplicate, dangling, invalid or excluded word/source link {pair}")
        if (relationship == "ambiguous_candidate") != (word_index[word_id]["mapping_status"] == "ambiguous"):
            raise ValueError(f"word/source link disagrees with the mapping status {pair}")
        seen.add(pair)
        associations[word_id].append(source_id)
        if relationship != "ambiguous_candidate":
            resolved.add(word_id)
    if resolved != {w["word_id"] for w in words if w["mapping_status"] == "mapped"}:
        raise ValueError("resolved links do not agree with mapped word IDs")

    tags = Counter(word["upos"] for word in words)
    counts = {
        "original_rows": len(rows),
        "eligible_rows": sum(row["in_scanned_window"] == "True" for row in rows),
        "linguistic_words": len(words), "word_source_links": len(links),
        "lexical_words": sum(tags[tag] for tag in LEXICAL), "content_words": sum(tags[tag] for tag in CONTENT),
    }
    verification = {field: counts[field] for field in COUNT_FIELDS}
    verification.update({f"{tag}_count": tags[tag] for tag in UPOS})
    for field, measured in verification.items():
        if summary[field] != str(measured):
            raise ValueError(f"Phase 1 summary {field}={summary[field]!r}, recomputed {measured}")
    return LanguageSnapshot(words, {key: sorted(ids, key=int) for key, ids in associations.items()},
                            counts, execution, research)


def load_snapshot(folder: Path) -> Snapshot:
    """Fingerprint every fixed input, keeping independent validation results by language."""
    hashes = {}
    tables = []
    for filename, columns in (
        ("linguistic_words.csv", WORD_FIELDS), ("source_rows.csv", SOURCE_FIELDS),
        ("word_source_links.csv", LINK_FIELDS), ("pos_summary.csv", SUMMARY_FIELDS),
    ):
        data = (folder / filename).read_bytes()
        hashes[filename] = hashlib.sha256(data).hexdigest()
        tables.append(read_table(data, columns, filename))
    data = (folder / "run_manifest.json").read_bytes()
    hashes["run_manifest.json"] = hashlib.sha256(data).hexdigest()
    manifest = json.loads(data)
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("languages"), dict)
            or not isinstance(manifest.get("selected_languages"), list)):
        raise ValueError("Phase 1 manifest lacks language statuses or selections")
    languages, errors = {}, {}
    for language in LANGUAGES:
        try:
            records = [table.get(language, []) for table in tables]
            report = manifest["languages"].get(language)
            if not isinstance(report, dict):
                raise ValueError("Phase 1 run manifest has no language report")
            languages[language] = validate_language(
                *records, report, language in manifest["selected_languages"],
            )
        except ValueError as error:
            errors[language] = str(error)
    return Snapshot(languages, errors, hashes)
