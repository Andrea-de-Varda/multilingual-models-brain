"""Load Study I transcriptions and align contextual parser words to source timing."""

import csv
import hashlib
import io
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

LANGUAGES = ("af", "nl", "fa", "fr", "lt", "mr", "no", "ro", "es", "ta", "tr", "vi")
PILOT = ("ro", "fr", "es", "vi")
SCAN_END = 260.0
UPOS = tuple("ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split())
LEXICAL = tuple(tag for tag in UPOS if tag not in {"PUNCT", "SYM", "X"})
CONTENT = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})
METHOD = "stanza_native_upos"


@dataclass
class SourceRow:
    language: str
    source_row_id: int
    raw_text: str | None
    start: float | None
    end: float | None
    in_scanned_window: bool | None
    char_start: int | None = None
    char_end: int | None = None


@dataclass
class ValidationIssue:
    language: str
    issue: str
    severity: str
    source_row_id: int | None
    related_source_row_id: int | None
    detail: str


@dataclass
class Transcript:
    checksum: str
    rows: list[SourceRow]
    issues: list[ValidationIssue]


def parse_timestamp(value: str | None) -> float | None:
    """Return a finite timestamp or None, leaving raw values available in the audit."""
    try:
        timestamp = float(value) if value is not None else math.nan
    except ValueError:
        return None
    return timestamp if math.isfinite(timestamp) else None


def load_transcript(path: Path, language: str) -> Transcript:
    """Validate all CSV records and assign IDs before any stimulus restriction."""
    data = path.read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    required = {"text", "start", "end"}
    if not required.issubset(header):
        missing = sorted(required.difference(header))
        return Transcript(checksum, [], [
            ValidationIssue(language, "missing_columns", "error", None, None, ", ".join(missing)),
        ])
    if len(set(header)) != len(header):
        return Transcript(checksum, [], [
            ValidationIssue(language, "duplicate_columns", "error", None, None, repr(header)),
        ])

    rows: list[SourceRow] = []
    issues: list[ValidationIssue] = []
    previous: SourceRow | None = None
    for row_id, values in enumerate(reader):
        record = {column: values[i] if i < len(values) else None for i, column in enumerate(header)}
        raw_text = record["text"]
        start, end = (parse_timestamp(record[column]) for column in ("start", "end"))
        within = end <= SCAN_END if end is not None else None
        row = SourceRow(language, row_id, raw_text, start, end, within)
        rows.append(row)
        if len(values) != len(header):
            issues.append(ValidationIssue(language, "malformed_record", "error", row_id, None, repr(values)))
        if raw_text is None or raw_text == "":
            issues.append(ValidationIssue(language, "missing_text", "error", row_id, None, repr(raw_text)))
        elif not raw_text.strip():
            issues.append(ValidationIssue(language, "empty_text", "error", row_id, None, repr(raw_text)))
        for column, value in (("start", start), ("end", end)):
            if value is None:
                issues.append(ValidationIssue(
                    language, "invalid_timestamp", "error", row_id, None, f"{column}={record[column]!r}",
                ))
            elif value < 0:
                issues.append(ValidationIssue(
                    language, "negative_timestamp", "error", row_id, None, f"{column}={value}",
                ))
        if start is not None and end is not None and start > end:
            issues.append(ValidationIssue(language, "reversed_interval", "error", row_id, None, f"{start} > {end}"))
        if within is False:
            issues.append(ValidationIssue(language, "outside_window", "info", row_id, None, f"end={end}"))
        if previous is not None:
            for column in ("start", "end"):
                current, prior = getattr(row, column), getattr(previous, column)
                if current is not None and prior is not None and current < prior:
                    issues.append(ValidationIssue(
                        language, "timestamp_order", "warning", row_id, previous.source_row_id,
                        f"{column} decreases from {prior} to {current}",
                    ))
        previous = row

    # Sort a separate view for the overlap audit. The source and inference order stays intact.
    intervals = sorted(
        (row.start, row.end, row.source_row_id) for row in rows
        if row.start is not None and row.end is not None and row.start < row.end
    )
    active: list[tuple[float, int]] = []
    for start, end, row_id in intervals:
        active = [(prior_end, prior_id) for prior_end, prior_id in active if prior_end > start]
        for prior_end, prior_id in active:
            first, second = sorted((row_id, prior_id))
            issues.append(ValidationIssue(
                language, "overlap", "warning", second, first,
                f"positive overlap of {min(end, prior_end) - start:.6g} s",
            ))
        active.append((end, row_id))
    return Transcript(checksum, rows, issues)


def reconstruct(rows: list[SourceRow]) -> str:
    """Join eligible rows with one space and record half-open Python character spans."""
    parts = []
    offset = 0
    for row in rows:
        row.char_start = row.char_end = None
        if row.in_scanned_window and row.raw_text is not None:
            row.char_start = offset
            row.char_end = offset + len(row.raw_text)
            parts.append(row.raw_text)
            offset = row.char_end + 1
    return " ".join(parts)


@dataclass
class ParserWord:
    surface: str
    lemma: str | None
    upos: str | None


@dataclass
class ParserToken:
    sentence_id: int
    surface: str
    char_start: int | None
    char_end: int | None
    words: list[ParserWord]


@dataclass
class LinguisticWord:
    language: str
    sentence_id: int
    word_id: int
    token_id: int
    surface: str
    lemma: str | None
    upos: str | None
    token_surface: str
    char_start: int | None
    char_end: int | None
    is_mwt: bool
    start: float | None
    end: float | None
    mapping_status: str
    mapping_detail: str | None
    approximate_timing: bool | None
    annotation_method: str
    model_package: str


@dataclass
class WordLink:
    language: str
    word_id: int
    source_row_id: int
    relationship: str


def align_tokens(
    language: str, text: str, rows: list[SourceRow], tokens: list[ParserToken], model_package: str,
) -> tuple[list[LinguisticWord], list[WordLink]]:
    """Resolve word links from parent token offsets and derive intervals from linked rows."""
    spanned = [row for row in rows if row.char_start is not None and row.char_end > row.char_start]
    row_ends = [row.char_end for row in spanned]
    valid_spans = sorted(
        (token.char_start, token.char_end, token_id) for token_id, token in enumerate(tokens)
        if token.char_start is not None and token.char_end is not None
        and 0 <= token.char_start < token.char_end <= len(text)
    )
    valid_ids = {token_id for _, _, token_id in valid_spans}
    overlapping_ids: set[int] = set()
    max_end, max_id = 0, -1
    for left, right, token_id in valid_spans:
        if left < max_end:
            overlapping_ids.update((max_id, token_id))
        if right > max_end:
            max_end, max_id = right, token_id

    words: list[LinguisticWord] = []
    links: list[WordLink] = []
    matches: list[list[SourceRow]] = []
    for token_id, token in enumerate(tokens):
        left, right = token.char_start, token.char_end
        candidates = []
        status, detail = "mapped", None
        if token_id not in valid_ids:
            status, detail = "unmapped", "invalid_token_span"
        else:
            for index in range(bisect_right(row_ends, left), len(spanned)):
                row = spanned[index]
                if row.char_start >= right:
                    break
                if text[max(left, row.char_start):min(right, row.char_end)].strip():
                    candidates.append(row)
            if not candidates:
                status, detail = "unmapped", "no_nonwhitespace_source_overlap"
            elif token_id in overlapping_ids:
                status, detail = "ambiguous", "overlapping_parser_token_spans"
            elif token.surface.split() != text[left:right].split():
                status, detail = "ambiguous", "token_surface_differs_from_span"
        if not token.words:
            raise ValueError(f"Stanza token {token_id} ({token.surface!r}, span {left}:{right}) has no UD words")
        for word in token.words:
            word_id = len(words)
            words.append(LinguisticWord(
                language, token.sentence_id, word_id, token_id, word.surface, word.lemma, word.upos,
                token.surface, left, right, len(token.words) > 1, None, None, status, detail, None,
                METHOD, model_package,
            ))
            matches.append(candidates)

    row_degrees = Counter(
        row.source_row_id for word, candidates in zip(words, matches, strict=True)
        if word.mapping_status == "mapped" for row in candidates
    )
    for word, candidates in zip(words, matches, strict=True):
        if word.mapping_status != "mapped":
            links.extend(WordLink(language, word.word_id, row.source_row_id, "ambiguous_candidate")
                         for row in candidates)
            continue
        merged = len(candidates) > 1
        split = any(row_degrees[row.source_row_id] > 1 for row in candidates)
        if all(row.start is not None and row.end is not None and 0 <= row.start <= row.end
               for row in candidates):
            word.start = min(row.start for row in candidates)
            word.end = max(row.end for row in candidates)
            word.approximate_timing = split or merged
        for row in candidates:
            row_split = row_degrees[row.source_row_id] > 1
            if row_split and merged:
                relationship = "many_to_many"
            elif row_split:
                relationship = "one_row_to_many_words"
            elif merged:
                relationship = "many_rows_to_one_word"
            else:
                relationship = "one_to_one"
            links.append(WordLink(language, word.word_id, row.source_row_id, relationship))
    return words, links


def source_alignment(
    rows: list[SourceRow], words: list[LinguisticWord], links: list[WordLink],
) -> dict[int, str]:
    """Measure resolved coverage of every non-whitespace character in eligible rows."""
    word_by_id = {word.word_id: word for word in words}
    spans: dict[int, set[int]] = {}
    by_id = {row.source_row_id: row for row in rows}
    for link in links:
        if link.relationship != "ambiguous_candidate":
            word, row = word_by_id[link.word_id], by_id[link.source_row_id]
            spans.setdefault(row.source_row_id, set()).update(
                range(max(word.char_start, row.char_start), min(word.char_end, row.char_end))
            )
    result = {}
    for row in rows:
        if not row.in_scanned_window:
            continue
        expected = {i for i, char in enumerate(row.raw_text or "", start=row.char_start or 0)
                    if not char.isspace()}
        covered = expected & spans.get(row.source_row_id, set())
        result[row.source_row_id] = (
            "unmapped" if not covered else "mapped" if covered == expected else "partial"
        )
    return result


def proportion(numerator: int, denominator: int) -> float | None:
    """Compute a proportion and preserve undefined denominators as missing."""
    return numerator / denominator if denominator else None


def summarize(
    language: str, rows: list[SourceRow], words: list[LinguisticWord] | None, links: list[WordLink],
) -> dict[str, str | int | float | None]:
    """Summarize alignment and tag distributions, with None for unavailable inference."""
    eligible = sum(row.in_scanned_window is True for row in rows)
    summary = {
        "language": language, "original_rows": len(rows), "eligible_rows": eligible,
        "excluded_rows": sum(row.in_scanned_window is False for row in rows),
        "unknown_window_rows": sum(row.in_scanned_window is None for row in rows),
    }
    alignments = source_alignment(rows, words, links) if words is not None else {}
    states = Counter(alignments.values())
    tags = Counter(word.upos for word in words or [])
    usable_links = [link for link in links if link.relationship != "ambiguous_candidate"]
    row_degrees = Counter(link.source_row_id for link in usable_links)
    word_degrees = Counter(link.word_id for link in usable_links)
    resolved = sum(tags[tag] for tag in UPOS)
    lexical = sum(tags[tag] for tag in LEXICAL)
    content = sum(tags[tag] for tag in CONTENT)
    word_count = len(words or [])
    annotation = {
        "linguistic_words": word_count, "mapped_rows": states["mapped"],
        "partial_rows": states["partial"], "unmapped_rows": states["unmapped"],
        "source_row_coverage": proportion(states["mapped"], eligible),
        "any_link_row_coverage": proportion(states["mapped"] + states["partial"], eligible),
        "split_rows": sum(count > 1 for count in row_degrees.values()),
        "merged_words": sum(count > 1 for count in word_degrees.values()),
        "mwt_words": sum(word.is_mwt for word in words or []),
        "ambiguous_words": sum(word.mapping_status == "ambiguous" for word in words or []),
        "unmapped_words": sum(word.mapping_status == "unmapped" for word in words or []),
        "unknown_or_unresolved": word_count - resolved + tags["X"],
        "invalid_or_missing_upos": word_count - resolved,
        "lexical_words": lexical, "content_words": content,
        "content_word_proportion": proportion(content, lexical),
        "unknown_or_unresolved_proportion": proportion(word_count - resolved + tags["X"], word_count),
    }
    for tag in UPOS:
        annotation[f"{tag}_count"] = tags[tag]
        annotation[f"{tag}_proportion"] = proportion(tags[tag], lexical if tag in LEXICAL else word_count)
    if words is None:
        annotation = dict.fromkeys(annotation)
    return summary | annotation
