"""Build TR counts, exposure, completed-sentence features and exact contributions."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from study_i_pos.alignment import CONTENT, LEXICAL, UPOS
from study_i_valence.contextual.data import Sentence

from .grid import BLOCK_TRS, LONG, N_TRS, STEP, STOP, TRAIL, event_bin, overlap, span_blocks, union_duration
from .inputs import METHODS, Frozen, Score

REPRESENTATIONS = ("sentence_end", "duration_overlap", "trailing_window")
UNAVAILABLE = Score(None, "artifact_unavailable")


def mean(values: Iterable[float]) -> float | None:
    """Return a missing mean for an empty denominator."""
    data = list(values)
    return math.fsum(data) / len(data) if data else None


def fraction(num: float, den: float) -> float | None:
    """Return a missing proportion for a zero denominator."""
    return num / den if den else None


def interval(row: dict) -> tuple[float | None, float | None, str]:
    """Audit the original interval without clipping its timestamps."""
    if row["start"] in ("", None) or row["end"] in ("", None):
        return None, None, "missing_time"
    start, end = float(row["start"]), float(row["end"])
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end <= STOP):
        return None, None, "invalid_interval"
    if event_bin(end) < 0:
        return start, end, "invalid_end"
    return start, end, "assigned"


def base(language: str, tr: int) -> dict:
    """The unique primary key for every complete temporal table."""
    return {"language": language, "tr_index": tr}


def source_features(rows: list[dict], spans: list[tuple[float, float]], lo: float, hi: float) -> dict:
    """Summarize source endings separately from within-TR interval exposure."""
    durations = [float(row["end"]) - float(row["start"]) for row in rows]
    raw_counts = [len(row["raw_text"]) for row in rows]
    nonspace = [sum(not char.isspace() for char in row["raw_text"]) for row in rows]
    occupied = union_duration(spans, lo, hi)
    total_overlap = math.fsum(overlap(a, b, lo, hi) for a, b in spans)
    return {"source_count": len(rows), "source_rate": len(rows) / STEP,
            "source_duration_mean_s": mean(durations), "source_duration_sum_s": math.fsum(durations),
            "source_nonspace_chars_mean": mean(nonspace), "source_chars_total": sum(raw_counts),
            "source_nonspace_chars_total": sum(nonspace), "source_no_end_event": not rows,
            "source_span_overlap_sum_s": total_overlap, "source_span_union_s": occupied,
            "source_timestamp_coverage": occupied / STEP, "source_overlap_excess_s": max(0.0, total_overlap - occupied)}


def pos_features(words: list[dict]) -> dict:
    """Reuse the Phase 1 denominators and separate surface-word timing diagnostics."""
    tags = Counter(word["upos"] for word in words)
    lexical = sum(tags[tag] for tag in LEXICAL)
    content = sum(tags[tag] for tag in CONTENT)
    result = {"ud_word_count": len(words), "ud_word_rate": len(words) / STEP, "lexical_count": lexical,
              "content_count": content, "function_count": lexical - content,
              "content_proportion": fraction(content, lexical), "function_proportion": fraction(lexical - content, lexical),
              "punctuation_count": tags["PUNCT"], "unknown_upos_count": len(words) - sum(tags[tag] for tag in UPOS if tag != "X"),
              "split_word_count": sum(word["split"] for word in words), "merged_word_count": sum(word["merged"] for word in words),
              "approximate_timing_count": sum(word["approximate_timing"] == "True" for word in words),
              "mwt_word_count": sum(word["is_mwt"] == "True" for word in words),
              "mapped_count": sum(word["mapping_status"] == "mapped" for word in words),
              "word_no_end_event": not words}
    result.update({f"{tag}_count": tags[tag] for tag in UPOS})
    result.update({f"{tag}_proportion": fraction(tags[tag], lexical) for tag in LEXICAL})
    return result


def lexical_features(language: str, words: list[dict], lexical: dict[tuple[str, str], Score]) -> dict:
    """Evaluate VAL-2 lexical and content denominators independently of sentence availability."""
    result = {}
    for domain, tags in (("lex", LEXICAL), ("content", CONTENT)):
        eligible = {row["word_id"] for row in words if row["upos"] in tags}
        picked = {identifier: lexical.get((language, identifier), UNAVAILABLE) for identifier in sorted(eligible, key=int)}
        counts = Counter(item.status for item in picked.values())
        values = {identifier: item.value for identifier, item in picked.items() if item.value is not None}
        values_count = len(values)
        fields = {"eligible": len(eligible), "scored": values_count, "unmatched": counts["unmatched"],
                  "severe_conflict": counts["ambiguous_collision"], "other_unavailable": (
                      len(eligible) - values_count - counts["unmatched"] - counts["ambiguous_collision"]),
                  "coverage": fraction(values_count, len(eligible)), "mean": mean(values.values()),
                  "mean_absolute": mean(map(abs, values.values())),
                  "sum": math.fsum(values.values()) if values or not eligible else None,
                  "missing_mean": not values, "no_eligible_words": not eligible,
                  "eligible_word_ids": list(picked), "scored_word_ids": list(values)}
        result.update({f"val2_{domain}_{key}": value for key, value in fields.items()})
    return result


@dataclass(frozen=True)
class Segment:
    """One reconstructed sentence with verified temporal bounds."""

    language: str
    sentence_id: int
    start: float
    end: float
    words: int
    potential_fragment: bool

    @classmethod
    def from_sentence(cls, sentence: Sentence) -> "Segment":
        """Validate boundaries before an interval can contribute."""
        start, end, status = interval({"start": sentence.start, "end": sentence.end})
        if status != "assigned" or start is None or end is None:
            raise ValueError(f"Sentence has unusable bounds: {sentence.language}/{sentence.sentence_id}")
        return cls(sentence.language, sentence.sentence_id, start, end, sentence.word_count, sentence.potential_truncation)

    @property
    def key(self) -> tuple[str, str]:
        return self.language, str(self.sentence_id)

    @property
    def source_blocks(self) -> tuple[int, ...]:
        return span_blocks(self.start, self.end)


def event_values(events: list[tuple[Segment, Score]], tr_end: float, trailing: bool) -> dict:
    """Aggregate complete-sentence events with explicit observed/missing distinctions."""
    valid = [(sentence, score.value) for sentence, score in events if score.value is not None]
    values = [value for _, value in valid]
    result = {"event_count": len(events), "valid_count": len(valid), "unavailable_count": len(events) - len(valid),
              "mean": mean(values), "sum": math.fsum(values) if values or not events else None,
              "coverage": fraction(len(valid), len(events)), "missing_mean": not valid, "no_event": not events,
              "sentence_ids": [s.sentence_id for s, _ in events], "valid_sentence_ids": [s.sentence_id for s, _ in valid]}
    if trailing:
        result["latest_valid_age_s"] = tr_end - max(s.end for s, _ in valid) if valid else None
    return result


def duration_values(events: list[tuple[Segment, Score]], lo: float, hi: float) -> dict:
    """Preserve raw overlap multiplicity and compute occupied time using interval unions."""
    scores = [(s, item.value, overlap(s.start, s.end, lo, hi)) for s, item in events]
    spans = [(s.start, s.end) for s, _, _ in scores]
    valid = [(s, value, weight) for s, value, weight in scores if value is not None]
    valid_occupied = union_duration([(s.start, s.end) for s, _, _ in valid], lo, hi)
    occupied = union_duration(spans, lo, hi)
    valid_overlap = math.fsum(weight for _, _, weight in valid)
    missing_overlap = math.fsum(weight for _, value, weight in scores if value is None)
    total_overlap = valid_overlap + missing_overlap
    weighted = math.fsum(weight * value for _, value, weight in valid)
    return {"event_count": len(events), "valid_count": len(valid), "unavailable_count": len(events) - len(valid),
            "mean": fraction(weighted, valid_overlap), "exposure_score": weighted / STEP if valid or not events else None,
            "overlap_sum_s": total_overlap, "valid_overlap_sum_s": valid_overlap, "missing_overlap_sum_s": missing_overlap,
            "occupied_union_s": occupied, "valid_union_s": valid_occupied,
            "missing_only_union_s": max(0.0, occupied - valid_occupied), "uncovered_s": max(0.0, STEP - occupied),
            "overlap_excess_s": max(0.0, total_overlap - occupied), "coverage": fraction(valid_occupied, occupied),
            "missing_mean": not valid, "no_event": not events,
            "sentence_ids": [s.sentence_id for s, _ in events], "valid_sentence_ids": [s.sentence_id for s, _, _ in valid]}


def sentence_contribution(sentence: Segment, tr: int, representation: str, scores: dict[str, dict]) -> dict:
    """Retain enough underlying content timing to filter contributions by future CV fold."""
    lo, hi = STEP * tr, STEP * (tr + 1)
    block = tr // BLOCK_TRS
    blocks = sentence.source_blocks
    return base(sentence.language, tr) | {
        "representation": representation, "sentence_id": sentence.sentence_id,
        "start": sentence.start, "end": sentence.end, "duration_s": sentence.end - sentence.start,
        "assigned_block": block, "source_blocks": list(blocks), "crosses_source_blocks": len(blocks) > 1,
        "source_outside_assigned_block": any(index != block for index in blocks),
        "source_earlier_block": any(index < block for index in blocks), "source_later_block": any(index > block for index in blocks),
        "uses_future_sentence_content": sentence.end > hi,
        "overlap_s": overlap(sentence.start, sentence.end, lo, hi) if representation == "duration_overlap" else None,
        "score_age_s": hi - sentence.end if representation == "trailing_window" else None,
        "over_30_s": sentence.end - sentence.start > LONG,
    } | {f"{method}_status": scores[method].get(sentence.key, UNAVAILABLE).status for method in METHODS}


def selection(segments: list[Segment], tr: int, representation: str) -> list[Segment]:
    """Select sentence contributions by the declared temporal rule."""
    lo, hi = STEP * tr, STEP * (tr + 1)
    if representation == "sentence_end":
        return [s for s in segments if lo < s.end <= hi]
    if representation == "duration_overlap":
        return [s for s in segments if overlap(s.start, s.end, lo, hi)]
    if representation == "trailing_window":
        return [s for s in segments if hi - TRAIL < s.end <= hi]
    raise ValueError(f"Unknown representation {representation}")


def contextual_features(language: str, tr: int, sentences: list[Segment], scores: dict[str, dict],
                        representation: str) -> dict:
    """Compute one method-separated contextual TR row."""
    lo, hi = STEP * tr, STEP * (tr + 1)
    out = base(language, tr)
    for method in METHODS:
        events = [(s, scores[method].get(s.key, UNAVAILABLE)) for s in sentences]
        fields = duration_values(events, lo, hi) if representation == "duration_overlap" else event_values(
            events, hi, representation == "trailing_window")
        out.update({f"{method}_{name}": val for name, val in fields.items()})
    return out


def aggregate(frozen: Frozen, languages: tuple[str, ...]) -> tuple[dict, dict, list[Segment]]:
    """Build every primary and sensitivity grid while preserving exact local joins."""
    tables = {name: [] for name in ("inventory", "source_features", "pos_features", "lexical_features", *REPRESENTATIONS)}
    for name in REPRESENTATIONS:
        tables[f"{name}_exclude_over_30_s"] = []
    details = {"source_to_tr": [], "word_to_tr": [], "sentence_to_tr": []}
    all_segments = []
    for language in languages:
        sources = defaultdict(list)
        words = defaultdict(list)
        spans = []
        for row in frozen.sources[language]:
            start, end, status = interval(row)
            tr = event_bin(end) if status == "assigned" else -1
            if tr >= 0:
                spans.append((start, end))
                sources[tr].append(row)
            details["source_to_tr"].append(base(language, tr) | {
                "source_row_id": row["source_row_id"], "start": row["start"], "end": row["end"], "status": status})
        for word in frozen.words[language]:
            start, end, status = interval(word)
            tr = event_bin(end) if status == "assigned" else -1
            if tr >= 0:
                words[tr].append(word)
            lexical = frozen.lexical.get((language, word["word_id"]), UNAVAILABLE)
            details["word_to_tr"].append(base(language, tr) | {
                "word_id": word["word_id"], "sentence_id": word["sentence_id"], "upos": word["upos"],
                "start": word["start"], "end": word["end"], "source_row_ids": word["source_row_ids"],
                "mapping_status": word["mapping_status"], "approximate_timing": word["approximate_timing"],
                "split": word["split"], "merged": word["merged"], "status": status,
                "val2_status": lexical.status, "val2_score": lexical.value})
        segments = [Segment.from_sentence(sentence) for sentence in frozen.sentences if sentence.language == language]
        all_segments.extend(segments)
        for tr in range(N_TRS):
            key = base(language, tr)
            lo, hi = STEP * tr, STEP * (tr + 1)
            tables["inventory"].append(key | {"tr_start_s": lo, "tr_end_s": hi, "block": tr // BLOCK_TRS,
                                               "tr_duration_s": STEP} | frozen.language_quality[language])
            tables["source_features"].append(key | source_features(sources[tr], spans, lo, hi))
            tables["pos_features"].append(key | pos_features(words[tr]))
            tables["lexical_features"].append(key | lexical_features(language, words[tr], frozen.lexical))
            for name in REPRESENTATIONS:
                matching = selection(segments, tr, name)
                tables[name].append(contextual_features(language, tr, matching, frozen.scores, name))
                short = [s for s in matching if s.end - s.start <= LONG]
                tables[f"{name}_exclude_over_30_s"].append(contextual_features(language, tr, short, frozen.scores, name))
                details["sentence_to_tr"].extend(sentence_contribution(s, tr, name, frozen.scores) for s in matching)
    return tables, details, all_segments


def sentence_audit(segments: list[Segment], languages: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """Report outlier timing, potential fragments, word counts and block crossings."""
    details = [{"language": s.language, "sentence_id": s.sentence_id, "start": s.start, "end": s.end,
                "duration_s": s.end - s.start, "word_count": s.words, "potential_final_fragment": s.potential_fragment,
                "over_15_s": s.end - s.start > 15, "over_30_s": s.end - s.start > LONG,
                "crosses_block": len(s.source_blocks) > 1, "source_blocks": list(s.source_blocks),
                "overlapping_trs": sum(overlap(s.start, s.end, i * STEP, (i + 1) * STEP) > 0 for i in range(N_TRS))}
               for s in segments]
    summary = []
    for scope in (*languages, "ALL"):
        rows = [r for r in details if scope == "ALL" or r["language"] == scope]
        longest = max(rows, key=lambda row: row["duration_s"])
        attrs = {}
        for metric in ("duration_s", "word_count"):
            values = np.array([r[metric] for r in rows])
            attrs |= {f"{metric}_{key}": float(value) for key, value in
                      zip(("min", "p25", "median", "p75", "max"), np.quantile(values, [0, .25, .5, .75, 1]), strict=True)}
            attrs[f"{metric}_mean"] = float(values.mean())
        summary.append({"language": scope, "sentences": len(rows), "potential_final_fragments": sum(r["potential_final_fragment"] for r in rows),
                        "crosses_multiple_trs": sum(r["overlapping_trs"] > 1 for r in rows),
                        "crosses_blocks": sum(r["crosses_block"] for r in rows), "over_15_s": sum(r["over_15_s"] for r in rows),
                        "over_30_s": sum(r["over_30_s"] for r in rows), "longest_language": longest["language"],
                        "longest_sentence_id": longest["sentence_id"], "longest_start": longest["start"],
                        "longest_end": longest["end"], "longest_words": longest["word_count"]} | attrs)
    return summary, details
