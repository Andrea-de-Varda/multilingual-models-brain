"""Annotation strategies, coverage denominators and surface/lemma diagnostics."""

import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from statistics import mean, median, pstdev

from study_i_pos.alignment import CONTENT, LEXICAL, UPOS, proportion

from .lexicon import CandidateGroup, Lexicon, normalize, normalize_score
from .snapshot import LanguageSnapshot, WORD_FIELDS

METHODS = {"VAL-1": "surface", "VAL-2": "fallback", "VAL-2B": "lemma"}
CONTENT_TARGET = 0.60
MATCH_FIELDS = (
    "status", "lookup_method", "matched_form", "raw_valence", "normalized_valence", "entry_count",
    "candidate_count", "raw_min", "raw_max", "raw_sd", "normalized_range", "collision",
    "normalization_collision", "translation_collision",
)
WORD_EXPORT_FIELDS = (
    *WORD_FIELDS, "source_row_ids", "eligible", "content_word", "normalized_surface", "normalized_lemma",
    *(f"{method}_{name}" for method in METHODS.values() for name in MATCH_FIELDS),
)


@dataclass(frozen=True)
class Match:
    status: str
    via: str | None = None
    key: str | None = None
    candidates: CandidateGroup | None = None

    @property
    def value(self) -> Decimal | None:
        """Return the normalized score, including exact neutral as a real value."""
        raw = self.candidates.raw_mean if self.candidates else None
        return normalize_score(raw) if raw is not None else None

    def columns(self, prefix: str) -> dict:
        """Represent matched candidates and uncertainty without turning missing scores into zeros."""
        group = self.candidates
        values = (
            self.status, self.via, self.key, group.raw_mean if group else None, self.value,
            len(group.entries) if group else None, group.distinct if group else None,
            group.raw_min if group else None, group.raw_max if group else None, group.raw_sd if group else None,
            group.normalized_range if group else None, group.collision if group else None,
            group.normalization_collision if group else None, group.translation_collision if group else None,
        )
        return {f"{prefix}_{name}": value for name, value in zip(MATCH_FIELDS, values, strict=True)}


@dataclass
class WordResult:
    word: dict[str, str]
    surface_key: str
    lemma_key: str
    matches: dict[str, Match]

    @property
    def eligible(self) -> bool:
        """Use the Phase 1 lexical UPOS definition."""
        return self.word["upos"] in LEXICAL

    @property
    def content(self) -> bool:
        """Use the Phase 1 content-word definition, including PROPN."""
        return self.word["upos"] in CONTENT


def lookup(key: str, via: str, lexicon: Lexicon) -> Match:
    """Look up a single normalized form and abstain on a severe conflict."""
    group = lexicon.groups.get(key)
    if group is None:
        return Match("unmatched", via)
    status = f"{via}_match" if group.raw_mean is not None else "ambiguous_collision"
    return Match(status, via, key, group)


def annotate(words: list[dict[str, str]], lexicon: Lexicon | None) -> list[WordResult]:
    """Apply the three methods independently, reusing only identical primitive lookups."""
    result = []
    for word in words:
        surface_key, lemma_key = normalize(word["surface"]), normalize(word["lemma"])
        if word["upos"] not in LEXICAL:
            surface = fallback = lemma = Match("excluded_word")
        elif lexicon is None:
            surface = fallback = lemma = Match("unavailable_resource")
        else:
            surface = lookup(surface_key, "surface", lexicon)
            lemma = lookup(lemma_key, "lemma", lexicon)
            fallback = lemma if surface.status == "unmatched" else surface
        result.append(WordResult(word, surface_key, lemma_key, {
            "VAL-1": surface, "VAL-2": fallback, "VAL-2B": lemma,
        }))
    return result


def word_exports(results: list[WordResult], snapshot: LanguageSnapshot) -> list[dict]:
    """Export one row per original word with the original ID, timing and source associations."""
    rows = []
    for item in results:
        row = {field: item.word[field] for field in WORD_FIELDS}
        row.update(source_row_ids=json.dumps([int(i) for i in snapshot.associations.get(row["word_id"], [])]),
                   eligible=item.eligible, content_word=item.content,
                   normalized_surface=item.surface_key, normalized_lemma=item.lemma_key)
        for method, prefix in METHODS.items():
            row.update(item.matches[method].columns(prefix))
        rows.append(row)
    return rows


def matched_types(eligible: list[WordResult], method: str, attr: str, available: bool) -> dict:
    """A normalized type is covered if any eligible occurrence receives that method's score."""
    keys = [getattr(item, attr) for item in eligible]
    universe = {key for key in keys if key}
    covered = {key for item, key in zip(eligible, keys, strict=True)
               if key and item.matches[method].value is not None}
    prefix = attr.removesuffix("_key")
    return {
        f"{prefix}_types": len(universe), f"{prefix}_types_scored": len(covered) if available else None,
        f"{prefix}_type_coverage": proportion(len(covered), len(universe)) if available else None,
        f"missing_{prefix}_tokens": keys.count(""),
    }


def summarize(method: str, results: list[WordResult], available: bool) -> dict:
    """Measure content, token, type, collision and score statistics for one language and method."""
    eligible = [item for item in results if item.eligible]
    content = [item for item in eligible if item.content]
    no_propn = [item for item in content if item.word["upos"] != "PROPN"]
    matches = [item.matches[method] for item in eligible]
    scores = [m.value for m in matches if m.value is not None]
    content_scores = sum(item.matches[method].value is not None for item in content)
    no_propn_scores = sum(item.matches[method].value is not None for item in no_propn)
    statuses = Counter(m.status for m in matches)
    coverage = proportion(content_scores, len(content)) if available else None
    return {
        "eligible_words": len(eligible), "excluded_words": len(results) - len(eligible),
        "scored_tokens": len(scores) if available else None,
        "token_coverage": proportion(len(scores), len(eligible)) if available else None,
        "content_words": len(content), "content_scored": content_scores if available else None,
        "content_coverage": coverage, "content_without_propn": len(no_propn),
        "content_without_propn_scored": no_propn_scores if available else None,
        "content_without_propn_coverage": proportion(no_propn_scores, len(no_propn)) if available else None,
        "lemma_fallback_matches": statuses["lemma_match"] if method == "VAL-2" and available else None,
        "unmatched_tokens": statuses["unmatched"] if available else None,
        "unmatched_rate": proportion(statuses["unmatched"], len(eligible)) if available else None,
        "ambiguous_tokens": statuses["ambiguous_collision"] if available else None,
        "ambiguous_rate": proportion(statuses["ambiguous_collision"], len(eligible)) if available else None,
        "unavailable_resource_tokens": statuses["unavailable_resource"],
        "tokens_hitting_any_key": len(scores) + statuses["ambiguous_collision"] if available else None,
        "token_coverage_without_abstention": (
            proportion(len(scores) + statuses["ambiguous_collision"], len(eligible)) if available else None
        ),
        "content_coverage_without_abstention": (
            proportion(content_scores + sum(item.matches[method].status == "ambiguous_collision" for item in content),
                       len(content)) if available else None
        ),
        "tokens_with_conflicting_scores": (
            sum(m.candidates.collision in {"nonsevere_conflict", "severe_conflict"} for m in matches if m.candidates)
            if available else None
        ),
        "mean_valence": float(mean(scores)) if scores else None, "median_valence": float(median(scores)) if scores else None,
        "valence_sd": float(pstdev(scores)) if scores else None,
        "min_valence": float(min(scores)) if scores else None, "max_valence": float(max(scores)) if scores else None,
        "neutral_scores": scores.count(Decimal(0)) if available else None,
        "coverage_status": ("not_evaluated" if coverage is None
                            else "target_met" if coverage >= CONTENT_TARGET else "coverage_failed"),
    } | matched_types(eligible, method, "surface_key", available) | matched_types(eligible, method, "lemma_key", available)


def pos_coverage(method: str, results: list[WordResult], available: bool) -> list[dict]:
    """Measure eligible token coverage for each POS while retaining counts of excluded categories."""
    counts = Counter(item.word["upos"] if item.word["upos"] in UPOS else "UNRESOLVED" for item in results)
    scored = Counter(item.word["upos"] for item in results if item.matches[method].value is not None)
    return [
        {"upos": tag, "tokens": counts[tag], "eligible_tokens": counts[tag] if tag in LEXICAL else 0,
         "scored_tokens": scored[tag] if available else None,
         "coverage": proportion(scored[tag], counts[tag]) if available and tag in LEXICAL else None}
        for tag in (*UPOS, "UNRESOLVED")
    ]


def compare_methods(results: list[WordResult], available: bool) -> dict:
    """Compare VAL-1 and VAL-2B scores on the same tokens, without context adjudication."""
    eligible = [item for item in results if item.eligible]
    pairs = [(item.matches["VAL-1"], item.matches["VAL-2B"]) for item in eligible]
    scores = [(surface.value, lemma.value) for surface, lemma in pairs
              if surface.value is not None and lemma.value is not None]
    differences = [lemma - surface for surface, lemma in scores]
    absolute = [abs(delta) for delta in differences]
    surface_scored = sum(s.value is not None for s, _ in pairs)
    lemma_scored = sum(l.value is not None for _, l in pairs)
    disagreements = {
        "both_scored": len(scores), "surface_only_scored": surface_scored - len(scores),
        "lemma_only_scored": lemma_scored - len(scores),
        "lemma_minus_surface_coverage": proportion(lemma_scored - surface_scored, len(eligible)),
        "changed_scores": sum(delta != 0 for delta in differences),
        "mean_signed_difference": float(mean(differences)) if differences else None,
        "median_signed_difference": float(median(differences)) if differences else None,
        "mean_absolute_difference": float(mean(absolute)) if absolute else None,
        "median_absolute_difference": float(median(absolute)) if absolute else None,
        "opposite_sign": sum(surface * lemma < 0 for surface, lemma in scores),
        "scored_lemmas_behind_severe_surface": sum(s.status == "ambiguous_collision" and l.value is not None
                                                  for s, l in pairs),
        "normalized_form_differences": sum(item.surface_key != item.lemma_key for item in eligible),
        "lookup_outcome_differences": sum(
            (s.value, s.key, s.candidates) != (l.value, l.key, l.candidates) for s, l in pairs
        ),
    }
    return disagreements if available else dict.fromkeys(disagreements)
