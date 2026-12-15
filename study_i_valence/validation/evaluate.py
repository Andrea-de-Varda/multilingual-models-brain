"""VAL-3A and VAL-3B evaluation populations, sensitivity, and criteria."""

from collections import Counter
from dataclasses import replace
from decimal import Decimal
from statistics import mean

import numpy as np

from study_i_pos.alignment import CONTENT, LEXICAL, proportion
from study_i_valence.analysis import METHODS
from study_i_valence.lexicon import CandidateGroup, Lexicon, SEVERE_RANGE, normalize_score

from .metrics import Pair, arrays, measure, unique_pairs
from .references import Rating, Reference

THRESHOLDS = (Decimal("0.25"), SEVERE_RANGE, Decimal("0.75"), None)
VIEWS = ("assigned_form", "common_surface", "indirect_lemma")
FUNCTION_POS = frozenset({"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"})
OVERLAP_GATE = 30
COVERAGE_GATE = 0.60
SPEARMAN_GATE = 0.60
MAE_GATE = 0.35


def threshold_name(threshold: Decimal | None) -> str:
    """Provide a stable explicit name for the no-abstention policy."""
    return str(threshold) if threshold is not None else "none"


def nrc_value(group: CandidateGroup, threshold: Decimal | None) -> float | None:
    """Apply a diagnostic threshold using the unchanged Phase 2 distinct-source mean."""
    if threshold is not None and group.normalized_range > threshold:
        return None
    raw = group.raw_mean
    if raw is None:
        raw = mean(value for _, value in sorted({(r.source, r.raw) for r in group.entries}))
    return float(normalize_score(raw))


def pair(key: str, score: float, native: Rating, source_key: str, group: CandidateGroup,
         word: dict[str, str] | None = None, via: str = "") -> Pair:
    """Keep provenance alongside a projected reference pair for local audit."""
    return Pair(key, score, native.value, source_key, word["word_id"] if word else "",
                word["upos"] if word else "", via, group.collision, float(group.normalized_range),
                native.pos, native.sense, native.sd, native.n)


def resource_pairs(reference: Reference, nrc: Lexicon, threshold: Decimal | None) -> tuple[list[Pair], dict]:
    """Match both inventories by unique normalized key and report abstentions before comparison."""
    keys = sorted(reference.groups.keys() & nrc.groups.keys())
    counts = {
        "native_rows": reference.row_count, "native_keys": len(reference.groups), "nrc_keys": len(nrc.groups),
        "overlapping_keys": len(keys), "native_ambiguous_keys": 0, "nrc_abstained_keys": 0,
        "either_ambiguous_keys": 0,
    }
    pairs = []
    for key in keys:
        native_status, native = reference.resolve(key)
        group = nrc.groups[key]
        score = nrc_value(group, threshold)
        counts["native_ambiguous_keys"] += native_status == "ambiguous"
        counts["nrc_abstained_keys"] += score is None
        counts["either_ambiguous_keys"] += native is None or score is None
        if native is not None and score is not None:
            pairs.append(pair(key, score, native, key, group))
    return pairs, counts


def study_pairs(
    words: list[dict[str, str]], reference: Reference, nrc: Lexicon,
    method: str, threshold: Decimal | None,
) -> tuple[dict[str, list[Pair]], dict]:
    """Evaluate the assigned key, original surface reference, and isolated lemma-only evidence."""
    prefix = METHODS[method]
    views: dict[str, list[Pair]] = {view: [] for view in VIEWS}
    counts: Counter = Counter()
    for word in words:
        tag = word["upos"]
        if tag not in LEXICAL:
            continue
        counts.update(["eligible_tokens"])
        if tag in CONTENT:
            counts.update(["eligible_content_tokens"])
        assigned = word[f"{prefix}_matched_form"]
        if not assigned:
            continue
        group = nrc.groups[assigned]
        score = nrc_value(group, threshold)
        if score is None:
            counts.update(["nrc_abstained_tokens"])
            continue
        counts.update(["scored_tokens"])
        if tag in CONTENT:
            counts.update(["scored_content_tokens"])
        form_status, assigned_native = reference.resolve(assigned)
        surface = word["normalized_surface"]
        surface_status, surface_native = reference.resolve(surface)
        lemma = word["normalized_lemma"]
        _, lemma_native = reference.resolve(lemma)
        via = word[f"{prefix}_lookup_method"]
        if assigned_native:
            views["assigned_form"].append(pair(assigned, score, assigned_native, assigned, group, word, via))
        if surface_native:
            views["common_surface"].append(pair(surface, score, surface_native, assigned, group, word, via))
        elif surface_status == "absent" and lemma_native and surface:
            views["indirect_lemma"].append(pair(lemma, score, lemma_native, assigned, group, word, via))
        counts["assigned_native_ambiguous_tokens"] += form_status == "ambiguous"
        counts["surface_native_ambiguous_tokens"] += surface_status == "ambiguous"
    extra = {key: counts[key] for key in (
        "eligible_tokens", "eligible_content_tokens", "scored_tokens", "scored_content_tokens",
        "nrc_abstained_tokens", "assigned_native_ambiguous_tokens", "surface_native_ambiguous_tokens",
    )}
    extra["nrc_token_coverage"] = proportion(counts["scored_tokens"], counts["eligible_tokens"])
    extra["nrc_content_coverage"] = proportion(counts["scored_content_tokens"], counts["eligible_content_tokens"])
    return views, extra


def subgroup_metrics(views: dict[str, list[Pair]], method: str) -> list[dict]:
    """Use unique reference items within each explicit POS, lookup, and collision stratum."""
    rows = []
    buckets = {
        "lookup": ("surface", "lemma"),
        "collision": ("unique", "repeated_equivalent", "nonsevere_conflict", "severe_conflict"),
        "upos": LEXICAL,
        "word_class": ("content", "function", "proper_noun", "other_lexical"),
    }
    for view in ("assigned_form", "common_surface"):
        groups = {pair.upos: ("proper_noun" if pair.upos == "PROPN" else "content" if pair.upos in CONTENT
                              else "function" if pair.upos in FUNCTION_POS else "other_lexical") for pair in views[view]}
        for field, categories in buckets.items():
            for category in categories:
                data = [p for p in views[view] if category == {
                    "lookup": p.via, "collision": p.collision, "upos": p.upos, "word_class": groups[p.upos],
                }[field]]
                metrics = measure(unique_pairs(data))
                rows.append({"method": method, "view": view, "dimension": field, "group": category,
                             "paired_tokens": len(data), "descriptive_only": metrics["pairs"] < OVERLAP_GATE} | metrics)
    return rows


def paired_fallback_references(views: dict[str, list[Pair]]) -> tuple[list[Pair], list[Pair], int]:
    """Evaluate the same fallback predictions against both native references where both exist."""
    assigned = {p.word_id: p for p in views["assigned_form"] if p.via == "lemma"}
    common = [p for p in views["common_surface"] if p.word_id in assigned]
    lemma_keys: dict[str, set[str]] = {}
    for p in common:
        lemma_keys.setdefault(p.key, set()).add(assigned[p.word_id].key)
    mixed = {surface for surface, keys in lemma_keys.items() if len(keys) > 1}
    filtered = [p for p in common if p.key not in mixed]
    lemma = [replace(assigned[p.word_id], key=p.key) for p in filtered]
    return unique_pairs(lemma), unique_pairs(filtered), len(mixed)


def native_coverage(words: list[dict[str, str]], reference: Reference) -> list[dict]:
    """Quantify native-resource availability without selecting or combining ratings."""
    results = []
    for population, rows in (
        ("lexical", [row for row in words if row["upos"] in LEXICAL]),
        ("content", [row for row in words if row["upos"] in CONTENT]),
    ):
        for basis in ("surface", "lemma", "either"):
            statuses = []
            keys: dict[str, bool] = {}
            for row in rows:
                surface, lemma = row["normalized_surface"], row["normalized_lemma"]
                forms = (surface, lemma) if basis == "either" else (surface if basis == "surface" else lemma,)
                hit = any(reference.resolve(form)[1] is not None for form in forms)
                for form in forms:
                    if form:
                        keys[form] = reference.resolve(form)[1] is not None
                statuses.append((bool(row["fallback_normalized_valence"]), hit))
            edges = Counter(statuses)
            results.append({
                "population": population, "native_lookup_basis": basis, "eligible_tokens": len(rows),
                "nrc_val2_scored": sum(nrc for nrc, _ in statuses), "native_scored": sum(native for _, native in statuses),
                "native_token_coverage": proportion(sum(native for _, native in statuses), len(rows)),
                "nrc_and_native": edges[True, True], "nrc_only": edges[True, False],
                "native_only": edges[False, True], "neither": edges[False, False],
                "normalized_types": len(keys), "native_scored_types": sum(keys.values()),
                "native_type_coverage": proportion(sum(keys.values()), len(keys)),
            })
    return results


def criteria(coverage: float, metrics: dict | None) -> dict:
    """Report each of the prespecified gates and retain independent failure statuses."""
    coverage_pass = coverage >= COVERAGE_GATE
    overlap_pass = spearman_pass = mae_pass = None
    statuses = [] if coverage_pass else ["coverage_failure"]
    if metrics is None:
        statuses.append("resource_unavailable")
    else:
        overlap_pass = metrics["pairs"] >= OVERLAP_GATE
        spearman_pass = metrics["spearman"] >= SPEARMAN_GATE if metrics["spearman"] is not None else None
        mae_pass = metrics["mae"] <= MAE_GATE if metrics["mae"] is not None else None
        if not overlap_pass:
            statuses.append("insufficient_overlap")
        if spearman_pass is False or mae_pass is False or overlap_pass and spearman_pass is None:
            statuses.append("agreement_criterion_not_met")
        if coverage_pass and overlap_pass and spearman_pass and mae_pass:
            statuses.append("provisional_lexical_agreement_supported")
    statuses.append("contextual_interpretation_unvalidated")
    return {
        "content_coverage": coverage, "coverage_pass": coverage_pass,
        "assigned_form_pairs": metrics["pairs"] if metrics else None, "overlap_pass": overlap_pass,
        "spearman": metrics["spearman"] if metrics else None, "spearman_pass": spearman_pass,
        "mae": metrics["mae"] if metrics else None, "mae_pass": mae_pass, "statuses": "|".join(statuses),
    }


def score_bins(pairs: list[Pair]) -> list[dict]:
    """Aggregate score pairs into coarse bins without exposing lexical items."""
    predicted, reference = arrays(pairs)
    cut = np.linspace(-1, 1, 9)
    counts = np.histogram2d(reference, predicted, bins=(cut, cut))[0]
    return [
        {"reference_bin": j, "nrc_bin": i, "pairs": int(counts[j, i])}
        for j in range(len(cut) - 1) for i in range(len(cut) - 1)
    ]
