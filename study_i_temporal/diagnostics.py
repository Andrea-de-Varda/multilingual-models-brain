"""Quantify temporal coverage, feature redundancy, durations and fold exposure."""

import itertools
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata

from study_i_pos.alignment import LEXICAL, UPOS

from .features import REPRESENTATIONS, fraction, mean
from .grid import BLOCK, N_TRS
from .inputs import METHODS

SOURCE_UNITS = {
    "source_count": "rows", "source_rate": "rows/s", "source_duration_mean_s": "s", "source_duration_sum_s": "s",
    "source_nonspace_chars_mean": "characters/row", "source_chars_total": "characters",
    "source_nonspace_chars_total": "characters", "source_no_end_event": "indicator", "source_span_overlap_sum_s": "s",
    "source_span_union_s": "s", "source_timestamp_coverage": "fraction", "source_overlap_excess_s": "s",
}
CONSTRUCT = {"val4": "signed sentiment polarity", "val5": "signed sentiment polarity",
             "xlmr": "English-trained evoked positivity", "mbert": "English-trained evoked positivity"}
FEATURE_RELATIONSHIPS = {
    "source_rate": "source_count / 2 s",
    "ud_word_rate": "ud_word_count / 2 s",
    "lexical_UPOS_proportions": "Sum of all 14 lexical proportions is one where lexical count > 0",
    "content_count": "ADJ_count + ADV_count + NOUN_count + PROPN_count + VERB_count",
    "function_count": "lexical_count minus content_count",
    "content_proportion": "content_count / lexical_count; equals the sum of those five lexical proportions",
    "function_proportion": "one minus content_proportion where lexical count > 0",
    "punctuation_count": "Alias of PUNCT_count",
    "cardiff_calibrated_diagnostic": "An affine transformation of the corresponding signed polarity before clipping. TR-01 does not export it.",
    "xlmr_positivity": "A learned linear function of the selected embeddings before clipping; not independent of those embeddings.",
    "mbert_positivity": "A learned linear function of the selected embeddings before clipping; not independent of those embeddings.",
}


def registry(tables: dict) -> list[dict]:
    """Describe every output feature, its denominator and downstream role."""
    spec = []
    for table, rows in tables.items():
        if table == "inventory" or table.endswith("_exclude_over_30_s"):
            continue
        for column in rows[0]:
            if column in {"language", "tr_index"}:
                continue
            private = column.endswith("_ids")
            role = "diagnostic"
            dependency = FEATURE_RELATIONSHIPS.get(column, "")
            quality = "offline annotation; Marathi/Tamil external threshold failures; Vietnamese word-boundary warning"
            if table == "source_features":
                source, construct, unit = "Phase 1 source rows", "timestamp coverage or ending events", SOURCE_UNITS[column]
                aggregation = "interval overlap and union" if "span" in column or "coverage" in column or "excess" in column else "source-row ending events"
                denominator = "TR duration" if column in ("source_rate", "source_timestamp_coverage") else "source rows ending in TR"
                role = "rate covariate" if column == "source_rate" else "timing diagnostic"
                quality = "timestamps do not independently establish acoustic activity"
                missing = "blank when no ending row" if column.endswith("_mean") or "_mean_" in column else "zero if no contributions"
            elif table == "pos_features":
                source, construct, aggregation = "POS-1 Stanza and inherited source-row links", "UD POS", "UD ending events"
                unit = "words/s" if column == "ud_word_rate" else "fraction" if column.endswith("_proportion") else (
                    "indicator" if column.startswith("word_no") else "words")
                denominator = "lexical UD words, excluding PUNCT, SYM, X" if unit == "fraction" else (
                    "TR duration" if column == "ud_word_rate" else "assigned UD words")
                missing = "blank when no lexical denominator" if unit == "fraction" else "zero if no contributions"
                role = "composition candidate; omit redundant components" if unit == "fraction" else (
                    "rate covariate" if column == "ud_word_rate" else "count diagnostic")
                if column.endswith("_proportion") and column.split("_")[0] in LEXICAL:
                    dependency = "corresponding UPOS count / lexical_count; proportions sum to one"
                if column.endswith("_count") and column.split("_")[0] in UPOS:
                    dependency = "counts from the same UD word events"
            elif table == "lexical_features":
                _, subset, field = column.split("_", 2)
                source, construct = "VAL-2 NRC VAD with lemma fallback", "lexical valence"
                aggregation = "UD ending events"
                unit = ("valence [-1,1]" if field == "mean" else "absolute valence [0,1]" if field == "mean_absolute"
                        else "valence score sum" if field == "sum" else "fraction" if field == "coverage" else
                        "indicator" if field in {"no_eligible_words", "missing_mean"} else "word IDs" if private else "words")
                private |= field in ("mean", "mean_absolute", "sum")
                denominator = ("lexical words" if subset == "lex" else "content words") + (
                    " with usable scores" if field in {"mean", "mean_absolute"} else "")
                quality = "Spanish alone met all previous VAL-2 gates; no native Study I validation"
                role = "exploratory affect candidate" if private and not column.endswith("_ids") else "coverage or join diagnostic"
                dependency = "VAL-2 scores on a subset of POS-1 word events"
                missing = ("blank if no eligible words" if field == "coverage" else
                           "blank when no usable scores; empty eligible event sum is zero" if field in {"mean", "mean_absolute", "sum"}
                           else "explicit count or indicator")
            else:
                method, field = column.split("_", 1)
                source, construct, aggregation = METHODS[method], CONSTRUCT[method], table
                score_unit = "polarity [-1,1]" if method.startswith("val") else "positivity [1,7]"
                unit = ("s" if field.endswith("_s") else "fraction" if field == "coverage" else
                        "indicator" if field in {"missing_mean", "no_event"} else "sentence IDs" if private else
                        score_unit if field == "mean" else "score sum" if field == "sum" else
                        "score × overlap seconds / 2 s" if field == "exposure_score" else "sentences")
                private |= field in ("mean", "sum", "exposure_score")
                quality = ("offline/non-causal with respect to sentence completion" if table == "duration_overlap" else
                           "completed sentences only; earlier block carry-in is possible" if table == "trailing_window"
                           else "completed sentence ending event; sentence source may cross folds")
                role = ("primary context feature" if field == "mean" and table == "sentence_end" else
                        "exploratory sensitivity feature" if private and not field.endswith("_ids") else "coverage or join diagnostic")
                dependency = {"xlmr": FEATURE_RELATIONSHIPS["xlmr_positivity"], "mbert": FEATURE_RELATIONSHIPS["mbert_positivity"]}.get(
                    method, "Cardiff signed p(positive) minus p(negative)")
                denominator = ("positive-overlap valid spans for mean; occupied union for coverage; TR duration for exposure"
                               if table == "duration_overlap" else "completed sentence events; valid events for score mean")
                missing = ("blank for no valid contribution; a no-event sum/exposure is structural zero"
                           if field in {"mean", "sum", "exposure_score"} else "blank for zero denominator or no valid age"
                           if field in {"coverage", "latest_valid_age_s"} else "explicit count, duration or indicator")
            spec.append({"table": table, "feature": column, "source": source, "construct": construct,
                         "aggregation": aggregation, "units": unit, "denominator": denominator, "missing_rule": missing,
                         "dependencies": dependency, "quality_flag": quality, "downstream_role": role, "local_only": private})
    return spec


def number_array(rows: list[dict], column: str) -> np.ndarray:
    """Keep structural zeros and missing values distinct."""
    return np.array([np.nan if row[column] is None else float(row[column]) for row in rows])


def paired(x: np.ndarray, y: np.ndarray, rank: bool = False) -> tuple[int, float | None]:
    """Calculate a correlation on the explicitly intersected finite observations."""
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = x[valid], y[valid]
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return len(a), None
    if rank:
        a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    result = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return len(a), float(np.clip(result, -1, 1))


def distribution(values: np.ndarray) -> dict:
    """Summarize finite observations, flag exactly and mostly constant features."""
    observed = values[np.isfinite(values)]
    if not len(observed):
        return {"n_finite": 0, "n_missing": len(values), "n_zero": 0, "variance": None, "constant": None, "near_constant": None}
    largest = int(np.unique(observed, return_counts=True)[1].max())
    return {"n_finite": len(observed), "n_missing": len(values) - len(observed), "n_zero": int((observed == 0).sum()),
            "mean": float(observed.mean()), "variance": float(observed.var()), "sd": float(observed.std()),
            "constant": bool(np.ptp(observed) == 0), "dominant_value_fraction": largest / len(observed),
            "near_constant": largest / len(observed) >= .95} | dict(zip(
               ("min", "p25", "median", "p75", "max"), map(float, np.quantile(observed, (0, .25, .5, .75, 1))), strict=True))


def feature_audit(tables: dict, spec: list[dict], languages: tuple[str, ...]) -> tuple[list[dict], list[dict], list[dict]]:
    """Measure coverage, distribution and lag-one pairs within the same language only."""
    coverage, private, public = [], [], []
    for field in spec:
        name, table = field["feature"], field["table"]
        if name.endswith("_ids"):
            continue
        values = {language: number_array([r for r in tables[table] if r["language"] == language], name)
                  for language in languages}
        for scope in (*languages, "ALL"):
            parts = list(values.values()) if scope == "ALL" else [values[scope]]
            vector = np.concatenate(parts)
            stats = distribution(vector)
            identity = {"language": scope, "table": table, "feature": name, "n_total": len(vector)}
            coverage.append(identity | {key: stats[key] for key in ("n_finite", "n_missing")}
                            | {"coverage": stats["n_finite"] / len(vector)})
            n_lag, lag = paired(np.concatenate([v[:-1] for v in parts]), np.concatenate([v[1:] for v in parts]))
            series = identity | stats | {"lag1_pairs": n_lag, "lag1_pearson": lag}
            private.append(series)
            if table == "lexical_features" and field["local_only"]:
                continue
            if field["local_only"]:
                series = {key: value for key, value in series.items() if key not in {"min", "max", "p25", "median", "p75"}}
                if stats["n_finite"] < 5:
                    series = identity | {key: stats[key] for key in ("n_finite", "n_missing")}
            public.append(series)
    return coverage, private, public


def analysis_columns() -> dict[str, list[str]]:
    """Predefine interpretable numeric columns for cross-family pairwise redundancy."""
    columns = {
        "source_features": ["source_count", "source_rate", "source_timestamp_coverage", "source_duration_mean_s"],
        "pos_features": ["ud_word_count", "ud_word_rate", "content_count", "lexical_count", "content_proportion",
                         "function_proportion", *(f"{tag}_proportion" for tag in LEXICAL)],
        "lexical_features": [f"val2_{d}_{s}" for d in ("lex", "content") for s in ("coverage", "mean", "mean_absolute")],
    }
    for representation in REPRESENTATIONS:
        columns[representation] = [f"{method}_mean" for method in METHODS]
    return columns


def redundancy(tables: dict, languages: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """Evaluate every predefined pair separately by language and pooled TRs."""
    columns = analysis_columns()
    group = defaultdict(dict)
    for table, names in columns.items():
        rows = tables[table]
        for language in languages:
            local = [r for r in rows if r["language"] == language]
            group[language].update({(table, name): number_array(local, name) for name in names})
    group["ALL"] = {key: np.concatenate([group[language][key] for language in languages]) for key in group[languages[0]]}
    rows = []
    rates = []
    for scope, vectors in group.items():
        for (key_a, a), (key_b, b) in itertools.combinations(vectors.items(), 2):
            n, pearson = paired(a, b)
            spearman = paired(a, b, rank=True)[1]
            left, right = key_a[1], key_b[1]
            relationship = "empirical"
            known_pairs = ({"source_count", "source_rate"}, {"ud_word_count", "ud_word_rate"},
                           {"content_proportion", "function_proportion"})
            if {left, right} in known_pairs:
                relationship = "algebraic"
            elif left.endswith("_proportion") and right.endswith("_proportion") and key_a[0] == key_b[0] == "pos_features":
                relationship = "shared compositional denominator"
            elif left == right and key_a[0] in REPRESENTATIONS and key_b[0] in REPRESENTATIONS:
                relationship = "same scores aggregated differently"
            rows.append({"language": scope, "left_table": key_a[0], "left_feature": left,
                         "right_table": key_b[0], "right_feature": right, "pairwise_n": n,
                         "pearson": pearson, "spearman": spearman, "relationship": relationship})
        source = vectors["source_features", "source_count"]
        ud = vectors["pos_features", "ud_word_count"]
        n, rho = paired(source, ud)
        rates.append({"language": scope, "pairwise_n": n, "pearson": rho, "spearman": paired(source, ud, rank=True)[1],
                      "source_rows": int(source.sum()), "ud_words": int(ud.sum()),
                      "ud_words_per_source_row": fraction(float(ud.sum()), float(source.sum()))})
    return rows, rates


def missing_patterns(tables: dict, languages: tuple[str, ...]) -> list[dict]:
    """Count availability masks and isolate contextual no-event TRs."""
    out = []
    for table in ("lexical_features", *REPRESENTATIONS):
        names = ("val2_lex", "val2_content") if table == "lexical_features" else tuple(METHODS)
        for scope in (*languages, "ALL"):
            rows = [r for r in tables[table] if scope == "ALL" or scope == r["language"]]
            counts = Counter(("".join("1" if r[f"{m}_mean"] is not None else "0" for m in names),
                              all(r[f"{m}_{'no_eligible_words' if table == 'lexical_features' else 'no_event'}"] for m in names))
                             for r in rows)
            out += [{"language": scope, "table": table, "method_order": "|".join(names),
                     "available_mask": mask, "no_event_for_all": empty, "n_trs": count}
                    for (mask, empty), count in sorted(counts.items())]
    return out


def fold_audit(contributions: list[dict], languages: tuple[str, ...]) -> list[dict]:
    """Summarize cross-block and future-content exposure without publishing item predictions."""
    grouped = defaultdict(list)
    for item in contributions:
        grouped[item["language"], item["representation"], item["assigned_block"]].append(item)
    rows = []
    for language, representation, block in itertools.product(languages, REPRESENTATIONS, range(10)):
        values = grouped[language, representation, block]
        row = {"language": language, "representation": representation, "block": block,
               "block_start_s": BLOCK * block, "block_end_s": BLOCK * (block + 1), "n_contributions": len(values),
               "n_distinct_sentences": len({r["sentence_id"] for r in values}),
               "n_trs_with_contributions": len({r["tr_index"] for r in values})}
        for risk in ("crosses_source_blocks", "source_outside_assigned_block", "source_earlier_block",
                     "source_later_block", "uses_future_sentence_content", "over_30_s"):
            selected = [r for r in values if r[risk]]
            row[risk + "_contributions"] = len(selected)
            row[risk + "_trs"] = len({r["tr_index"] for r in selected})
        rows.append(row)
    return rows


def strategy_audit(tables: dict, languages: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """Compare representations on common TRs and audit predefined long-span exclusion."""
    changes, comparisons = [], []
    for scope in (*languages, "ALL"):
        select = lambda table: [r for r in tables[table] if scope == "ALL" or scope == r["language"]]
        for name in REPRESENTATIONS:
            full = select(name)
            short = select(f"{name}_exclude_over_30_s")
            for method in METHODS:
                column = f"{method}_mean"
                a, b = number_array(full, column), number_array(short, column)
                av, bv = np.isfinite(a), np.isfinite(b)
                joint = av & bv
                changes.append({"language": scope, "representation": name, "method": method,
                                "n_total_trs": len(full), "full_usable_trs": int(av.sum()), "short_usable_trs": int(bv.sum()),
                                "lost_usable_trs": int((av & ~bv).sum()), "gained_usable_trs": int((~av & bv).sum()),
                                "full_valid_mean": mean(a[av]), "short_valid_mean": mean(b[bv]),
                                "full_valid_sd": float(a[av].std()) if av.any() else None,
                                "short_valid_sd": float(b[bv].std()) if bv.any() else None,
                                "paired_n": int(joint.sum()), "paired_mean_abs_change": mean(abs(a[joint] - b[joint])),
                                "contributions_removed": sum(r[f"{method}_event_count"] for r in full) -
                                sum(r[f"{method}_event_count"] for r in short)})
        for one, two in itertools.combinations(REPRESENTATIONS, 2):
            for method in METHODS:
                a = number_array(select(one), f"{method}_mean")
                b = number_array(select(two), f"{method}_mean")
                both = np.isfinite(a) & np.isfinite(b)
                n, r = paired(a, b)
                comparisons.append({"language": scope, "method": method, "left": one, "right": two,
                                    "left_usable_trs": int(np.isfinite(a).sum()), "right_usable_trs": int(np.isfinite(b).sum()),
                                    "paired_n": n, "pearson": r, "spearman": paired(a, b, rank=True)[1],
                                    "mean_abs_difference": mean(abs(a[both] - b[both]))})
    return changes, comparisons
