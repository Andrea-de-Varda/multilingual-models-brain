"""Aggregate predictions, author comparisons, null controls and response diagnostics."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import check_cv

from demo import demo_utils as demo
from study_i_common.io import write_csv

from .design import BLOCKS, inner_splits, outer_split, response_indices
from .engine import corr, measures
from .inputs import LANGUAGES, LAYERS, Inputs

TOLERANCE = .005
FIXED = {"WITHIN": 6, "ACROSS": 4}


def export(path: Path, rows: list[dict]) -> None:
    """Write all fields, preserving nulls and structured metadata."""
    columns = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    write_csv(path, [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple, dict)) else value
                      for key, value in row.items()} for row in rows], columns)


def mean(values: list[float | None]) -> float | None:
    """Average finite summaries and retain undefined metrics."""
    valid = [item for item in values if item is not None and np.isfinite(item)]
    return float(np.mean(valid)) if valid else None


def compare_tolerance(reproduced: float, reference: float) -> dict:
    """Use the upstream demo's strict absolute-error tolerance."""
    delta = reproduced - reference
    return {"signed_difference": delta, "absolute_difference": abs(delta),
            "within_tolerance": abs(delta) < TOLERANCE}


def metrics(predictions: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Build per-stimulus language means, participant results and secondary block metrics."""
    keys = ("experiment", "condition", "layer", "shift", "language")
    group = defaultdict(list)
    for row in predictions:
        group[tuple(row[k] for k in keys)].append(row)
    languages, participants, blocks = [], [], []
    for key, rows in group.items():
        scope = dict(zip(keys, key, strict=True))
        order = (1, 0) if scope["condition"] == "WITHIN" else (0, 1)
        values = []
        for direction, slot in enumerate(order, 1):
            heldout = sorted((r for r in rows if r["participant_slot"] == slot), key=lambda r: r["tr_index"])
            measure = measures(heldout)
            identity = scope | {"participant_slot": slot, "participant_id": heldout[0]["participant_id"],
                                "train_participant_id": heldout[0]["train_participant_id"], "direction_order": direction}
            values.append(measure)
            participants.append(identity | measure)
            for fold in range(10):
                subset = [r for r in heldout if r["outer_fold"] == fold]
                blocks.append(identity | {"outer_fold": fold, "fit_id": subset[0]["fit_id"],
                                          "selected_alpha": subset[0]["selected_alpha"]} | measures(subset))
        summary = {k: mean([item[k] for item in values]) for k in values[0] if k != "n"}
        languages.append(scope | summary | {"n_trs_per_participant": 130, "participant_evaluations": 2,
                                           "unique_model_predictions": 260 if scope["condition"] == "WITHIN" else 130,
                                           "direction_1": values[0]["pearson"], "direction_2": values[1]["pearson"]})
    return languages, participants, blocks


def layer_summaries(rows: list[dict], references: list[dict]) -> list[dict]:
    """Average language-level correlations without reweighting by stimulus count."""
    keyed = defaultdict(list)
    for row in rows + [r | {"experiment": "AUTHOR_REFERENCE"} for r in references]:
        keyed[row["experiment"], row["condition"], row["layer"], row["shift"]].append(row)
    output = []
    for (experiment, condition, layer, shift), values in keyed.items():
        pearson = [r["pearson"] for r in values]
        output.append({"experiment": experiment, "condition": condition, "layer": layer, "shift": shift,
                       "languages": len(values), "pearson": mean(pearson), "language_sd": float(np.std(pearson)),
                       "pearson_raw": mean([r.get("pearson_raw") for r in values]),
                       "mae_raw": mean([r.get("mae_raw") for r in values]), "rmse_raw": mean([r.get("rmse_raw") for r in values]),
                       "r2_raw": mean([r.get("r2_raw") for r in values])})
    return output


def original_comparison(rows: list[dict], references: list[dict], full: bool) -> list[dict]:
    """Compare actual fits with the paired author artifact, except reduced ACROSS."""
    prior = {(r["condition"], r["layer"], r["shift"], r["language"]): r for r in references}
    out = []
    by_config = defaultdict(list)
    for row in rows:
        key = row["condition"], row["layer"], row["shift"], row["language"]
        if not full and row["condition"] == "ACROSS":
            continue
        ref = prior[key]
        details = {"language": row["language"], "condition": row["condition"], "layer": row["layer"],
                   "shift": row["shift"], "reference_pearson": ref["pearson"], "reproduced_pearson": row["pearson"],
                   "ref_direction_1": ref["direction_1"], "ref_direction_2": ref["direction_2"],
                   "repro_direction_1": row["direction_1"], "repro_direction_2": row["direction_2"]}
        for slot in (1, 2):
            value = ref[f"direction_{slot}"]
            details[f"direction_{slot}_difference"] = row[f"direction_{slot}"] - value if value is not None else None
        out.append(details | compare_tolerance(row["pearson"], ref["pearson"]))
        by_config[key[:3]].append((row["pearson"], ref["pearson"]))
    for (condition, layer, shift), pairs in by_config.items():
        a, b = map(mean, zip(*pairs, strict=True))
        out.append({"language": "ALL" if full else "PILOT", "condition": condition, "layer": layer,
                    "shift": shift, "reference_pearson": b, "reproduced_pearson": a,
                    "languages": len(pairs)} | compare_tolerance(a, b))
    return out


def matched_layers(rows: list[dict]) -> list[dict]:
    """Compare strict and faithful estimates only at the two predefined layers."""
    out = []
    index = {(r["experiment"], r["condition"], r["layer"], r["language"]): r for r in rows if r["shift"] == 0}
    measures_keys = ("pearson", "pearson_raw", "mae_raw", "rmse_raw", "r2_raw")
    for condition in FIXED:
        for layer in (4, 6):
            group = []
            for lang in LANGUAGES:
                one = index.get(("BRAIN-01A", condition, layer, lang))
                two = index.get(("BRAIN-01B", condition, layer, lang))
                if one is None or two is None:
                    continue
                row = {"condition": condition, "layer": layer, "language": lang}
                for key in measures_keys:
                    row |= {f"faithful_{key}": one[key], f"strict_{key}": two[key],
                            f"strict_minus_faithful_{key}": (
                                two[key] - one[key] if one[key] is not None and two[key] is not None else None)}
                group.append(row)
            out.extend(group)
            if group:
                data_cols = list(group[0])[3:]
                out.append({"condition": condition, "layer": layer, "language": "ALL", "languages": len(group)}
                           | {key: mean([r[key] for r in group]) for key in data_cols})
    return out


def circular(rows: list[dict], references: list[dict]) -> tuple[list[dict], list[dict]]:
    """Recreate fixed-layer and observed-best versus null-best Fisher/Stouffer summaries."""
    details, combined = [], []
    sets = {"AUTHOR_REFERENCE": references, "BRAIN-01A": rows}
    for source, records in sets.items():
        for condition, fixed in FIXED.items():
            groups = defaultdict(dict)
            for r in records:
                if r["condition"] == condition:
                    groups[r["shift"], r["layer"]][r["language"]] = r["pearson"]
            complete = {key: values for key, values in groups.items() if set(values) == set(LANGUAGES)}
            for (shift, layer), values in sorted(complete.items()):
                real = complete.get((0, layer))
                if shift:
                    details.append({"source": source, "condition": condition, "layer": layer, "shift": shift,
                                    "mean_shifted_r": mean(list(values.values())),
                                    "mean_unshifted_r": mean(list(real.values())) if real else None})
            all_layers = all((shift, layer) in complete for shift in (0, *demo.SHIFTS) for layer in LAYERS)
            for comparison in ("fixed_layer", "best_real_vs_best_each_null"):
                best = comparison == "best_real_vs_best_each_null"
                if (best and not all_layers) or (not best and any((shift, fixed) not in complete for shift in (0, *demo.SHIFTS))):
                    combined.append({"source": source, "condition": condition, "comparison": comparison,
                                     "status": "incomplete_layer_grid"})
                    continue
                layers = {shift: (max(LAYERS, key=lambda layer: mean(list(complete[shift, layer].values())))
                                  if best else fixed) for shift in (0, *demo.SHIFTS)}
                real = np.array([complete[0, layers[0]][lang] for lang in LANGUAGES])
                null_means, zs = [], []
                for shift in demo.SHIFTS:
                    null = np.array([complete[shift, layers[shift]][lang] for lang in LANGUAGES])
                    z = float(demo.stouffer(demo.r_to_z(real, null))[0])
                    zs.append(z)
                    null_means.append(float(null.mean()))
                z, p = demo.stouffer(zs)
                combined.append({"source": source, "condition": condition, "comparison": comparison, "status": "complete",
                                 "real_layer": layers[0], "real_mean_r": float(real.mean()),
                                 "mean_null_r": mean(null_means), "stouffer_z": float(z), "two_sided_p": float(p)}
                                | {f"null_layer_shift_{shift}": layers[shift] for shift in demo.SHIFTS}
                                | {f"language_stouffer_z_shift_{shift}": value for shift, value in zip(demo.SHIFTS, zs, strict=True)})
    return details, combined


def reliability(inputs: Inputs) -> list[dict]:
    """Summarize within-language participant similarity, scale and lag-one dependence."""
    rows = []
    for language, info in inputs.responses.items():
        first, second = info.values
        row = {"language": language, "participant_pearson": corr(first, second),
               "mean_p2_minus_p1": float(second.mean() - first.mean()),
               "sd_ratio_p2_over_p1": float(second.std() / first.std())}
        for slot, y in enumerate(info.values, 1):
            quantiles = np.quantile(y, (0, .25, .5, .75, 1))
            summary = {"participant_id": info.participant_ids[slot - 1], "finite_trs": len(y),
                       "mean": float(y.mean()), "sd": float(y.std()), "lag1": corr(y[:-1], y[1:]),
                       "near_constant": bool(np.ptp(y) <= 1e-8 * max(1, np.max(abs(y)))),
                       "dominant_value_fraction": int(np.unique(y, return_counts=True)[1].max()) / len(y)}
            summary.update(dict(zip(("min", "p25", "median", "p75", "max"), map(float, quantiles), strict=True)))
            row.update({f"p{slot}_{field}": value for field, value in summary.items()})
        rows.append(row)
    return rows


def fold_assignments() -> list[dict]:
    """Persist common outer/strict-inner assignments indexed by original TR."""
    rows = []
    for fold in range(10):
        train, test = outer_split(fold)
        for positions, partition in ((train, "train"), (test, "test")):
            rows.extend({"stage": "outer", "outer_fold": fold, "inner_fold": None, "partition": partition,
                         "tr_index": int(i), "original_block": int(BLOCKS[i])} for i in positions)
        for inner, (fit, valid) in enumerate(inner_splits(BLOCKS[train])):
            for indices, partition in ((fit, "train"), (valid, "validation")):
                rows.extend({"stage": "strict_inner", "outer_fold": fold, "inner_fold": inner,
                             "partition": partition, "tr_index": int(i), "original_block": int(BLOCKS[i])}
                            for i in train[indices])
    return rows


def alpha_histogram(fits: list[dict]) -> list[dict]:
    """Count fits per alpha without duplicating ACROSS evaluation participants."""
    counts = Counter((r["experiment"], r["condition"], r["layer"], r["shift"],
                      f"{r['selected_alpha']:.5g}") for r in fits)
    return [{"experiment": experiment, "condition": condition, "layer": layer, "shift": shift,
             "alpha": float(alpha), "fit_count": tally}
            for (experiment, condition, layer, shift, alpha), tally in sorted(counts.items())]


def circular_procedure() -> dict:
    """Describe the observed difference between the demo and author's full null."""
    train, test = outer_split(0)
    return {"within": "Roll complete 130-TR responses before outer partitioning in author and demo.",
            "across_author": "Slice each participant's train and test vectors, then roll each vector separately.",
            "across_demo": "Roll complete 130-TR responses before partitioning.",
            "reproduced_across": "author",
            "author_across_test_unchanged": all(np.array_equal(response_indices(test, s, True), test) for s in demo.SHIFTS),
            "example_outer0_shift26": {
                "stimulus_test_tr": test.tolist(), "author_test_response_tr": response_indices(test, 26, True).tolist(),
                "demo_test_response_tr": response_indices(test, 26, False).tolist(),
                "author_first_five_train_response_tr": response_indices(train, 26, True)[:5].tolist(),
                "demo_first_five_train_response_tr": response_indices(train, 26, False)[:5].tolist()},
            "inference_limit": "Original Fisher/Stouffer procedure reproduced descriptively. Four shifts cannot resolve a fine empirical permutation p-value."}


def inner_author_order(n_rows: int) -> dict:
    """Expose the actual installed estimator's sequential five-fold sample partition."""
    folds = []
    for fold, (train, test) in enumerate(check_cv(5, np.zeros(n_rows)).split(np.zeros(n_rows))):
        folds.append({"inner_fold": fold, "validation_row_start": int(test[0]), "validation_row_stop_exclusive": int(test[-1] + 1),
                      "validation_rows": len(test), "training_rows": len(train)})
    return {"n_rows": n_rows, "folds": folds}
