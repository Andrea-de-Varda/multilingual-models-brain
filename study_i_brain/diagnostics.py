"""Replay outlying shifted controls without changing the primary reproduction."""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from study_i_common.io import digest, write_json
from study_i_common.runs import Run, add_options, upstream

from .design import design
from .engine import cache_key, corr
from .inputs import LANGUAGES, LOCAL, PUBLIC, load
from .reports import TOLERANCE, export
from .solvers import faithful_fit


def audit(public: Path, local: Path, reports: Path, private: Path) -> None:
    """Diagnose shifted per-language outliers using single-target and precision replays."""
    manifest_path = public / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    official = pd.read_csv(public / "original_reproduction_comparison.csv")
    selected = official[(official.language != "ALL") & (official["shift"] > 0) & (official.absolute_difference >= TOLERANCE)]
    alignment_sha = manifest["configurations"][0]["config"]["alignment_sha256"]
    data = load(source_only=alignment_sha is None) if len(selected) else None
    summaries, folds, oof = [], [], []
    for row in selected.itertuples():
        if row.condition != "ACROSS":
            raise ValueError(f"Unexpected WITHIN case for this ACROSS sensitivity audit: {row.language}")
        primary = next(item["config"] for item in manifest["configurations"] if
                       item["config"]["experiment"] == "BRAIN-01A" and item["config"]["condition"] == row.condition
                       and item["config"]["layer"] == row.layer)
        if primary["backend"] != "torch_cuda" or primary["languages"] != list(LANGUAGES) or row.shift not in primary["shifts"]:
            raise ValueError("The numerical audit expects the full CUDA ACROSS comparison")
        path = local / "configurations" / f"BRAIN-01A_ACROSS_L{row.layer}_{cache_key(primary)[:16]}.json"
        branch = path.relative_to(local).as_posix()
        upstream("baseline", LOCAL, branch, str(Path(branch).with_suffix(".sha256")).replace("\\","/"), private=True)
        if path.with_suffix(".sha256").read_text(encoding="ascii").strip() != digest(path):
            raise ValueError("Invalid complete cache for numerical audit")
        prior = json.loads(path.read_text(encoding="utf-8"))
        previous = [r for r in prior["predictions"] if (r["language"], r["shift"]) == (row.language, row.shift)]
        if len(previous) != 260:
            raise ValueError("Invalid cached scope for shifted controls")
        for variant, backend, cast_single in (("cuda_single", "torch_cuda", False),
                                             ("numpy_single_native", "numpy", False),
                                             ("numpy_single_cast_float32", "numpy", True)):
            prediction, targets = [], []
            for fold in range(10):
                prepared = design(data, "ACROSS", row.language, LANGUAGES, int(row.layer), fold, (int(row.shift),), False)
                a, b = prepared.x_train, prepared.x_test
                if cast_single:
                    a, b = a.astype(np.float32), b.astype(np.float32)
                fit = faithful_fit(a, prepared.y_train, b, backend)
                estimate = fit.prediction[:, 0]
                target = (prepared.test_target_raw - fit.means[0]) / fit.scales[0]
                prediction.extend(estimate.tolist())
                targets.extend(target.tolist())
                stored = sorted((r for r in previous if r["outer_fold"] == fold and r["participant_slot"] == 0),
                                key=lambda r: r["tr_index"])
                baseline = np.array([r["predicted_standardized"] for r in stored])
                folds.append({"condition": row.condition, "language": row.language, "layer": row.layer, "shift": row.shift,
                              "variant": variant, "outer_fold": fold, "fit_dtype": fit.provenance["dtype"],
                              "batched_cuda_alpha": stored[0]["selected_alpha"], "diagnostic_alpha": float(fit.alphas[0]),
                              "maximum_prediction_difference": float(abs(estimate - baseline).max())})
                for i, tr in enumerate(prepared.test_trs):
                    for j, participant in enumerate(data.responses[row.language].participant_ids):
                        oof.append({"condition": row.condition, "language": row.language, "layer": row.layer,
                                    "shift": row.shift, "variant": variant, "outer_fold": fold, "tr_index": int(tr),
                                    "participant_id": participant,
                                    "original_observed_response": float(prepared.test_original_raw[i, j]),
                                    "observed_standardized": float(target[i, j]), "predicted_standardized": float(estimate[i]),
                                    "predicted_raw": float(estimate[i] * fit.scales[0] + fit.means[0]),
                                    "selected_alpha": float(fit.alphas[0]), "status": "ok"})
            correlations = [corr(np.asarray(prediction), np.asarray(targets)[:, slot]) for slot in (0, 1)]
            actual = float(np.mean(correlations))
            summaries.append({"condition": row.condition, "language": row.language, "layer": row.layer, "shift": row.shift,
                              "variant": variant, "author_r": row.reference_pearson,
                              "primary_batched_cuda_r": row.reproduced_pearson, "diagnostic_r": actual,
                              "diagnostic_minus_author_r": actual - row.reference_pearson})
    export(reports / "numerical_discrepancy_audit.csv", summaries)
    export(reports / "numerical_discrepancy_folds.csv", folds)
    diagnostic_oof = private / "numerical_diagnostic_oof.csv"
    export(diagnostic_oof, oof)
    write_json(reports/"run_manifest.json", {"cases":len(selected),"baseline_sha256":digest(manifest_path),
                                             "selection":"shifted language scores outside demo tolerance"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    execution = Run(parser.parse_args(), "baseline_diagnostics", "full")
    with execution.execute(), threadpool_limits(limits=3):
        baseline = upstream("baseline", PUBLIC, "run_manifest.json","original_reproduction_comparison.csv")
        cache = upstream("baseline", LOCAL, private=True)
        audit(baseline,cache,execution.reports,execution.private)
