"""Run faithful DistilmBERT reproduction and the distinct strict baseline."""

import argparse
import platform
from pathlib import Path

from threadpoolctl import threadpool_limits

from study_i_common.io import digest, write_json
from study_i_common.configs import FOLDS
from study_i_common.runs import Run, add_options

from . import reports
from .engine import configuration
from .inputs import LANGUAGES, LAYERS, LOCAL, PILOT, PUBLIC, ROOT, load, references
from .solvers import estimator_defaults


def requests_for(stage: str, pilot: bool, condition: str | None,
                 layers: tuple[int, ...] | None, controls: bool) -> list[tuple[str, str, int, tuple[int, ...]]]:
    """Choose predefined configurations in a useful recovery order."""
    jobs = []
    for experiment in ("BRAIN-01A", "BRAIN-01B"):
        if stage != "all" and stage.upper() != experiment[-1] or pilot and experiment == "BRAIN-01B":
            continue
        conditions = ("WITHIN", "ACROSS")
        for name in conditions:
            if condition is not None and name != condition:
                continue
            if pilot:
                choices = (reports.FIXED[name],)
            elif experiment == "BRAIN-01B":
                choices = (4, 6)
            else:
                choices = (6, 4, 0, 1, 2, 3, 5) if name == "WITHIN" else (4, 6, 0, 1, 2, 3, 5)
            if layers is not None:
                choices = tuple(layer for layer in choices if layer in layers)
            shifts = (0, *reports.demo.SHIFTS) if controls and not pilot and experiment == "BRAIN-01A" else (0,)
            jobs.extend((experiment, name, layer, shifts) for layer in choices)
    if not jobs:
        raise ValueError("No compatible predefined experiment was requested")
    return jobs


def report(results: list[dict], inputs, author: list[dict], source_hashes: dict, output: Path, local: Path,
           *, pilot: bool, threads: int) -> None:
    """Publish aggregate tables and keep all target/prediction records local."""
    predictions = [row for result in results for row in result["predictions"]]
    fitted = [row for result in results for row in result["fits"]]
    scores, participant, block = reports.metrics(predictions)
    original = [row for row in scores if row["experiment"] == "BRAIN-01A"]
    strict = [row for row in scores if row["experiment"] == "BRAIN-01B"]
    null_rows, inference = reports.circular(original, author)
    fold_fields = ("experiment", "condition", "layer", "shift", "language", "outer_fold",
                   "train_rows", "test_stimulus_rows", "missing_embedding_train_rows", "missing_embedding_test_rows")
    coverage = dict.fromkeys(tuple(row[field] for field in fold_fields) for row in fitted)
    write_json(output / "input_inventory.json", inputs.inventory | {"author_reference_sha256": source_hashes})
    for name, rows in {
        "reference_metrics": author, "original_reproduction_metrics": original,
        "original_reproduction_comparison": reports.original_comparison(original, author, not pilot),
        "strict_baseline_metrics": strict, "matched_layer_comparison": reports.matched_layers(scores),
        "layer_summary": reports.layer_summaries(scores, author), "fold_assignments": reports.fold_assignments(),
        "alpha_selection_summary": reports.alpha_histogram(fitted), "fmri_reliability": reports.reliability(inputs),
        "circular_shift_summary": null_rows, "circular_shift_significance": inference,
        "fold_coverage": [dict(zip(fold_fields, row, strict=True)) for row in coverage],
    }.items():
        reports.export(output / f"{name}.csv", rows)
    for name, records in (("oof_predictions", predictions), ("participant_metrics", participant),
                          ("block_metrics", block), ("fold_fit_provenance", fitted)):
        reports.export(local / f"{name}.csv", records)
    write_json(output / "circular_shift_procedures.json", reports.circular_procedure())
    write_json(output / "run_manifest.json", {
        "scope": "four-language technical smoke check" if pilot else "all 12 Study I languages",
        "pilot_across_comparable_to_full": False, "python": platform.python_version(), "threads": threads,
        "configurations": [{"config": r["config"], "recorded_fit_time_s": r["elapsed_s"]} for r in results],
        "estimator_defaults": estimator_defaults(),
        "author_inner_cv": {condition: reports.inner_author_order(n) for condition, n in
                            (("WITHIN", 117), ("ACROSS", (3 if pilot else 11) * 2 * 117))},
        "outer_folds": 10, "trs_per_fold": 13, "strict_inner_folds": 5,
        "strict_inner_partition": "five consecutive groups of the nine remaining original blocks, sizes 2,2,2,2,1",
        "strict_alpha_criterion": "unweighted mean validation MSE in each inner training-fitted target scale",
        "strict_tie_break": "smallest alpha for an exact tie",
        "original_mean_tolerance": reports.TOLERANCE, "additional_hemodynamic_shift_tr": 0,
        "oof_participant_rows": len(predictions), "outer_model_fits_including_shifts": len(fitted),
        "raw_fmri_units": "stored aligned network-average response units",
        "author_reference_sha256": source_hashes,
        "upstream_code_sha256": {name: digest(ROOT / name) for name in
                                 ("fit_encoding.py", "get_model_embeddings.py", "demo/demo_utils.py", "demo/run_demo.py")},
        "implementation_sha256": {file.name: digest(file) for file in sorted(Path(__file__).parent.glob("*.py"))},
        "public_csv_sha256": {file.name: digest(file) for file in sorted(output.glob("*.csv"))},
        "local_output_sha256": {file.name: digest(file) for file in sorted(local.glob("*.csv"))},
    })


def main() -> None:
    """Run the pilot, all configurations, or a separately named replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--stage", choices=("all", "a", "b"), default="all")
    parser.add_argument("--condition", choices=("WITHIN", "ACROSS"))
    parser.add_argument("--layers", nargs="+", type=int, choices=LAYERS)
    parser.add_argument("--backend", choices=("auto", "numpy", "torch", "torch_cuda"), default="auto")
    parser.add_argument("--strict-backend", choices=("numpy", "torch", "torch_cuda"), default="numpy")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-controls", action="store_true")
    parser.add_argument("--force", action="store_true")
    add_options(parser)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    import torch

    torch.set_num_threads(args.threads)
    if (args.backend == "torch_cuda" or args.strict_backend == "torch_cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    jobs = requests_for(args.stage, args.pilot, args.condition, tuple(args.layers) if args.layers else None, not args.no_controls)
    languages = PILOT if args.pilot else LANGUAGES
    import pandas as pd

    pd.testing.assert_frame_equal(pd.read_csv(FOLDS), pd.DataFrame(reports.fold_assignments()), check_dtype=False)
    execution = Run(args, "baseline", "pilot" if args.pilot else "full", output=args.output)
    with execution.execute():
        data = load(source_only="temporal" not in execution.inputs and not args.historical)
        author, hashes = references()
        results = []
        with threadpool_limits(limits=args.threads):
            for experiment, condition, layer, shifts in jobs:
                backend = args.strict_backend if experiment == "BRAIN-01B" else args.backend
                if backend == "auto":
                    backend = "torch_cuda" if condition == "ACROSS" and torch.cuda.is_available() else "numpy"
                results.append(configuration(data, experiment, condition, languages, layer, shifts, backend,
                                             execution.private, args.force))
        report(results, data, author, hashes, execution.reports, execution.private,
               pilot=args.pilot, threads=args.threads)
    print(f"Wrote {len(results)} fitted configurations to {execution.reports}", flush=True)


if __name__ == "__main__":
    main()
