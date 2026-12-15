"""Reproduce the VAL-7 benchmark and exploratory Study I transfer."""

import argparse
import json
import math
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from study_i_common.io import digest, export, write_json
from study_i_common.configs import BENCHMARK_SHA, POSITIVITY
from study_i_common.runs import Run, add_options

from . import embeddings, inputs, regression, split, transfer

DEVELOPMENT_MAE_ATOL = 5e-7


def verify_selection(observed: dict, frozen: dict, *, historical: bool) -> dict:
    """Require the reviewed settings and record development MAEs separately."""
    metric = "mean_validation_mae"

    def settings(payload: dict) -> dict:
        return payload | {"selected": [
            {key: value for key, value in row.items() if key != metric}
            for row in payload["selected"]
        ]}

    if settings(observed) != settings(frozen):
        raise ValueError("Development selection or scientific settings differ from the reviewed VAL-7 configuration")
    metrics = {}
    for current, reference in zip(observed["selected"], frozen["selected"], strict=True):
        method = current["method"]
        measured, archived = current[metric], reference[metric]
        if not (math.isfinite(measured) and math.isfinite(archived)):
            raise ValueError(f"{method}: development MAE must be finite")
        difference = measured - archived
        if historical and abs(difference) > DEVELOPMENT_MAE_ATOL:
            raise ValueError(f"{method}: historical development MAE differs by {difference:+.3g} "
                             f"(absolute tolerance {DEVELOPMENT_MAE_ATOL:g})")
        metrics[method] = {"measured": measured, "archived": archived, "difference": difference}
    return {"historical_absolute_tolerance": DEVELOPMENT_MAE_ATOL if historical else None,
            "mean_validation_mae": metrics}


def verify_encoder(provenance: dict, checkpoint: embeddings.Checkpoint) -> None:
    """Require the pinned model, revision and weight bytes used for selection."""
    if (provenance["model"], provenance["revision"], provenance["artifact_sha256"]["model.safetensors"]) != (
            checkpoint.model, checkpoint.revision, checkpoint.weight_sha256):
        raise ValueError(f"VAL-7 encoder identity differs from the frozen checkpoint: {checkpoint.model}")


def freeze_selection(path: Path, payload: dict) -> str:
    """Persist selection before test prediction and reject changed selections on replay."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"Existing frozen selection differs. Use a separate --output for a replay: {path}")
    else:
        write_json(path, payload)
    return digest(path)


def template_review(texts: list[str], output: Path, local: Path) -> None:
    """Record the 20 closest pairs and band counts using the frozen text-only measure."""
    normalized = [split.normalize(text) for text in texts]
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                              use_idf=False, binary=True).fit_transform(normalized)
    cos = (vectors @ vectors.T).tocoo()
    scored = sorted(((float(score), int(i), int(j)) for i, j, score in zip(cos.row, cos.col, cos.data)
                     if i < j and score >= .5), key=lambda row: (-row[0], row[1:]))
    rows = [{"left_id": i, "right_id": j, "similarity": score} for score, i, j in scored[:20]]
    export(output / "closest_templates.csv", rows)
    export(local / "closest_template_texts.csv", [row | {"left_text": texts[row["left_id"]],
                                                        "right_text": texts[row["right_id"]]} for row in rows])
    write_json(output / "similarity_audit.json",
               {"maximum_similarity": scored[0][0] if scored else None,
                "pair_counts_at_or_above": {str(limit): sum(score >= limit for score, _, _ in scored)
                                            for limit in (.5, .6, .7, split.THRESHOLD)}})


def run(args: argparse.Namespace, output: Path, local: Path) -> None:
    """Run a split check or the complete preregistered probe and transfer evaluation."""
    rows = inputs.benchmark_rows()
    benchmark_sha = BENCHMARK_SHA
    text = [r["text"] for r in rows]
    frozen = split.freeze(POSITIVITY, text, benchmark_sha, allow_creation=False)
    template_review(text, output, local)
    print("Validated frozen benchmark and split.", flush=True)
    if args.split_only:
        return
    _, contextual_manifest = inputs.verified_benchmark()
    sentences, challenges, proxy, joined = inputs.contextual(rows, contextual_manifest)
    texts = text + [sentence.text for sentence in sentences] + [row["text"] for row in challenges]
    reps = {}
    for method, checkpoint in embeddings.MODELS.items():
        reps[method] = embeddings.extract(texts, checkpoint, local, models_dir=inputs.LOCAL/"models", device=args.device,
                                          batch=args.batch, offline=args.offline, force=args.force)
        verify_encoder(reps[method].provenance, checkpoint)
        print(f"{method} pooled encoder statuses {dict(Counter(reps[method].status))}", flush=True)
    n = len(rows)
    features = {"VAL-7A": np.zeros((n, 1)), "VAL-7B": np.array(text), "VAL-7C": proxy[:, None]}
    features |= {method: rep.vectors[:n].astype(np.float64) for method, rep in reps.items()}
    shared = regression.availability(features)
    is_dev = np.array([r["partition"] == "development" for r in frozen])
    development = is_dev & shared
    folds = np.array([row["fold"] for row in frozen if row["partition"] == "development"])[shared[is_dev]]
    y = np.array([r["human_positivity"] for r in rows])
    choices, cv, cv_folds = regression.select({m: x[development] for m, x in features.items()}, y[development], folds)
    selection = {
        "version": 1, "primary": "VAL-7D", "benchmark_sha256": benchmark_sha,
        "split_sha256": digest(POSITIVITY / "benchmark_split.csv"),
        "development_evaluable": int(development.sum()), "development_total": int(is_dev.sum()),
        "criterion": "unweighted mean of five clipped validation MAEs; ties favor lower layer, then lower alpha",
        "selected": choices, "alpha_grid": regression.ALPHAS, "layers": embeddings.LAYERS,
        "prediction_bounds": [1, 7],
    }
    # Normalize tuples to match the JSON representation of the scientific settings.
    selection = json.loads(json.dumps(selection))
    selection_file = POSITIVITY / "selected_configurations.json"
    development_verification = verify_selection(
        selection, json.loads(selection_file.read_text(encoding="utf-8")), historical=args.historical,
    )
    frozen_sha = digest(selection_file)
    print(f"Development configurations frozen ({frozen_sha[:12]}). Evaluating held-out partition.", flush=True)
    export(output / "cv_results.csv", cv)
    export(output / "cv_fold_results.csv", cv_folds)
    layer_results = {}
    for record in cv:
        if record["layer"] is not None and record["scale"] == "clipped":
            key = record["method"], record["layer"]
            if key not in layer_results or record["mean_validation_mae"] < layer_results[key]["mean_validation_mae"]:
                layer_results[key] = record
    export(output / "layer_results.csv", [record | {"selected_layer": any(
        chosen["method"] == record["method"] and chosen["layer"] == record["layer"] for chosen in choices)}
        for record in layer_results.values()])

    configurations = {choice["method"]: choice for choice in choices}
    fit, test_raw = {}, {}
    test = ~is_dev
    for method, choice in configurations.items():
        x = regression.feature(features, method, choice["layer"])
        fit[method] = regression.estimator(method, choice["alpha"]).fit(x[development], y[development])
        eligible = np.ones(n, dtype=bool) if method == "VAL-7B" else np.isfinite(x).all(axis=1)
        test_raw[method] = np.full(test.sum(), np.nan)
        test_raw[method][eligible[test]] = fit[method].predict(x[test & eligible])
    local.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": fit, "configuration_sha256": frozen_sha}, local / "fitted_regressors.joblib", compress=3)
    scores, paired, test_shared = regression.held_out(y[test], test_raw,
                                                    np.array([r["group_id"] for r in frozen])[test])
    export(output / "held_out_metrics.csv", scores)
    export(output / "paired_mae.csv", paired)
    heldout_y = y[test][test_shared]
    heldout_proxy = proxy[test][test_shared]
    group = np.array([r["group_id"] for r in frozen])[test][test_shared]
    draws = regression.group_draws(group)
    references = []
    for label, rank in (("pearson", False), ("spearman", True)):
        boot = [regression.correlation(heldout_y[i], heldout_proxy[i], rank=rank) for i in draws]
        lo, hi = regression.interval(boot)
        references.append({"feature": "VAL-4 original signed proxy", "n": len(heldout_y), "correlation": label,
                           "estimate": regression.correlation(heldout_y, heldout_proxy, rank=rank),
                           "ci_low": lo, "ci_high": hi, "bootstrap_draws": len(draws)})
    export(output / "uncalibrated_cardiff.csv", references)
    export(output / "benchmark_distributions.csv", [
        {"partition": label, "n": len(values)} | regression.distribution(values) for label, values in
        (("all", y), ("development", y[is_dev]), ("test", y[test]), ("test_common", heldout_y))
    ])
    benchmark_test = [dict(rows[i], group_id=frozen[i]["group_id"], common_evaluable=bool(test_shared[j]),
                           method=method, original_cardiff_proxy=proxy[i] if np.isfinite(proxy[i]) else None) |
                      transfer.prediction_fields(values[j]) for method, values in test_raw.items()
                      for j, i in enumerate(np.flatnonzero(test))]
    for item in benchmark_test:
        if item["prediction"] is not None:
            item["signed_error"] = item["prediction"] - item["human_positivity"]
    export(local / "benchmark_test_predictions.csv", benchmark_test)
    primary = [r for r in benchmark_test if r["method"] == "VAL-7D" and r["common_evaluable"]]
    rng = np.random.default_rng(split.SEED)
    error_review = [dict(primary[i], sample="seeded_random")
                    for i in rng.choice(len(primary), min(10, len(primary)), replace=False)]
    error_review += [dict(row, sample="largest") for row in
                     sorted(primary, key=lambda row: -abs(row["signed_error"]))[:10]]
    export(local / "benchmark_error_review.csv", error_review)

    outputs = transfer.run(sentences, challenges, joined, n, reps, fit, configurations, inputs.CARDIFF_REVISION)
    for name, records in outputs.items():
        directory = output if name in ("transfer_summary", "cross_method_agreement") else local
        export(directory / f"{name}.csv", records)
    sections = {"benchmark": (0, n), "study_i": (n, n + len(sentences)), "challenge": (n + len(sentences), len(texts))}
    token_rows = []
    for method, rep in reps.items():
        for section, (start, end) in sections.items():
            token_rows.extend({"method": method, "section": section, "positional_id": i - start,
                               "status": rep.status[i], "input_tokens": rep.input_tokens[i],
                               "content_tokens": rep.content_tokens[i]} for i in range(start, end))
    export(local / "embedding_token_diagnostics.csv", token_rows)
    write_json(output / "run_manifest.json", {
        "benchmark_sha256": benchmark_sha, "benchmark_count": n, "selection_sha256": frozen_sha,
        "development_selection_verification": development_verification,
        "split_sha256": selection["split_sha256"], "contextual_manifest_sha256": digest(inputs.context_manifest_path()),
        "contextual_local_sha256": joined["detail_sha256"], "inventory": joined["audit"],
        "reconstructed_sentences_sha256": embeddings.json_hash(
            [[s.language, s.sentence_id, s.text, s.char_start, s.char_end, s.start, s.end, s.source_row_ids] for s in sentences]),
        "cardiff": contextual_manifest["models"]["cardiff"],
        "cardiff_intercept": float(fit["VAL-7C"].intercept_), "cardiff_slope": float(fit["VAL-7C"].coef_[0]),
        "models": {method: rep.provenance for method, rep in reps.items()},
        "embedding_status": {method: {name: dict(Counter(rep.status[a:b])) for name, (a, b) in sections.items()}
                             for method, rep in reps.items()},
        "runtime": {"python": platform.python_version()} | {name: version(name) for name in
                    ("numpy", "scipy", "scikit-learn", "torch", "transformers", "huggingface_hub", "tokenizers",
                     "sentencepiece", "safetensors", "joblib")},
        "implementation_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "output_sha256": {p.name: digest(p) for p in sorted(output.glob("*.csv"))},
        "test_total": int(test.sum()), "test_common": int(test_shared.sum()), "seed": split.SEED,
        "bootstrap_draws": regression.DRAWS, "offline": args.offline,
        "transfer_validation": "pending independent native human positivity ratings",
    })
    print(f"Completed VAL-7. Common held-out items {test_shared.sum()}/{test.sum()}.", flush=True)


def main() -> None:
    """Expose the pipeline as a module with local CPU defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute pooled encoder outputs.")
    parser.add_argument("--split-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Alias for selecting a run directory.")
    add_options(parser)
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1:
        parser.error("--batch and --threads must be positive")
    from threadpoolctl import threadpool_limits

    if not args.split_only:
        import torch

        torch.set_num_threads(args.threads)
    execution = Run(args, "positivity", "split" if args.split_only else "full", output=args.output)
    with execution.execute(), threadpool_limits(limits=args.threads):
        run(args, execution.reports, execution.private)


if __name__ == "__main__":
    main()
