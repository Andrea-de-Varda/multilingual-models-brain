"""Fit complete configurations and preserve TR-level held-out predictions."""

import hashlib
import json
import shutil
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np

from study_i_common.io import digest, write_json

from .design import N_TRS, design
from .inputs import MODEL, Inputs
from .solvers import ALPHAS, faithful_fit, strict_fit


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return a Pearson coefficient for complete nonconstant pairs."""
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    a, b = a - a.mean(), b - b.mean()
    return float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))


def measures(records: list[dict]) -> dict:
    """Score concatenated standardized and inverse-transformed held-out predictions."""
    raw = np.array([r["scoring_target_raw"] for r in records])
    raw_pred = np.array([r["predicted_raw"] for r in records])
    y = np.array([r["observed_standardized"] for r in records])
    pred = np.array([r["predicted_standardized"] for r in records])
    error = raw_pred - raw
    total = np.sum((raw - raw.mean()) ** 2)
    return {"n": len(records), "pearson": corr(pred, y), "pearson_raw": corr(raw_pred, raw),
            "mae_raw": float(np.mean(abs(error))), "rmse_raw": float(np.sqrt(np.mean(error ** 2))),
            "r2_raw": float(1 - np.dot(error, error) / total) if total else None,
            "mean_residual_raw": float(-error.mean())}


def fold_records(inputs: Inputs, experiment: str, condition: str, language: str, languages: tuple[str, ...],
                 layer: int, shifts: tuple[int, ...], fold: int, backend: str) -> tuple[list[dict], list[dict]]:
    """Fit once per design and emit predictions for each model/participant pairing."""
    strict = experiment == "BRAIN-01B"
    if strict and shifts != (0,):
        raise ValueError("The strict baseline has no circular-shift controls")
    frame = design(inputs, condition, language, languages, layer, fold, shifts, strict)
    fit = (strict_fit(frame.x_train, frame.y_train, frame.x_test, frame.groups, backend) if strict else
           faithful_fit(frame.x_train, frame.y_train, frame.x_test, backend))
    ids = inputs.responses[language].participant_ids
    n_missing_train = sum(int(np.isnan(inputs.missing[lang][layer][frame.train_trs]).any(axis=1).sum())
                          for lang in frame.train_languages) * (2 if condition == "ACROSS" else 1)
    test_missing = np.isnan(inputs.missing[language][layer][frame.test_trs]).any(axis=1)
    prediction_rows, fit_rows = [], []
    for j, (shift, column, slot) in enumerate(frame.targets):
        train_participant = ids[1 - slot] if condition == "WITHIN" else None
        scale, center = float(fit.scales[column]), float(fit.means[column])
        predicted = fit.prediction[:, column].astype(float)
        if not np.isfinite(predicted).all():
            raise RuntimeError(f"Nonfinite encoding prediction for {language}/{layer}/{fold}/{shift}")
        observed_standardized = (frame.test_target_raw[:, j] - center) / scale
        raw_pred = predicted * scale + center
        fit_id = f"{experiment}/{condition}/{layer}/{language}/{fold}/{shift}/{train_participant or 'both'}"
        common = {"experiment": experiment, "condition": condition, "embedding_model": MODEL, "layer": layer,
                  "language": language, "outer_fold": fold, "shift": shift, "fit_id": fit_id,
                  "train_participant_id": train_participant, "selected_alpha": float(fit.alphas[column])}
        if condition == "WITHIN" or slot == 0:
            row = common | {"train_languages": list(frame.train_languages), "train_rows": len(frame.x_train),
                            "test_stimulus_rows": len(frame.x_test), "missing_embedding_train_rows": n_missing_train,
                            "missing_embedding_test_rows": int(test_missing.sum()),
                            "target_training_mean": center, "target_training_scale": scale,
                            "preprocessing": fit.provenance}
            if fit.inner_mse is not None:
                row["mean_inner_mse_by_alpha"] = dict(zip(map(str, ALPHAS), fit.inner_mse[:, column].tolist(), strict=True))
            fit_rows.append(row)
        for i, tr in enumerate(frame.test_trs):
            prediction_rows.append(common | {
                "participant_id": ids[slot], "participant_slot": slot, "tr_index": int(tr),
                "scoring_response_tr": int(frame.test_response_trs[i, j]),
                "original_observed_response": float(frame.test_original_raw[i, j]),
                "scoring_target_raw": float(frame.test_target_raw[i, j]),
                "observed_standardized": float(observed_standardized[i]), "predicted_standardized": float(predicted[i]),
                "predicted_raw": float(raw_pred[i]), "residual_raw": float(frame.test_target_raw[i, j] - raw_pred[i]),
                "residual_standardized": float(observed_standardized[i] - predicted[i]),
                "original_embedding_missing": bool(test_missing[i]), "status": "ok",
            })
    return prediction_rows, fit_rows


def validate_predictions(rows: list[dict], languages: tuple[str, ...], shifts: tuple[int, ...],
                         condition: str) -> None:
    """Require every participant/TR once and one ACROSS prediction per stimulus/TR."""
    if len(rows) != len(languages) * len(shifts) * 2 * N_TRS:
        raise ValueError("Unexpected participant/TR row count")
    identities = {(r["language"], r["shift"], r["participant_slot"], r["tr_index"]) for r in rows}
    expected = {(lang, shift, slot, tr) for lang in languages for shift in shifts for slot in (0, 1) for tr in range(N_TRS)}
    if identities != expected:
        raise ValueError("Missing or repeated participant/TR prediction keys")
    for row in rows:
        if row["tr_index"] // 13 != row["outer_fold"]:
            raise ValueError("Prediction fold does not match the held-out TR block")
    if condition == "ACROSS":
        stimulus = {}
        for row in rows:
            key = row["language"], row["shift"], row["tr_index"]
            prediction = row["fit_id"], row["predicted_standardized"], row["predicted_raw"]
            if stimulus.setdefault(key, prediction) != prediction:
                raise ValueError("ACROSS produced more than one prediction per stimulus TR")
    elif any(row["train_participant_id"] == row["participant_id"] for row in rows):
        raise ValueError("WITHIN participant isolation was violated")


def cache_key(config: dict) -> str:
    """Identify a model configuration by complete fitting inputs and implementation."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def configuration(inputs: Inputs, experiment: str, condition: str, languages: tuple[str, ...],
                  layer: int, shifts: tuple[int, ...], backend: str, local: Path, force: bool) -> dict:
    """Resume one condition/layer cache or compute fitted predictions."""
    directory = Path(__file__).parent
    config = {"experiment": experiment, "condition": condition, "languages": list(languages), "layer": layer,
              "backend": backend, "shifts": list(shifts), "alphas": ALPHAS.tolist(),
              "implementation": {p: digest(directory / p) for p in ("inputs.py", "design.py", "solvers.py", "engine.py")},
              "response_sha256": inputs.inventory["response_sha256"],
              "alignment_sha256": inputs.inventory["tr01_source_to_tr_sha256"],
              "participant_ids": {language: list(inputs.responses[language].participant_ids) for language in languages},
              "version": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "himalaya", "torch")},
              "input_language_hashes": {lang: {key: inputs.inventory["languages"][lang][key] for key in
                                              ("embedding_sha256", "source_transcription_sha256", "ordered_transformed_text_sha256")}
                                        for lang in languages}}
    if backend == "torch_cuda":
        import torch

        config["cuda"] = {"runtime": torch.version.cuda, "device": torch.cuda.get_device_name()}
    key = cache_key(config)
    path = local / "configurations" / f"{experiment}_{condition}_L{layer}_{key[:16]}.json"
    if path.exists() and not force:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["config"] != config or not path.with_suffix(".sha256").is_file() or (
                path.with_suffix(".sha256").read_text(encoding="ascii").strip() != digest(path)):
            raise ValueError(f"Invalid reproduction cache {path.name}")
        validate_predictions(result["predictions"], languages, shifts, condition)
        print(f"Cached {experiment} {condition} layer {layer} ({len(shifts)} target conditions)", flush=True)
        return result
    rows, fits = [], []
    started = time.perf_counter()
    try:
        for index, language in enumerate(languages):
            for fold in range(10):
                pred, fit = fold_records(inputs, experiment, condition, language, languages, layer, shifts, fold, backend)
                rows.extend(pred)
                fits.extend(fit)
            if index + 1 in (1, len(languages)) or (index + 1) % 4 == 0:
                print(f"{experiment} {condition} layer {layer}: {index + 1}/{len(languages)} languages "
                      f"({time.perf_counter() - started:.1f} s)", flush=True)
        validate_predictions(rows, languages, shifts, condition)
        result = {"config": config, "predictions": rows, "fits": fits, "elapsed_s": time.perf_counter() - started}
        if path.exists():
            prior = local / "attempts" / f"{path.stem}_{time.time_ns()}.json"
            prior.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, prior)
        write_json(path, result)
        path.with_suffix(".sha256").write_text(digest(path) + "\n", encoding="ascii")
        return result
    except Exception:
        write_json(local / "attempts" / f"{path.stem}_{time.time_ns()}_failed.json", {
            "config": config, "exception": traceback.format_exc(), "finished_prediction_rows": len(rows)})
        raise
