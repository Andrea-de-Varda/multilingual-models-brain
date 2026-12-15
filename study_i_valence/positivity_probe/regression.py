"""Development-only model selection and paired held-out uncertainty."""

from itertools import product
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline

from .embeddings import LAYERS
from .split import SEED

ALPHAS = (0.001, 0.01, 0.1, 1, 10, 100, 1000)
DRAWS = 2000
METHODS = ("VAL-7A", "VAL-7B", "VAL-7C", "VAL-7D", "VAL-7E")
METRICS = ("mae", "rmse", "pearson", "spearman", "r2", "mean_signed_error")
SCORES = METRICS + ("prediction_mean", "prediction_sd", "prediction_variance", "prediction_min",
                    "prediction_q25", "prediction_median", "prediction_q75", "prediction_max")


def clip(raw: NDArray) -> NDArray:
    """Apply the frozen positivity scale."""
    return np.clip(raw, 1, 7)


def correlation(left: NDArray, right: NDArray, *, rank: bool = False) -> float | None:
    """Suppress undefined correlations for small or constant arrays."""
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    if rank:
        left, right = rankdata(left), rankdata(right)
    left, right = left - left.mean(), right - right.mean()
    return float((left @ right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def distribution(values: NDArray) -> dict:
    """Summarize the empirical prediction distribution with population variance."""
    if not len(values):
        return dict.fromkeys(SCORES[len(METRICS):])
    q = np.quantile(values, [0, .25, .5, .75, 1])
    return dict(zip(SCORES[len(METRICS):], (float(values.mean()), float(values.std()), float(values.var()),
                                           *map(float, q)), strict=True))


def metrics(y: NDArray, pred: NDArray, *, constant_method: bool = False,
            summarize: bool = True) -> dict:
    """Score paired finite observations and optionally retain descriptive quantiles."""
    error = pred - y
    squared = error @ error
    variance = ((y - y.mean()) ** 2).sum()
    result = {
        "n": len(y), "mae": float(abs(error).mean()), "rmse": float(np.sqrt(squared / len(y))),
        "pearson": None if constant_method else correlation(y, pred),
        "spearman": None if constant_method else correlation(y, pred, rank=True),
        "r2": float(1 - squared / variance) if variance else None,
        "mean_signed_error": float(error.mean()),
    }
    return result | distribution(pred) if summarize else result


def estimator(method: str, alpha: float | None = None) -> Any:
    """Define all estimators before seeing the held-out results."""
    if method == "VAL-7A":
        return DummyRegressor(strategy="mean")
    if method == "VAL-7B":
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words=None,
                                             token_pattern=r"(?u)\b\w+\b"),
                             Ridge(alpha=alpha, solver="lsqr", tol=1e-8))
    if method == "VAL-7C":
        return LinearRegression(fit_intercept=True)
    if method in ("VAL-7D", "VAL-7E"):
        return Ridge(alpha=alpha, solver="cholesky")
    raise ValueError(f"Unknown method {method}")


def feature(features: dict[str, NDArray], method: str, layer: int | None) -> NDArray:
    """Use only the requested frozen transformer state for embedding probes."""
    matrix = features[method]
    return matrix if layer is None else matrix[:, LAYERS.index(layer), :]


def availability(features: dict[str, NDArray]) -> NDArray:
    """Use a common evaluable denominator across every method and candidate layer."""
    eligible = np.ones(len(features["VAL-7A"]), dtype=bool)
    for method in ("VAL-7C", "VAL-7D", "VAL-7E"):
        matrix = features[method]
        eligible &= np.isfinite(matrix).all(axis=tuple(range(1, matrix.ndim)))
    return eligible


def select(features: dict[str, NDArray], y: NDArray, folds: NDArray) -> tuple[list[dict], list[dict], list[dict]]:
    """Fit every candidate on development folds only. Return frozen choices and CV tables."""
    if (len(y) != len(folds) or set(folds) != set(range(5)) or not np.isfinite(y).all()):
        raise ValueError("Selection requires five finite development folds")
    fold_table, summary, choices = [], [], []
    for method in METHODS:
        layers = LAYERS if method in ("VAL-7D", "VAL-7E") else (None,)
        alphas = ALPHAS if method in ("VAL-7B", "VAL-7D", "VAL-7E") else (None,)
        candidates = []
        for layer, alpha in product(layers, alphas):
            x = feature(features, method, layer)
            settings = {"method": method, "layer": layer, "alpha": alpha}
            oof = np.empty(len(y))
            fold_scores = []
            for fold in range(5):
                train, validation = folds != fold, folds == fold
                model = estimator(method, alpha).fit(x[train], y[train])
                raw = model.predict(x[validation])
                oof[validation] = raw
                for scale, predicted in (("clipped", clip(raw)), ("raw", raw)):
                    score = metrics(y[validation], predicted, constant_method=method == "VAL-7A")
                    fold_table.append(settings | {"fold": fold, "fit_n": int(train.sum()), "scale": scale,
                                                  "clipped_fraction": float(np.mean(raw != clip(raw)))} | score)
                    if scale == "clipped":
                        fold_scores.append(score["mae"])
            mean_mae = float(np.mean(fold_scores))
            candidates.append(settings | {"mean_validation_mae": mean_mae})
            for scale, predicted in (("clipped", clip(oof)), ("raw", oof)):
                summary.append(settings | {"scale": scale, "mean_validation_mae": mean_mae,
                                           "fold_mae_sd": float(np.std(fold_scores)),
                                           "clipped_fraction": float(np.mean(oof != clip(oof)))} |
                               metrics(y, predicted, constant_method=method == "VAL-7A"))
        # Iteration is in ascending layer, then ascending alpha order.
        choices.append(min(candidates, key=lambda row: row["mean_validation_mae"]))
    return choices, summary, fold_table


def group_draws(groups: NDArray, draws: int = DRAWS, seed: int = SEED) -> list[NDArray]:
    """Resample groups and include every member whenever its group is sampled."""
    unique = np.unique(groups)
    batches = [np.flatnonzero(groups == group) for group in unique]
    samples = np.random.default_rng(seed).integers(len(unique), size=(draws, len(unique)))
    return [np.concatenate([batches[i] for i in sample]) for sample in samples]


def interval(values: list[float | None]) -> tuple[float | None, float | None]:
    """Compute a percentile interval from draws where the statistic is defined."""
    finite = [value for value in values if value is not None and np.isfinite(value)]
    return tuple(map(float, np.quantile(finite, (.025, .975)))) if finite else (None, None)


def held_out(y: NDArray, raw: dict[str, NDArray], groups: NDArray) -> tuple[list[dict], list[dict], NDArray]:
    """Evaluate every method and both scales on the same held-out items and draws."""
    shared = np.isfinite(y) & np.logical_and.reduce([np.isfinite(raw[m]) for m in METHODS])
    if not shared.any():
        raise ValueError("No common held-out evaluation items")
    y = y[shared]
    groups = groups[shared]
    draws = group_draws(groups)
    clipped = {method: clip(value[shared]) for method, value in raw.items()}
    summary, differences = [], []
    for method in METHODS:
        values = raw[method][shared]
        is_constant = method == "VAL-7A"
        for scale, pred in (("clipped", clipped[method]), ("raw", values)):
            stats = metrics(y, pred, constant_method=is_constant)
            bootstrap = [metrics(y[i], pred[i], constant_method=is_constant, summarize=False) for i in draws]
            row = {"method": method, "scale": scale, "test_groups": len(set(groups)),
                   "bootstrap_draws": len(draws), "clipped_fraction": float(np.mean(values != clipped[method]))}
            for name in METRICS:
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = interval([sample[name] for sample in bootstrap])
            summary.append(row | stats)
    primary = abs(clipped["VAL-7D"] - y)
    for method in ("VAL-7A", "VAL-7B", "VAL-7C", "VAL-7E"):
        deltas = primary - abs(clipped[method] - y)
        low, high = interval([float(deltas[i].mean()) for i in draws])
        differences.append({"primary": "VAL-7D", "comparison": method, "n": len(y),
                            "test_groups": len(set(groups)), "bootstrap_draws": len(draws),
                            "mae_difference": float(deltas.mean()), "ci_low": low, "ci_high": high})
    return summary, differences, shared
