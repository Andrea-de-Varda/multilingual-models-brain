"""Agreement metrics and lexical-key bootstrap uncertainty."""

from dataclasses import dataclass
from itertools import combinations
from statistics import mean

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

BOOTSTRAPS = 2000
MIN_CI_KEYS = 10
CI_METRICS = ("pearson", "spearman", "mae", "rmse", "mean_signed_error", "median_absolute_error")
METRIC_FIELDS = (
    "pairs", "distinct_keys", "multiple_predictions_keys", "pearson", "spearman", "mae", "rmse",
    "mean_signed_error", "median_absolute_error", "neutral_mae", "neutral_rmse",
    "prediction_mean", "prediction_sd", "prediction_q25", "prediction_median", "prediction_q75",
    "reference_mean", "reference_sd", "reference_q25", "reference_median", "reference_q75", "bootstrap_resamples",
    *(f"{name}_{bound}" for name in CI_METRICS for bound in ("ci_low", "ci_high", "ci_valid")),
)


@dataclass(frozen=True)
class Pair:
    key: str
    predicted: float
    reference: float
    source_key: str = ""
    word_id: str = ""
    upos: str = ""
    via: str = ""
    collision: str = ""
    candidate_range: float = 0.0
    native_pos: str = ""
    native_sense: str = ""
    native_sd: float | None = None
    native_n: int | None = None
    multiple: bool = False


def unique_pairs(items: list[Pair]) -> list[Pair]:
    """Collapse repeat tokens, giving each distinct assigned key and score equal weight."""
    groups: dict[str, list[Pair]] = {}
    for pair in items:
        groups.setdefault(pair.key, []).append(pair)
    result = []
    for key, group in sorted(groups.items()):
        references = {pair.reference for pair in group}
        if len(references) != 1:
            raise ValueError(f"Different native ratings entered the same evaluation key: {key!r}")
        predictions = {(pair.source_key, pair.predicted) for pair in group}
        result.append(Pair(key, mean(value for _, value in sorted(predictions)), group[0].reference,
                           multiple=len({value for _, value in predictions}) > 1))
    return result


def arrays(pairs: list[Pair]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return scores in the order of the supplied evaluation units."""
    return np.array([p.predicted for p in pairs], dtype=float), np.array([p.reference for p in pairs], dtype=float)


def correlations(x: NDArray, y: NDArray) -> NDArray[np.float64]:
    """Compute row-wise Pearson coefficients, leaving constant rows undefined."""
    delta_x = x - x.mean(axis=-1, keepdims=True)
    delta_y = y - y.mean(axis=-1, keepdims=True)
    norm = np.sqrt(np.sum(delta_x ** 2, axis=-1) * np.sum(delta_y ** 2, axis=-1))
    nonconstant = (np.ptp(x, axis=-1) > 0) & (np.ptp(y, axis=-1) > 0)
    return np.clip(np.divide(np.sum(delta_x * delta_y, axis=-1), norm,
                             out=np.full_like(norm, np.nan, dtype=float), where=nonconstant & (norm > 0)), -1, 1)


def statistics(x: NDArray, y: NDArray) -> tuple[NDArray, ...]:
    """Compute the six agreement metrics for each sample of paired scores."""
    error = x - y
    return (
        correlations(x, y), correlations(rankdata(x, axis=-1), rankdata(y, axis=-1)),
        np.mean(np.abs(error), axis=-1), np.sqrt(np.mean(error ** 2, axis=-1)),
        np.mean(error, axis=-1), np.median(np.abs(error), axis=-1),
    )


def bootstrap(x: NDArray, y: NDArray, seed: int, n: int) -> dict[str, float | int | None]:
    """Use paired draws with replacement, re-ranking inside each Spearman replicate."""
    rng = np.random.default_rng(seed)
    draws = [[] for _ in CI_METRICS]
    for start in range(0, n, 32):
        index = rng.integers(len(x), size=(min(32, n - start), len(x)))
        for bucket, sample in zip(draws, statistics(x[index], y[index]), strict=True):
            bucket.extend(sample[np.isfinite(sample)].tolist())
    bounds = {"bootstrap_resamples": n}
    for metric, samples in zip(CI_METRICS, draws, strict=True):
        low, high = map(float, np.quantile(samples, [0.025, 0.975])) if samples else (None, None)
        bounds.update({f"{metric}_ci_low": low, f"{metric}_ci_high": high, f"{metric}_ci_valid": len(samples)})
    return bounds


def measure(pairs: list[Pair], seed: int = 42, resamples: int = 0) -> dict:
    """Report agreement, score distributions and a constant neutral error baseline."""
    keys = {p.key for p in pairs}
    output = dict.fromkeys(METRIC_FIELDS)
    output.update(pairs=len(pairs), distinct_keys=len(keys),
                  multiple_predictions_keys=len({p.key for p in pairs if p.multiple}), bootstrap_resamples=0)
    if not pairs:
        return output
    x, y = arrays(pairs)
    output.update({metric: float(result[0]) if np.isfinite(result[0]) and
                   (metric not in {"pearson", "spearman"} or len(x) >= 3) else None
                   for metric, result in zip(CI_METRICS, statistics(x[None, :], y[None, :]), strict=True)})
    output.update(neutral_mae=float(np.mean(np.abs(y))), neutral_rmse=float(np.sqrt(np.mean(y ** 2))))
    for label, scores in (("prediction", x), ("reference", y)):
        output.update({f"{label}_{name}": float(value) for name, value in
                       zip(("mean", "sd", "q25", "median", "q75"),
                           (scores.mean(), scores.std(), *np.quantile(scores, [0.25, 0.5, 0.75])), strict=True)})
    if resamples and len(keys) >= MIN_CI_KEYS:
        if len(keys) != len(pairs):
            raise ValueError("Bootstrap requires distinct lexical keys")
        output.update(bootstrap(x, y, seed, resamples))
    return output


def paired_delta(left: list[Pair], right: list[Pair], seed: int, resamples: int) -> dict:
    """Measure right-minus-left MAE on already aligned independent lexical units."""
    if len(left) != len(right) or any(a.key != b.key for a, b in zip(left, right, strict=True)):
        raise ValueError("Paired comparisons require the same ordered lexical keys")
    delta = np.array([abs(b.predicted - b.reference) - abs(a.predicted - a.reference)
                      for a, b in zip(left, right, strict=True)])
    result = {
        "common_keys": len(left), "right_minus_left_mae": float(delta.mean()) if len(delta) else None,
        "delta_ci_low": None, "delta_ci_high": None,
    }
    if resamples and len(delta) >= MIN_CI_KEYS:
        rng = np.random.default_rng(seed)
        means = delta[rng.integers(len(delta), size=(resamples, len(delta)))].mean(axis=1)
        result["delta_ci_low"], result["delta_ci_high"] = map(float, np.quantile(means, [0.025, 0.975]))
    return result


def method_overlaps(views: dict[str, list[Pair]], seed: int, resamples: int) -> tuple[list[dict], list[dict]]:
    """Compare every method pair and all-method intersection on identical reference items."""
    indexes = {method: {p.key: p for p in unique_pairs(pairs)} for method, pairs in views.items()}
    metrics, deltas = [], []
    methods = tuple(views)
    for group in (*combinations(methods, 2), methods):
        keys = sorted(set.intersection(*(set(indexes[method]) for method in group)))
        samples = {method: [indexes[method][key] for key in keys] for method in group}
        for key in keys:
            if len({indexes[method][key].reference for method in group}) != 1:
                raise ValueError("The methods used different native scores on a common evaluation key")
        label = " / ".join(group)
        for method, pairs in samples.items():
            metrics.append({"method_set": label, "method": method} | measure(pairs))
        if len(group) == 2:
            left, right = group
            deltas.append({"method_set": label, "left": left, "right": right}
                          | paired_delta(samples[left], samples[right], seed, resamples))
    return metrics, deltas
