"""Paired and benchmark-ID clustered intervals for fixed annotation outputs."""

import warnings
from collections.abc import Callable, Iterator

import numpy as np
from scipy.stats import rankdata

from study_i_valence.positivity_probe.regression import distribution, interval

DRAWS = 2000
SEED = 42


def cohorts(values: dict[str, np.ndarray], references: dict[str, np.ndarray],
            human: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Make one available denominator per method and a common complete-case denominator."""
    available = {name: np.isfinite(pred) & np.isfinite(references[name]) & np.isfinite(human)
                 for name, pred in values.items()}
    shared = np.logical_and.reduce(list(available.values()))
    return {"available": available, "common": dict.fromkeys(available, shared)}


def cluster_samples(ids: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> Iterator[np.ndarray]:
    """Yield padded batches of indices, resampling each original benchmark ID as a unit."""
    unique, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    if not len(unique):
        return
    order = np.argsort(inverse, kind="stable")
    boundaries = np.r_[0, np.cumsum(counts)]
    members = np.full((len(unique), max(counts)), -1, dtype=int)
    for i, count in enumerate(counts):
        members[i, :count] = order[boundaries[i]:boundaries[i + 1]]
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 80):
        which = rng.integers(len(unique), size=(min(80, draws - start), len(unique)))
        yield members[which].reshape(len(which), -1)


def pearson(left: np.ndarray, right: np.ndarray, rank: bool = False) -> np.ndarray:
    """Vectorized paired correlation, with undefined constants returning NaN."""
    mask = np.isfinite(left) & np.isfinite(right)
    left, right = np.where(mask, left, np.nan), np.where(mask, right, np.nan)
    if rank:
        left, right = rankdata(left, axis=1, nan_policy="omit"), rankdata(right, axis=1, nan_policy="omit")
    x = left - np.nanmean(left, axis=1, keepdims=True)
    y = right - np.nanmean(right, axis=1, keepdims=True)
    denom = np.sqrt(np.nansum(x * x, axis=1) * np.nansum(y * y, axis=1))
    return divide(np.nansum(x * y, axis=1), denom)


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide only when the denominator is positive."""
    return np.divide(numerator, denominator, where=denominator > 0, out=np.full_like(numerator, np.nan, dtype=float))


def inherited(y: np.ndarray, values: np.ndarray, english: np.ndarray, constant: float,
              positivity: bool) -> dict[str, np.ndarray]:
    """Compare inherited English human ratings with paired target and English predictions."""
    rank = pearson(y, values, True)
    result = {"pearson": pearson(y, values), "spearman": rank,
              "english_spearman": pearson(y, english, True), "delta_spearman": rank - pearson(y, english, True)}
    if positivity:
        error = values - y
        mae = np.nanmean(abs(error), axis=1)
        english_mae = np.nanmean(abs(english - y), axis=1)
        baseline = np.nanmean(abs(y - constant), axis=1)
        result |= {"mae": mae, "rmse": np.sqrt(np.nanmean(error * error, axis=1)),
                   "r2": 1 - divide(np.nanmean(error * error, axis=1), np.nanvar(y, axis=1)),
                   "english_mae": english_mae, "delta_mae": mae - english_mae,
                   "constant_mae": baseline, "constant_rmse": np.sqrt(np.nanmean((y - constant) ** 2, axis=1)),
                   "constant_r2": 1 - divide(np.nanmean((y - constant) ** 2, axis=1), np.nanvar(y, axis=1)),
                   "delta_mae_vs_constant": mae - baseline}
    return result


def consistency(values: np.ndarray, english: np.ndarray) -> dict[str, np.ndarray]:
    """Describe paired shifts with absolute differences and variance ratio."""
    delta = values - english
    return {"pearson": pearson(values, english), "spearman": pearson(values, english, True),
            "mean_signed_shift": np.nanmean(delta, axis=1), "mean_absolute_difference": np.nanmean(abs(delta), axis=1),
            "median_absolute_difference": np.nanmedian(abs(delta), axis=1),
            "variance_ratio": divide(np.nanvar(values, axis=1), np.nanvar(english, axis=1))}


def summarize(ids: np.ndarray, values: list[np.ndarray], score: Callable, draws: int = DRAWS) -> dict:
    """Evaluate point estimates and paired percentile intervals on shared draws."""
    if not len(ids):
        return {"n": 0, "clusters": 0, "bootstrap_draws": 0}
    if any(len(column) != len(ids) or not np.isfinite(column).all() for column in values):
        raise ValueError("Bootstrap requires finite paired columns and one ID per observation")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Undefined bootstrap correlations return NaN.
        point = score(*(column[None, :] for column in values))
        samples: dict[str, list[float]] = {key: [] for key in point}
        for indices in cluster_samples(ids, draws):
            scores = score(*(np.where(indices >= 0, column[indices], np.nan) for column in values))
            for key, sample in scores.items():
                samples[key].extend(sample.tolist())
    report = {"n": len(ids), "clusters": len(np.unique(ids)), "bootstrap_draws": draws}
    for key, result in point.items():
        report[key] = float(result[0]) if np.isfinite(result[0]) else None
        report[f"{key}_ci_low"], report[f"{key}_ci_high"] = interval(samples[key])
    return report


def prediction_distribution(values: np.ndarray, english: np.ndarray) -> dict:
    """Keep actual target and corresponding English quantiles on the same IDs."""
    return distribution(values) | {f"english_{key}": result for key, result in distribution(english).items()}
