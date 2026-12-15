"""Paired contextual comparisons and independent positivity benchmark metrics."""

import numpy as np

from study_i_valence.validation.metrics import correlations, rankdata


def distribution(values: list[float], prefix: str) -> dict:
    """Aggregate a possibly empty score distribution."""
    x = np.asarray(values, dtype=float)
    stats = (float(x.mean()), float(x.std()), *map(float, np.quantile(x, [0, .25, .5, .75, 1]))) if len(x) else (None,) * 7
    return {f"{prefix}_{name}": val for name, val in zip(("mean", "sd", "min", "q25", "median", "q75", "max"), stats)}


def paired(x: list[float], y: list[float], seed: int, differences: bool = True) -> dict:
    """Report correlations with paired percentile intervals over independent units."""
    if len(x) != len(y):
        raise ValueError("Paired comparisons require equal lengths")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    def measures(a, b):
        output = [correlations(a, b), correlations(rankdata(a, axis=-1), rankdata(b, axis=-1))]
        if differences:
            d = b - a
            output.extend([abs(d).mean(axis=-1), np.median(abs(d), axis=-1), d.mean(axis=-1)])
        return output
    names = ["pearson", "spearman"] + (["mean_absolute_difference", "median_absolute_difference",
                                         "mean_signed_difference"] if differences else [])
    estimates = measures(x[None, :], y[None, :]) if n else [[np.nan]] * len(names)
    draws = [[] for _ in names]
    if n >= 10:
        for _ in range(20):
            ids = rng.integers(n, size=(100, n))
            for values, simulated in zip(draws, measures(x[ids], y[ids]), strict=True):
                values.extend(simulated[np.isfinite(simulated)].tolist())
    row = {"pairs": n, "bootstrap_draws": 2000 if n >= 10 else 0}
    for name, value, values in zip(names, estimates, draws, strict=True):
        low, high = map(float, np.quantile(values, [.025, .975])) if values else (None, None)
        row.update({name: float(value[0]) if np.isfinite(value[0]) and (n >= 3 or name not in ("pearson", "spearman")) else None,
                    f"{name}_ci_low": low, f"{name}_ci_high": high})
    return row


def agreement(direct: list[dict], translated: list[dict], seed: int) -> dict:
    """Align comparable predictions and report polarity, class and entropy changes."""
    if len(direct) != len(translated):
        raise ValueError("Expected predictions in the same sentence order")
    common = [(a, b) for a, b in zip(direct, translated, strict=True) if a["status"] == b["status"] == "ok"]
    x = [a["sentiment_proxy"] for a, _ in common]
    y = [b["sentiment_proxy"] for _, b in common]
    conf = {(a, b): 0 for a in ("negative", "neutral", "positive") for b in ("negative", "neutral", "positive")}
    for a, b in common:
        conf[a["predicted_class"], b["predicted_class"]] += 1
    return paired(x, y, seed) | {
        "total": len(direct), "direct_valid": sum(a["status"] == "ok" for a in direct),
        "translated_valid": sum(b["status"] == "ok" for b in translated),
        "class_agreement": sum(a == b for a, b in [(a["predicted_class"], b["predicted_class"]) for a,b in common])/len(common) if common else None,
        "sign_reversals": sum(a*b < 0 for a,b in zip(x,y,strict=True)),
        "margin_pairs": sum(min(abs(a),abs(b)) >= .1 for a,b in zip(x,y,strict=True)),
        "margin_sign_reversals": sum(a*b < 0 and min(abs(a),abs(b)) >= .1 for a,b in zip(x,y,strict=True)),
    } | {f"direct_{a}_translated_{b}": n for (a,b),n in conf.items()} | distribution(x,"direct") | distribution(y,"translated") | distribution(
        [b["entropy"]-a["entropy"] for a,b in common], "entropy_change")
