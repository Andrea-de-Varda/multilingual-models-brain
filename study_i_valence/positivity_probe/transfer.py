"""Transfer fixed English-trained regressors and summarize exploratory comparisons."""

import math
from itertools import combinations
from typing import Any

import numpy as np

from study_i_valence.contextual.data import Sentence

from .embeddings import LAYERS, MODELS, Representations
from .inputs import proxy
from .regression import clip, correlation, distribution
from .split import SEED

POSITIVITY = ("VAL-7D", "VAL-7E", "VAL-7C-direct", "VAL-7C-translated")
CONTEXT = {"VAL-4-proxy": "VAL-7C-direct", "VAL-5-proxy": "VAL-7C-translated"}


def prediction_fields(value: float) -> dict:
    """Keep missing values blank and report both raw and clipped predictions."""
    if not math.isfinite(value):
        return {"raw_prediction": None, "prediction": None, "clipped": None}
    bounded = float(clip(value))
    return {"raw_prediction": float(value), "prediction": bounded, "clipped": bounded != value}


def embedding_predictions(text_count: int, offset: int, representations: dict[str, Representations],
                          models: dict[str, Any], configurations: dict[str, dict]) -> dict[str, np.ndarray]:
    """Predict only finite embeddings with the selected layer and fixed Ridge fit."""
    result = {}
    for method, representation in representations.items():
        layer = configurations[method]["layer"]
        x = representation.vectors[offset:offset + text_count, LAYERS.index(layer), :]
        valid = np.isfinite(x).all(axis=1)
        raw = np.full(text_count, np.nan)
        if valid.any():
            raw[valid] = models[method].predict(x[valid].astype(np.float64))
        result[method] = raw
    return result


def calibrate(values: np.ndarray, model: Any) -> np.ndarray:
    """Calibrate available contextual proxies with the same English affine fit."""
    raw = np.full_like(values, np.nan, dtype=float)
    valid = np.isfinite(values)
    if valid.any():
        raw[valid] = model.predict(values[valid, None])
    return raw


def run(sentences: list[Sentence], challenges: list[dict], joined: dict, offset: int,
        representations: dict[str, Representations], models: dict[str, Any],
        configurations: dict[str, dict], cardiff_revision: str) -> dict[str, list[dict]]:
    """Export all transfer records and quantify common-set descriptive agreement."""
    n = len(sentences)
    raw = embedding_predictions(n, offset, representations, models, configurations)
    prior = {method: [joined["contextual"][key + (method,)] for key in joined["keys"]] for method in ("VAL-4", "VAL-5")}
    lexical = [joined["lexical"][key] for key in joined["keys"]]
    lex = np.array([float(row["lexical_mean"]) if row["lexical_mean"] else np.nan for row in lexical])
    strict = np.array([int(row["scored"]) >= 2 and float(row["coverage"] or 0) >= .6 for row in lexical])
    proxies = {label: np.array([proxy(row) for row in prior[label[:5]]]) for label in CONTEXT}
    for label, method in CONTEXT.items():
        raw[method] = calibrate(proxies[label], models["VAL-7C"])

    details = []
    for i, sentence in enumerate(sentences):
        for method in POSITIVITY:
            row = {"language": sentence.language, "sentence_id": sentence.sentence_id,
                   "start": sentence.start, "end": sentence.end, "text": sentence.text,
                   "potential_fragment": sentence.potential_truncation, "boundary_status": sentence.boundary_status,
                   "method": method}
            if method in MODELS:
                rep = representations[method]
                row |= {"model": MODELS[method].model, "revision": MODELS[method].revision,
                        "layer": configurations[method]["layer"], "alpha": configurations[method]["alpha"],
                        "status": rep.status[offset + i], "input_tokens": rep.input_tokens[offset + i],
                        "content_tokens": rep.content_tokens[offset + i]}
            else:
                baseline = prior["VAL-4" if method.endswith("-direct") else "VAL-5"][i]
                row |= {"model": "cardiffnlp/twitter-xlm-roberta-base-sentiment", "revision": cardiff_revision,
                        "status": baseline["status"], "input_tokens": baseline["input_tokens"]}
            details.append(row | prediction_fields(raw[method][i]))

    lang = np.array([sentence.language for sentence in sentences])
    scopes = {"ALL": np.ones(n, dtype=bool)} | {name: lang == name for name in sorted(set(lang))}
    positive = {method: clip(value) for method, value in raw.items()}
    all_positive = np.logical_and.reduce([np.isfinite(positive[method]) for method in POSITIVITY])
    comparators = positive | proxies | {"VAL-2-lexical": lex}
    summaries, agreement = [], []
    for name, scope in scopes.items():
        for method, values in raw.items():
            usable = scope & np.isfinite(values)
            actual = values[usable]
            row = {"language": name, "method": method, "total": int(scope.sum()), "n": int(usable.sum()),
                   "coverage": float(usable.sum() / scope.sum()), "failures": int((scope & ~usable).sum()),
                   "raw_below_1": int((actual < 1).sum()), "raw_above_7": int((actual > 7).sum())}
            summaries.append(row | distribution(clip(actual)) |
                             {f"raw_{key}": val for key, val in distribution(actual).items()})
        pairs = list(combinations(POSITIVITY, 2)) + [
            (left, right) for left in POSITIVITY[:2] for right in (*CONTEXT, "VAL-2-lexical")]
        for left, right in pairs:
            x, y = comparators[left], comparators[right]
            evaluable = scope & np.isfinite(x) & np.isfinite(y)
            same_scale = right in POSITIVITY
            subsets = {"pairwise": evaluable, "all_positivity_common": evaluable & all_positive}
            if right == "VAL-2-lexical":
                subsets |= {"lexical_strict": evaluable & strict,
                            "lexical_strict_all_positivity_common": evaluable & strict & all_positive}
            for subset, shared in subsets.items():
                a, b = x[shared], y[shared]
                difference = abs(a - b) if same_scale else np.empty(0)
                agreement.append({"language": name, "left": left, "right": right, "subset": subset,
                                  "n": len(a), "pearson": correlation(a, b), "spearman": correlation(a, b, rank=True),
                                  "mean_absolute_difference": float(difference.mean()) if len(difference) else None,
                                  "median_absolute_difference": float(np.median(difference)) if len(difference) else None})

    challenge_raw = embedding_predictions(len(challenges), offset + n, representations, models, configurations)
    for label, method in CONTEXT.items():
        vals = [proxy(joined["challenges"][r["language"], r["text"], label[:5]]) for r in challenges]
        challenge_raw[method] = calibrate(np.array(vals), models["VAL-7C"])
    challenge_output = [{"language": row["language"], "text": row["text"], "method": method} |
                        prediction_fields(value) for method, values in challenge_raw.items()
                        for row, value in zip(challenges, values, strict=True)]

    rng = np.random.default_rng(SEED)
    reviews = []
    for reference in POSITIVITY[1:]:
        gap = abs(positive["VAL-7D"] - positive[reference])
        available = np.flatnonzero(np.isfinite(gap))
        largest = available[np.argsort(-gap[available], kind="stable")[:5]]
        sampled = rng.choice(available, min(5, len(available)), replace=False)
        for kind, indices in (("largest", largest), ("seeded_random", sampled)):
            reviews.extend({"sample": kind, "reference": reference, "language": sentences[i].language,
                            "sentence_id": sentences[i].sentence_id, "text": sentences[i].text,
                            "primary": positive["VAL-7D"][i], "comparison": positive[reference][i],
                            "absolute_difference": gap[i]} for i in indices)
    return {"transfer_predictions": details, "transfer_summary": summaries, "cross_method_agreement": agreement,
            "challenge_predictions": challenge_output, "study_disagreements": reviews}
