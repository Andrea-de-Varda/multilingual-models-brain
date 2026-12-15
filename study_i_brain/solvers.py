"""Author Himalaya fitting and strict nested training-only fitting."""

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler

from demo import demo_utils as demo

from .design import inner_splits

ALPHAS = np.array(demo.ALPHAS, dtype=float)


@dataclass
class Fit:
    """Outer-test predictions and training-fitted target scaling by model column."""

    prediction: np.ndarray
    alphas: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    provenance: dict
    inner_mse: np.ndarray | None


def array_hash(values: np.ndarray) -> str:
    """Fingerprint a preprocessing vector by dtype, shape and exact bytes."""
    array = np.ascontiguousarray(values)
    fingerprint = hashlib.sha256(repr((array.shape, array.dtype.str)).encode())
    fingerprint.update(memoryview(array).cast("B"))
    return fingerprint.hexdigest()


def target_scale(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the same independent sklearn scaler to each training response column."""
    scaled, means, scales = [], [], []
    for column in y.T:
        scaler = StandardScaler()
        scaled.append(scaler.fit_transform(column[:, None])[:, 0])
        means.append(scaler.mean_[0])
        scales.append(scaler.scale_[0])
    return np.column_stack(scaled), np.array(means), np.array(scales)


def estimator_defaults() -> dict:
    """Read installed Himalaya estimator parameters, including effective inner CV."""
    from himalaya.kernel_ridge import KernelRidgeCV
    from himalaya.ridge import RidgeCV

    return {cls.__name__: cls().get_params() | {"alphas": ALPHAS.tolist(),
            "effective_cv": "KFold(n_splits=5, shuffle=False) in ordered training-observation space"}
            for cls in (KernelRidgeCV, RidgeCV)}


def faithful_fit(x: np.ndarray, y: np.ndarray, test: np.ndarray, backend: str) -> Fit:
    """Run the unchanged Himalaya estimators with author outer-trained preprocessing."""
    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import KernelRidgeCV
    from himalaya.ridge import RidgeCV

    set_backend(backend)
    scaler = StandardScaler()
    a, b = scaler.fit_transform(x), scaler.transform(test)
    y_scaled, means, scales = target_scale(y)
    cls = RidgeCV if a.shape[0] > a.shape[1] else KernelRidgeCV
    if backend.startswith("torch"):
        import torch

        device = "cuda" if backend == "torch_cuda" else "cpu"
        a, b, y_scaled = (torch.as_tensor(np.ascontiguousarray(data), dtype=torch.float32, device=device)
                          for data in (a, b, y_scaled))
    model = cls(alphas=ALPHAS).fit(a, y_scaled)
    be = get_backend()
    prediction = be.to_numpy(model.predict(b))
    alphas = be.to_numpy(model.best_alphas_)
    return Fit(prediction, alphas, means, scales, {
        "estimator": cls.__name__, "backend": backend, "dtype": model.dtype_, "inner_folds": 5,
        "scaler_fit": "outer training only; reused inside installed Himalaya CV",
        "imputer_fit": "original whole-record mean before folds",
        "feature_mean_sha256": array_hash(scaler.mean_), "feature_scale_sha256": array_hash(scaler.scale_),
    }, None)


def feature_scaling(x: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit imputation and scaling on the given training partition only."""
    x = x.astype(np.float64, copy=False)
    test = test.astype(np.float64, copy=False)
    if not np.isfinite(x).any(axis=0).all():
        raise ValueError("Cannot fit training-only imputation to an all-missing feature")
    center = np.nanmean(x, axis=0)
    a = np.where(np.isnan(x), center, x)
    b = np.where(np.isnan(test), center, test)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Infinite embeddings cannot be imputed")
    scale = StandardScaler()
    a, b = scale.fit_transform(a), scale.transform(b)
    return a, b, {"impute_sha256": array_hash(center), "feature_mean_sha256": array_hash(scale.mean_),
                  "feature_scale_sha256": array_hash(scale.scale_),
                  "missing_train_rows": int(np.isnan(x).any(axis=1).sum()),
                  "missing_evaluation_rows": int(np.isnan(test).any(axis=1).sum())}


def spectrum(x: np.ndarray, y: np.ndarray, test: np.ndarray, backend: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagonalize the smaller Ridge system and project the train targets and test design."""
    dual = x.shape[0] <= x.shape[1]
    if backend == "numpy":
        gram = x @ x.T if dual else x.T @ x
        values, basis = eigh(gram, overwrite_a=True, check_finite=False)
        y_axis = basis.T @ (y if dual else x.T @ y)
        x_axis = (test @ x.T if dual else test) @ basis
    elif backend in {"torch", "torch_cuda"}:
        import torch

        device = "cuda" if backend == "torch_cuda" else "cpu"
        a, b, c = (torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float64, device=device) for v in (x, y, test))
        gram = a @ a.T if dual else a.T @ a
        roots, basis = torch.linalg.eigh(gram)
        values = roots.cpu().numpy()
        y_axis = (basis.T @ (b if dual else a.T @ b)).cpu().numpy()
        x_axis = ((c @ a.T if dual else c) @ basis).cpu().numpy()
    else:
        raise ValueError(f"Unsupported backend {backend}")
    return np.maximum(values, 0), y_axis, x_axis


def ridge_grid(x: np.ndarray, y: np.ndarray, test: np.ndarray, backend: str = "numpy") -> np.ndarray:
    """Predict all candidate alphas with the exact no-intercept Ridge objective."""
    roots, projection, test_basis = spectrum(x, y, test, backend)
    coef = projection[None, :, :] / (roots[None, :, None] + ALPHAS[:, None, None])
    return np.einsum("tw,awp->atp", test_basis, coef)


def strict_fit(x: np.ndarray, y: np.ndarray, test: np.ndarray, groups: np.ndarray, backend: str = "numpy") -> Fit:
    """Choose alpha by nested blocked validation and refit the outer train split.

    x and test are (TR observations, features). y is (training observations,
    model targets); groups gives the original temporal block of each training
    row, shared by repeated stimulus observations. Pipeline transforms are
    refitted on each inner training set. Ridge minimizes squared error plus
    alpha times the squared coefficient norm, without a separate intercept in
    standardized space. The reported outer prediction is standardized in the
    outer-training target units. Mean validation MSE gives each of the five
    inner partitions equal weight, and the smallest alpha wins an exact tie.
    """
    scores, evidence = [], []
    for train, validation in inner_splits(groups):
        a, b, record = feature_scaling(x[train], x[validation])
        y_scaled, means, scales = target_scale(y[train])
        expected = (y[validation] - means) / scales
        predicted = ridge_grid(a, y_scaled, b, backend)
        scores.append(np.mean((predicted - expected[None, ...]) ** 2, axis=1))
        evidence.append(record | {"validation_blocks": sorted(set(groups[validation].tolist())),
                                  "target_means": means.tolist(), "target_scales": scales.tolist()})
    errors = np.mean(scores, axis=0)
    # Argmin returns the first exact tie in the grid, which is the smallest alpha.
    selected = np.argmin(errors, axis=0)
    a, b, record = feature_scaling(x, test)
    y_scaled, means, scales = target_scale(y)
    roots, projection, test_basis = spectrum(a, y_scaled, b, backend)
    alphas = ALPHAS[selected]
    prediction = test_basis @ (projection / (roots[:, None] + alphas[None, :]))
    return Fit(prediction, alphas, means, scales, record | {
        "estimator": "float64 linear Ridge with exact dual or primal eigendecomposition",
        "backend": backend, "dtype": "float64", "inner_folds": evidence,
        "scaler_fit": "fresh inner training partitions, then full outer train",
        "imputer_fit": "fresh inner training partitions, then full outer train",
    }, errors)
