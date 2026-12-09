"""Deterministic multi-regime benchmark generator for TreeHFD (NeurIPS 2025).

Provides 4 diverse tabular regression regimes with pre-fitted deterministic XGBoost
models (2 subset regimes + 4 full regimes) using SHA-256-derived seeds so every
process produces bit-exact splits and XGBoost trees.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np
from sklearn.datasets import load_diabetes
import xgboost as xgb


SUBSET_REGIMES = ("correlated_nonlinear", "strong_collinear")
FULL_REGIMES = (
    "correlated_nonlinear",
    "strong_collinear",
    "high_order_mix",
    "diabetes_real",
)


@dataclass
class TreeHFDRegime:
    regime: str
    seed: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    xgb_model: xgb.XGBRegressor
    xgb_pred_test: np.ndarray


def _stable_seed(regime: str, seed: int) -> int:
    digest = hashlib.sha256(f"treehfd:{regime}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _make_correlated_gaussian(rng: np.random.Generator, n: int, dim: int, rho: float) -> np.ndarray:
    cov = np.full((dim, dim), rho, dtype=np.float64)
    np.fill_diagonal(cov, 1.0)
    return rng.multivariate_normal(np.zeros(dim), cov, size=n)


def load_regime(regime: str, seed: int = 0) -> TreeHFDRegime:
    if regime not in FULL_REGIMES:
        raise ValueError(f"Unknown regime '{regime}'. Expected one of {FULL_REGIMES}")

    s = _stable_seed(regime, seed)
    rng = np.random.default_rng(s)

    if regime == "correlated_nonlinear":
        # Official Bénard (NeurIPS 2025) simulated benchmark with dependent inputs (rho=0.5)
        X_tr = _make_correlated_gaussian(rng, 1800, 6, rho=0.5)
        y_tr = np.sin(2.0 * np.pi * X_tr[:, 0]) + X_tr[:, 0] * X_tr[:, 1] + X_tr[:, 2] * X_tr[:, 3]
        y_tr += rng.normal(0.0, 0.5, size=len(X_tr))
        X_te = _make_correlated_gaussian(rng, 1200, 6, rho=0.5)
        y_te = np.sin(2.0 * np.pi * X_te[:, 0]) + X_te[:, 0] * X_te[:, 1] + X_te[:, 2] * X_te[:, 3]
        y_te += rng.normal(0.0, 0.5, size=len(X_te))
        max_depth, n_est = 5, 45
    elif regime == "strong_collinear":
        # High collinearity (rho=0.85) stressing hierarchical orthogonality & sparse 2D cells
        X_tr = _make_correlated_gaussian(rng, 1600, 8, rho=0.85)
        y_tr = (
            1.5 * np.tanh(X_tr[:, 0])
            - 1.2 * X_tr[:, 1] ** 2
            + 1.3 * X_tr[:, 0] * X_tr[:, 2]
            - 0.9 * X_tr[:, 3] * X_tr[:, 4]
            + 0.7 * np.cos(X_tr[:, 5])
        )
        y_tr += rng.normal(0.0, 0.4, size=len(X_tr))
        X_te = _make_correlated_gaussian(rng, 1200, 8, rho=0.85)
        y_te = (
            1.5 * np.tanh(X_te[:, 0])
            - 1.2 * X_te[:, 1] ** 2
            + 1.3 * X_te[:, 0] * X_te[:, 2]
            - 0.9 * X_te[:, 3] * X_te[:, 4]
            + 0.7 * np.cos(X_te[:, 5])
        )
        y_te += rng.normal(0.0, 0.4, size=len(X_te))
        max_depth, n_est = 5, 45
    elif regime == "high_order_mix":
        # Mixed 2nd + 3rd order interactions and nonlinearities (rho=0.6)
        X_tr = _make_correlated_gaussian(rng, 1600, 7, rho=0.6)
        y_tr = (
            np.sin(np.pi * X_tr[:, 0])
            + 0.9 * X_tr[:, 1] * X_tr[:, 2]
            + 0.6 * X_tr[:, 0] * X_tr[:, 1] * X_tr[:, 2]
            + 0.8 * np.maximum(0.0, X_tr[:, 3] - X_tr[:, 4])
            - 0.5 * X_tr[:, 5] ** 2
        )
        y_tr += rng.normal(0.0, 0.4, size=len(X_tr))
        X_te = _make_correlated_gaussian(rng, 1200, 7, rho=0.6)
        y_te = (
            np.sin(np.pi * X_te[:, 0])
            + 0.9 * X_te[:, 1] * X_te[:, 2]
            + 0.6 * X_te[:, 0] * X_te[:, 1] * X_te[:, 2]
            + 0.8 * np.maximum(0.0, X_te[:, 3] - X_te[:, 4])
            - 0.5 * X_te[:, 5] ** 2
        )
        y_te += rng.normal(0.0, 0.4, size=len(X_te))
        max_depth, n_est = 6, 45
    else:
        # Real sklearn diabetes dataset (10 correlated clinical features)
        data = load_diabetes()
        X_all = np.asarray(data.data, dtype=np.float64)
        y_all = np.asarray(data.target, dtype=np.float64)
        y_all = (y_all - y_all.mean()) / (y_all.std() + 1e-12)
        perm = rng.permutation(len(X_all))
        n_tr = int(0.7 * len(X_all))
        X_tr, y_tr = X_all[perm[:n_tr]], y_all[perm[:n_tr]]
        X_te, y_te = X_all[perm[n_tr:]], y_all[perm[n_tr:]]
        max_depth, n_est = 4, 40

    model = xgb.XGBRegressor(
        learning_rate=0.1,
        n_estimators=n_est,
        max_depth=max_depth,
        random_state=int(s % (2**31 - 1)),
        n_jobs=1,
        tree_method="exact",
    )
    model.fit(X_tr, y_tr)
    xgb_pred = np.asarray(model.predict(X_te), dtype=np.float64)
    return TreeHFDRegime(
        regime=regime,
        seed=seed,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        xgb_model=model,
        xgb_pred_test=xgb_pred,
    )
