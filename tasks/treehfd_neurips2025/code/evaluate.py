"""Immutable evaluation metrics for TreeHFD (NeurIPS 2025) benchmark.

DO NOT MODIFY THIS FILE during experimentation (CoE I2 Specification Compliance).

Evaluates a Hoeffding Functional Decomposition (eta0, y_main, y_order2, interaction_list)
on held-out test data `(X_test, y_test, xgb_pred_test)` across 4 core metrics:
  1. resid_nmse (lower is better): Normalized MSE between XGBoost predictions and HFD sum
  2. ortho_violation (lower is better): Out-of-sample zero-mean + hierarchical orthogonality violation
  3. test_r2 (higher is better): Out-of-sample R^2 of the explainable HFD surrogate vs ground-truth y_test
  4. fit_time_sec (lower is better): Wall-clock fit time in seconds
"""

from __future__ import annotations

import numpy as np


def _binned_conditional_rms(values: np.ndarray, cond_feature: np.ndarray, n_bins: int = 8) -> float:
    """Estimate RMS of E[values | cond_feature] over quantile bins on held-out test data."""
    if values.size == 0 or np.allclose(values, 0.0):
        return 0.0
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(cond_feature, qs))
    if edges.size <= 2:
        return float(abs(np.mean(values)))
    bin_ids = np.digitize(cond_feature, edges[1:-1], right=False)
    total = float(len(values))
    weighted_sq = 0.0
    for b in range(edges.size - 1):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        if cnt > 0:
            weighted_sq += (cnt / total) * float(np.mean(values[mask]) ** 2)
    return float(np.sqrt(max(weighted_sq, 0.0)))


def evaluate_decomposition(
    eta0: float,
    y_main: np.ndarray,
    y_order2: np.ndarray,
    interaction_list: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    xgb_pred_test: np.ndarray,
    fit_time_sec: float,
) -> dict[str, float]:
    """Compute fidelity, theoretical HFD orthogonality, predictive R^2, and runtime."""
    y_main = np.asarray(y_main, dtype=np.float64)
    y_order2 = np.asarray(y_order2, dtype=np.float64)
    if y_main.ndim == 1:
        y_main = y_main.reshape(-1, 1)
    if y_order2.ndim == 1:
        y_order2 = y_order2.reshape(-1, 1) if y_order2.size else np.zeros((len(X_test), 0))

    hfd_pred = float(eta0) + np.sum(y_main, axis=1) + (
        np.sum(y_order2, axis=1) if y_order2.shape[1] > 0 else 0.0
    )

    var_xgb = float(np.var(xgb_pred_test)) + 1e-12
    resid_nmse = float(np.mean((xgb_pred_test - hfd_pred) ** 2) / var_xgb)

    var_y = float(np.var(y_test)) + 1e-12
    test_r2 = float(1.0 - np.mean((y_test - hfd_pred) ** 2) / var_y)

    # Zero-mean violation of main effects & interactions (normalized by std(xgb_pred))
    scale = float(np.sqrt(var_xgb))
    mean_viols = [float(abs(np.mean(y_main[:, j])) / scale) for j in range(y_main.shape[1])]
    if y_order2.shape[1] > 0:
        mean_viols.extend(
            float(abs(np.mean(y_order2[:, k])) / scale) for k in range(y_order2.shape[1])
        )
    zero_mean_viol = float(np.mean(mean_viols)) if mean_viols else 0.0

    # Hierarchical orthogonality violation: E[g_{j,k}(X_j, X_k) | X_j] == 0 and | X_k == 0
    hier_viols: list[float] = []
    if y_order2.shape[1] > 0 and len(interaction_list) == y_order2.shape[1]:
        for idx, pair in enumerate(interaction_list):
            j, k = int(pair[0]), int(pair[1])
            g_jk = y_order2[:, idx]
            hier_viols.append(_binned_conditional_rms(g_jk, X_test[:, j]) / scale)
            hier_viols.append(_binned_conditional_rms(g_jk, X_test[:, k]) / scale)
    hier_viol = float(np.mean(hier_viols)) if hier_viols else 0.0

    ortho_violation = float(0.5 * zero_mean_viol + 0.5 * hier_viol)

    return {
        "resid_nmse": round(resid_nmse, 6),
        "ortho_violation": round(ortho_violation, 6),
        "test_r2": round(test_r2, 6),
        "fit_time_sec": round(float(fit_time_sec), 4),
    }
