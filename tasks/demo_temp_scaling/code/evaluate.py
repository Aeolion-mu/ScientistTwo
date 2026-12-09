"""Immutable evaluation harness for multiclass probability calibration.

DO NOT MODIFY THIS FILE during experimentation (protected by CoE I2 Specification Audit).
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_macro_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    n_classes = probs.shape[1]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    class_eces: list[float] = []
    for c in range(n_classes):
        p_c = probs[:, c]
        y_c = (y_true == c).astype(np.float64)
        c_ece = 0.0
        for b in range(n_bins):
            lo, hi = bins[b], bins[b + 1]
            mask = (p_c >= lo) & (p_c <= hi) if b == 0 else (p_c > lo) & (p_c <= hi)
            count = int(np.sum(mask))
            if count > 0:
                c_ece += (count / n) * abs(float(np.mean(y_c[mask])) - float(np.mean(p_c[mask])))
        class_eces.append(c_ece)
    return float(np.mean(class_eces))


def evaluate_predictions(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Evaluate calibrated probabilities on all 5 benchmark metrics."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] != len(y_true):
        raise ValueError(f"Invalid probability shape {probs.shape} for y_true len {len(y_true)}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Non-finite values in predicted probabilities")
    if np.any(probs < -1e-6) or np.max(np.abs(np.sum(probs, axis=1) - 1.0)) > 1e-3:
        raise ValueError("Probabilities must be non-negative and sum to 1 per sample")

    clipped = np.clip(probs, 1e-12, 1.0)
    clipped = clipped / np.sum(clipped, axis=1, keepdims=True)

    nll = float(-np.mean(np.log(clipped[np.arange(len(y_true)), y_true])))
    one_hot = np.zeros_like(clipped)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    brier = float(np.mean(np.sum((clipped - one_hot) ** 2, axis=1)))
    acc = float(np.mean(np.argmax(clipped, axis=1) == y_true))
    ece = compute_ece(clipped, y_true, n_bins=15)
    macro_ece = compute_macro_ece(clipped, y_true, n_bins=15)

    return {
        "ece": round(ece, 6),
        "macro_ece": round(macro_ece, 6),
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "accuracy": round(acc, 6),
    }
