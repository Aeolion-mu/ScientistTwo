"""Deterministic multi-regime multiclass calibration benchmark suite.

DO NOT MODIFY THIS FILE during experimentation (protected by CoE I2 Specification Audit).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np
from sklearn.datasets import load_digits, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


SUBSET_REGIMES = ("clean_iid", "cov_shift")
FULL_REGIMES = (
    "clean_iid",
    "cov_shift",
    "long_tail",
    "heteroscedastic",
    "label_noise",
    "digits_shift",
)


@dataclass(frozen=True)
class RegimeSplit:
    regime: str
    seed: int
    n_classes: int
    X_cal: np.ndarray
    logits_cal: np.ndarray
    y_cal: np.ndarray
    X_test: np.ndarray
    logits_test: np.ndarray
    y_test: np.ndarray


def _fit_overconfident_base(X_tr: np.ndarray, y_tr: np.ndarray, seed: int, logit_scale: float = 2.4) -> tuple[StandardScaler, LogisticRegression, float]:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=8.0, max_iter=500, random_state=seed)
    clf.fit(Xs, y_tr)
    return scaler, clf, logit_scale


def _predict_logits(scaler: StandardScaler, clf: LogisticRegression, X: np.ndarray, scale: float) -> np.ndarray:
    Xs = scaler.transform(X)
    raw = clf.decision_function(Xs)
    if raw.ndim == 1:
        raw = np.stack([-raw, raw], axis=1)
    return (raw * scale).astype(np.float64)


def _deterministic_regime_offset(regime: str) -> int:
    digest = hashlib.sha256(regime.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 997


def load_regime(regime: str, seed: int = 0) -> RegimeSplit:
    rng = np.random.default_rng(1000 + seed * 97 + _deterministic_regime_offset(regime))

    if regime == "clean_iid":
        X, y = make_classification(
            n_samples=2600,
            n_features=20,
            n_informative=12,
            n_redundant=4,
            n_classes=5,
            n_clusters_per_class=1,
            class_sep=1.2,
            random_state=seed + 11,
        )
        X_tr, y_tr = X[:1000], y[:1000]
        X_cal, y_cal = X[1000:1600], y[1000:1600]
        X_te, y_te = X[1600:], y[1600:]
        scaler, clf, scale = _fit_overconfident_base(X_tr, y_tr, seed, logit_scale=2.5)
        l_cal = _predict_logits(scaler, clf, X_cal, scale)
        l_te = _predict_logits(scaler, clf, X_te, scale)
        return RegimeSplit(regime, seed, 5, X_cal, l_cal, y_cal, X_te, l_te, y_te)

    if regime == "cov_shift":
        X, y = make_classification(
            n_samples=2600,
            n_features=20,
            n_informative=12,
            n_redundant=4,
            n_classes=5,
            n_clusters_per_class=1,
            class_sep=1.15,
            random_state=seed + 23,
        )
        X_tr, y_tr = X[:1000], y[:1000]
        X_cal, y_cal = X[1000:1600].copy(), y[1000:1600].copy()
        X_te, y_te = X[1600:].copy(), y[1600:].copy()

        # Feature-dependent overconfidence + covariate shift in test
        scaler, clf, scale = _fit_overconfident_base(X_tr, y_tr, seed, logit_scale=2.0)
        # Half of cal and 70% of test experience progressive feature norm shift
        cal_norm = np.linalg.norm(scaler.transform(X_cal), axis=1, keepdims=True)
        X_te = X_te + rng.normal(0.0, 0.85, size=X_te.shape)
        te_norm = np.linalg.norm(scaler.transform(X_te), axis=1, keepdims=True)

        l_cal = _predict_logits(scaler, clf, X_cal, scale) * (0.7 + 0.35 * (cal_norm / (cal_norm.mean() + 1e-8)))
        l_te = _predict_logits(scaler, clf, X_te, scale) * (0.7 + 0.55 * (te_norm / (cal_norm.mean() + 1e-8)))
        return RegimeSplit(regime, seed, 5, X_cal, l_cal, y_cal, X_te, l_te, y_te)

    if regime == "long_tail":
        weights = [0.42, 0.25, 0.16, 0.10, 0.07]
        X, y = make_classification(
            n_samples=3000,
            n_features=20,
            n_informative=12,
            n_redundant=3,
            n_classes=5,
            n_clusters_per_class=1,
            weights=weights,
            class_sep=1.1,
            random_state=seed + 37,
        )
        X_tr, y_tr = X[:1100], y[:1100]
        X_cal, y_cal = X[1100:1900], y[1100:1900]
        X_te, y_te = X[1900:], y[1900:]
        scaler, clf, scale = _fit_overconfident_base(X_tr, y_tr, seed, logit_scale=2.2)
        # Class-dependent logit bias & scaling common in long-tail classifiers
        class_scales = np.array([1.45, 1.15, 0.95, 0.72, 0.58])
        class_bias = np.array([0.85, 0.35, 0.0, -0.55, -0.90])
        l_cal = _predict_logits(scaler, clf, X_cal, scale) * class_scales + class_bias
        l_te = _predict_logits(scaler, clf, X_te, scale) * class_scales + class_bias
        return RegimeSplit(regime, seed, 5, X_cal, l_cal, y_cal, X_te, l_te, y_te)

    if regime == "heteroscedastic":
        X, y = make_classification(
            n_samples=2600,
            n_features=18,
            n_informative=10,
            n_redundant=4,
            n_classes=5,
            n_clusters_per_class=1,
            class_sep=1.25,
            random_state=seed + 53,
        )
        X_tr, y_tr = X[:1000], y[:1000]
        X_cal, y_cal = X[1000:1600].copy(), y[1000:1600].copy()
        X_te, y_te = X[1600:].copy(), y[1600:].copy()

        # First 2 features determine local noise level: high |x0| => noisy & overconfident
        def _corrupt_and_scale(Xin: np.ndarray, yin: np.ndarray, clf_pair: tuple[StandardScaler, LogisticRegression, float]) -> np.ndarray:
            sc, cl, sc_val = clf_pair
            Xs = sc.transform(Xin)
            difficulty = np.clip(np.abs(Xs[:, 0]) + 0.5 * np.abs(Xs[:, 1]), 0.2, 4.0)
            noisy_X = Xin + rng.normal(0.0, 1.0, size=Xin.shape) * (0.35 * difficulty[:, None])
            # Overconfidence increases paradoxically with difficulty
            return _predict_logits(sc, cl, noisy_X, sc_val) * (0.65 + 0.85 * difficulty[:, None])

        pair = _fit_overconfident_base(X_tr, y_tr, seed, logit_scale=1.9)
        l_cal = _corrupt_and_scale(X_cal, y_cal, pair)
        l_te = _corrupt_and_scale(X_te, y_te, pair)
        return RegimeSplit(regime, seed, 5, X_cal, l_cal, y_cal, X_te, l_te, y_te)

    if regime == "label_noise":
        X, y = make_classification(
            n_samples=2600,
            n_features=20,
            n_informative=12,
            n_redundant=4,
            n_classes=5,
            n_clusters_per_class=1,
            class_sep=1.2,
            random_state=seed + 71,
        )
        X_tr, y_tr = X[:1000], y[:1000].copy()
        # Asymmetric label noise during base classifier training (classes 0<->1, 2<->3)
        flip_mask = rng.random(len(y_tr)) < 0.22
        y_tr_noisy = y_tr.copy()
        for i in np.where(flip_mask)[0]:
            if y_tr[i] in (0, 1):
                y_tr_noisy[i] = 1 - y_tr[i]
            elif y_tr[i] in (2, 3):
                y_tr_noisy[i] = 5 - y_tr[i]
        X_cal, y_cal = X[1000:1600], y[1000:1600]
        X_te, y_te = X[1600:], y[1600:]
        scaler, clf, scale = _fit_overconfident_base(X_tr, y_tr_noisy, seed, logit_scale=2.6)
        class_skew = np.array([1.3, 1.3, 1.25, 1.25, 0.75])
        l_cal = _predict_logits(scaler, clf, X_cal, scale) * class_skew
        l_te = _predict_logits(scaler, clf, X_te, scale) * class_skew
        return RegimeSplit(regime, seed, 5, X_cal, l_cal, y_cal, X_te, l_te, y_te)

    if regime == "digits_shift":
        digits = load_digits()
        X_all = digits.data.astype(np.float64)
        y_all = digits.target.astype(int)
        perm = rng.permutation(len(X_all))
        X_all, y_all = X_all[perm], y_all[perm]
        X_tr, y_tr = X_all[:700], y_all[:700]
        X_cal, y_cal = X_all[700:1150].copy(), y_all[700:1150].copy()
        X_te, y_te = X_all[1150:].copy(), y_all[1150:].copy()

        scaler, clf, scale = _fit_overconfident_base(X_tr, y_tr, seed, logit_scale=2.8)
        X_cal_noisy = X_cal + rng.normal(0.0, 1.2, size=X_cal.shape)
        X_te_noisy = X_te + rng.normal(0.0, 2.2, size=X_te.shape)
        l_cal = _predict_logits(scaler, clf, X_cal_noisy, scale)
        l_te = _predict_logits(scaler, clf, X_te_noisy, scale)
        return RegimeSplit(regime, seed, 10, X_cal_noisy, l_cal, y_cal, X_te_noisy, l_te, y_te)

    raise ValueError(f"Unknown regime: {regime}")
