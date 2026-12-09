"""SOTA Baseline: Global Temperature Scaling (Guo et al., ICML 2017)."""

from __future__ import annotations

import argparse
import json
import numpy as np
from scipy.optimize import minimize

from dataset import FULL_REGIMES, SUBSET_REGIMES, load_regime
from evaluate import evaluate_predictions, softmax


class GlobalTemperatureScaling:
    """Standard single-scalar Temperature Scaling fitted on calibration NLL."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, X_cal: np.ndarray, logits_cal: np.ndarray, y_cal: np.ndarray) -> "GlobalTemperatureScaling":
        def nll_loss(log_t: np.ndarray) -> float:
            clamped = float(np.clip(log_t[0], -3.0, 4.0))
            t = float(np.exp(clamped))
            probs = softmax(logits_cal / t)
            clipped = np.clip(probs[np.arange(len(y_cal)), y_cal], 1e-12, 1.0)
            return float(-np.mean(np.log(clipped)))

        res = minimize(nll_loss, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-3.0, 4.0)])
        self.temperature = float(np.clip(np.exp(float(np.clip(res.x[0], -3.0, 4.0))), 0.05, 50.0))
        return self

    def predict_proba(self, X: np.ndarray, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.temperature)


def run_benchmark(mode: str = "subset", seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    regimes = SUBSET_REGIMES if mode == "subset" else FULL_REGIMES
    per_regime: dict[str, dict[str, float]] = {}

    for regime in regimes:
        seed_metrics = []
        for seed in seeds:
            split = load_regime(regime, seed=seed)
            cal = GlobalTemperatureScaling().fit(split.X_cal, split.logits_cal, split.y_cal)
            probs = cal.predict_proba(split.X_test, split.logits_test)
            seed_metrics.append(evaluate_predictions(probs, split.y_test))
        per_regime[regime] = {
            k: round(float(np.mean([m[k] for m in seed_metrics])), 6)
            for k in seed_metrics[0].keys()
        }

    avg = {
        k: round(float(np.mean([per_regime[r][k] for r in regimes])), 6)
        for k in next(iter(per_regime.values())).keys()
    }
    return {"method": "GlobalTemperatureScaling", "mode": mode, "seeds": list(seeds), "per_regime": per_regime, "average": avg}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["subset", "full"], default="subset")
    args = parser.parse_args()
    out = run_benchmark(mode=args.mode)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
