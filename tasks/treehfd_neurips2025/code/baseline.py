"""Baseline runner for unmodified official NeurIPS 2025 TreeHFD (`treehfd.XGBTreeHFD`)."""

from __future__ import annotations

import argparse
import json
import time
import numpy as np

from dataset import FULL_REGIMES, SUBSET_REGIMES, load_regime
from evaluate import evaluate_decomposition
from treehfd import XGBTreeHFD


def run_benchmark(mode: str = "subset", seeds: tuple[int, ...] = (0, 1)) -> dict:
    regimes = SUBSET_REGIMES if mode == "subset" else FULL_REGIMES
    per_regime: dict[str, dict[str, float]] = {}

    for regime in regimes:
        seed_metrics: list[dict[str, float]] = []
        for seed in seeds:
            split = load_regime(regime, seed)
            t0 = time.perf_counter()
            model = XGBTreeHFD(split.xgb_model)
            model.fit(split.X_train, interaction_order=2)
            fit_sec = time.perf_counter() - t0
            y_main, y_order2 = model.predict(split.X_test)
            metrics = evaluate_decomposition(
                eta0=float(np.asarray(model.eta0).item()),
                y_main=y_main,
                y_order2=y_order2,
                interaction_list=model.interaction_list,
                X_test=split.X_test,
                y_test=split.y_test,
                xgb_pred_test=split.xgb_pred_test,
                fit_time_sec=fit_sec,
            )
            seed_metrics.append(metrics)
        per_regime[regime] = {
            k: round(float(np.mean([m[k] for m in seed_metrics])), 6)
            for k in seed_metrics[0].keys()
        }

    avg = {
        k: round(float(np.mean([per_regime[r][k] for r in regimes])), 6)
        for k in next(iter(per_regime.values())).keys()
    }
    return {"method": "TreeHFD (Bénard, NeurIPS 2025)", "mode": mode, "per_regime": per_regime, "average": avg}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["subset", "full"], default="subset")
    args = parser.parse_args()
    res = run_benchmark(mode=args.mode)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
