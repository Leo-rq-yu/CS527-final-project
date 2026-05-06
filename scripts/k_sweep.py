"""Re-evaluate adaptive threshold across a sweep of k values + floors.

Reads existing self_drifts implicit in thresholds.json (mean, stdev per task),
re-derives tau under each (k, floor), and re-runs evaluate(). No embedder calls.
"""
from __future__ import annotations
import json
from pathlib import Path

from agentdrift.threshold import evaluate


def main() -> None:
    th = json.loads(Path("thresholds.json").read_text(encoding="utf-8"))
    res = json.loads(Path("results.json").read_text(encoding="utf-8"))
    pairs = res["pairs"]

    # Reconstruct per-task (mean, stdev) from thresholds.json
    base = {tid: (v["mean"], v["stdev"]) for tid, v in th["thresholds"].items()}

    ks = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    floors = [0.0, 0.05, 0.10]

    print(f"{'k':>4s}  {'floor':>5s}  {'recall':>7s}  {'fp_rate':>8s}  {'precision':>10s}  reg=A/T  nui=A/T")
    rows = []
    for k in ks:
        for floor in floors:
            thresholds = {
                tid: {
                    "mean": m,
                    "stdev": s,
                    "tau": max(floor, m + k * s),
                    "n": 3,
                }
                for tid, (m, s) in base.items()
            }
            ev = evaluate(pairs, thresholds, fixed_taus=[])
            adaptive = ev["strategies"][0]
            rows.append(
                {
                    "k": k,
                    "floor": floor,
                    **{x: adaptive[x] for x in (
                        "regression_recall",
                        "nuisance_fp_rate",
                        "precision",
                        "n_regression_alerts",
                        "n_regression_pairs",
                        "n_nuisance_alerts",
                        "n_nuisance_pairs",
                    )},
                }
            )
            print(
                f"{k:>4.1f}  {floor:>5.2f}  "
                f"{adaptive['regression_recall']:>7.3f}  "
                f"{adaptive['nuisance_fp_rate']:>8.3f}  "
                f"{adaptive['precision']:>10.3f}  "
                f"{adaptive['n_regression_alerts']}/{adaptive['n_regression_pairs']}  "
                f"{adaptive['n_nuisance_alerts']}/{adaptive['n_nuisance_pairs']}"
            )

    # Append fixed comparison for context
    print()
    print("--- fixed taus on same pairs ---")
    ev = evaluate(pairs, {}, fixed_taus=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40], fallback_tau=0.10)
    for s in ev["strategies"][1:]:
        print(
            f"{s['strategy']:14s}  recall={s['regression_recall']:.3f}  "
            f"fp={s['nuisance_fp_rate']:.3f}  prec={s['precision']:.3f}"
        )

    Path("k_sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print()
    print("wrote k_sweep.json")


if __name__ == "__main__":
    main()
