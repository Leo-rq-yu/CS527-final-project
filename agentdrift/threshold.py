"""Adaptive threshold derived from per-task golden self-comparison variance.

Motivation:
- A fixed global tau gives the same alert rule to every task. But in our 10-task
  POC, golden-vs-golden self-drift varies hugely by task (some tasks are nearly
  deterministic, others have high web-search noise). A fixed tau either misses
  regressions on quiet tasks or false-alarms on noisy ones.
- The adaptive rule is per-task: for task t, alert when drift > mean_self(t) + k * stdev_self(t).
- This lets us distinguish "drift larger than this task's noise floor" from
  "drift larger than some arbitrary global cutoff."

The module is purely derivative: it reads existing traces (for golden self-drifts)
and an existing results.json (for variant pairs), computes the threshold and
applies it. Nothing in agent execution is touched.
"""
from __future__ import annotations
import itertools
import json
import statistics
from pathlib import Path
from typing import Any, Iterable

from .gateway import OpenAIEmbedder, get_client
from .score import drift
from .store import TraceStore


GOLDEN_CONFIG = "golden"

# Configurations whose drift we count as "real regression to catch."
PROMPT_REGRESSION_CONFIGS = {
    "drop_be_concise",
    "swap_tool_descriptions",
    "reorder_examples",
}

# Configurations whose drift we count as "should not fire" — they aren't
# semantic regressions, they're harmless model upgrades.
NUISANCE_CONFIGS = {"model_swap"}


def compute_golden_self_drifts(
    store: TraceStore,
    task_ids: Iterable[str],
    embedder: OpenAIEmbedder,
    *,
    alpha: float = 0.5,
) -> dict[str, list[float]]:
    """For each task, drift between every pair of golden repeats.

    Returns {task_id: [drift_value, ...]}. A task with k golden repeats produces
    k*(k-1)/2 drifts. Tasks with <2 repeats are skipped (no variance to estimate).
    """
    out: dict[str, list[float]] = {}
    for tid in task_ids:
        cfg_dir = store.root / tid / GOLDEN_CONFIG
        if not cfg_dir.exists():
            continue
        run_ids = sorted(p.stem for p in cfg_dir.glob("*.json"))
        if len(run_ids) < 2:
            continue
        traces = [store.get(tid, GOLDEN_CONFIG, r) for r in run_ids]
        ds: list[float] = []
        for a, b in itertools.combinations(traces, 2):
            d = drift(a, b, embedder, alpha=alpha)
            ds.append(d["drift"])
        out[tid] = ds
    return out


def compute_thresholds(
    self_drifts: dict[str, list[float]],
    *,
    k: float = 2.0,
    floor: float = 0.0,
) -> dict[str, dict[str, float]]:
    """tau_t = max(floor, mean(self_drift_t) + k * stdev(self_drift_t)).

    Returns {task_id: {"mean", "stdev", "tau"}}.
    """
    out: dict[str, dict[str, float]] = {}
    for tid, ds in self_drifts.items():
        m = statistics.mean(ds)
        s = statistics.pstdev(ds) if len(ds) > 1 else 0.0
        tau = max(floor, m + k * s)
        out[tid] = {"mean": m, "stdev": s, "tau": tau, "n": len(ds)}
    return out


def _alert(score: float, tau: float) -> bool:
    return score > tau


def evaluate(
    pairs: list[dict[str, Any]],
    thresholds: dict[str, dict[str, float]],
    *,
    fixed_taus: list[float] | None = None,
    fallback_tau: float = 0.10,
) -> dict[str, Any]:
    """Score every (variant_pair) with adaptive tau and a sweep of fixed taus.

    For each strategy we report:
      - regression_recall: fraction of PROMPT_REGRESSION_CONFIGS pairs that alert
      - nuisance_fp_rate: fraction of NUISANCE_CONFIGS pairs that alert
      - precision: regression_alerts / (regression_alerts + nuisance_alerts)
        treating nuisance alerts as false positives
    """
    if fixed_taus is None:
        fixed_taus = [0.10, 0.15, 0.20, 0.25, 0.30]

    def _score_strategy(name: str, tau_for: callable) -> dict[str, Any]:
        n_reg_total = 0
        n_reg_alert = 0
        n_nui_total = 0
        n_nui_alert = 0
        for p in pairs:
            cfg = p["configuration_id"]
            score = p["metrics"]["drift"]
            tau = tau_for(p)
            alerted = _alert(score, tau)
            if cfg in PROMPT_REGRESSION_CONFIGS:
                n_reg_total += 1
                n_reg_alert += int(alerted)
            elif cfg in NUISANCE_CONFIGS:
                n_nui_total += 1
                n_nui_alert += int(alerted)
        recall = n_reg_alert / n_reg_total if n_reg_total else 0.0
        fp_rate = n_nui_alert / n_nui_total if n_nui_total else 0.0
        precision_denom = n_reg_alert + n_nui_alert
        precision = n_reg_alert / precision_denom if precision_denom else 0.0
        return {
            "strategy": name,
            "regression_recall": recall,
            "nuisance_fp_rate": fp_rate,
            "precision": precision,
            "n_regression_pairs": n_reg_total,
            "n_regression_alerts": n_reg_alert,
            "n_nuisance_pairs": n_nui_total,
            "n_nuisance_alerts": n_nui_alert,
        }

    def _adaptive_tau(p: dict[str, Any]) -> float:
        return thresholds.get(p["task_id"], {}).get("tau", fallback_tau)

    results: list[dict[str, Any]] = [_score_strategy("adaptive", _adaptive_tau)]
    for tau in fixed_taus:
        results.append(_score_strategy(f"fixed_{tau:.2f}", lambda _p, t=tau: t))
    return {"strategies": results}


def main(
    results_path: str = "results.json",
    store_path: str = "./traces",
    out_path: str = "thresholds.json",
    k: float = 2.0,
    alpha: float = 0.5,
    fallback_tau: float = 0.10,
) -> None:
    res = json.loads(Path(results_path).read_text(encoding="utf-8"))
    pairs = res["pairs"]

    task_ids = sorted({p["task_id"] for p in pairs})
    embedder = OpenAIEmbedder(get_client())
    store = TraceStore(store_path)

    self_drifts = compute_golden_self_drifts(store, task_ids, embedder, alpha=alpha)
    thresholds = compute_thresholds(self_drifts, k=k)
    eval_out = evaluate(pairs, thresholds, fallback_tau=fallback_tau)

    out = {
        "k": k,
        "alpha": alpha,
        "fallback_tau": fallback_tau,
        "n_tasks": len(task_ids),
        "n_tasks_with_self_drift": len(thresholds),
        "thresholds": thresholds,
        "evaluation": eval_out,
    }
    Path(out_path).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}: thresholds for {len(thresholds)}/{len(task_ids)} tasks")
    print()
    print(f"{'strategy':14s}  {'recall':>7s}  {'fp_rate':>8s}  {'precision':>10s}  reg=A/T  nui=A/T")
    for s in eval_out["strategies"]:
        print(
            f"{s['strategy']:14s}  {s['regression_recall']:>7.3f}  "
            f"{s['nuisance_fp_rate']:>8.3f}  {s['precision']:>10.3f}  "
            f"{s['n_regression_alerts']}/{s['n_regression_pairs']}  "
            f"{s['n_nuisance_alerts']}/{s['n_nuisance_pairs']}"
        )


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
