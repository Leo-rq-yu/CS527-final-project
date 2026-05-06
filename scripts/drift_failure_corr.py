"""Drift-to-failure correlation: does high drift predict regression?

Strategy:
- "Regression-relevant" subset: pairs where golden succeeded. There the question
  "did the variant break something" is well-posed.
- For each candidate signal (drift, d_action, d_thought, baselines), compute:
    * AUC at predicting variant_failure (1 = variant failed, 0 = variant succeeded)
    * point-biserial correlation
    * mean signal value in failures vs successes (effect size)
- Run the same analysis on the full set (any variant_success not None) for context.
"""
from __future__ import annotations
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np


SIGNALS = [
    "drift",
    "d_action",
    "d_thought",
    "naive_final_match",
    "rouge_l_thoughts",
    "bleu_actions",
]


def auc(scores: list[float], labels: list[int]) -> float:
    """ROC-AUC: P(score(positive) > score(negative)). 0.5 = random."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p > n: wins += 1
            elif p == n: ties += 1
    return (wins + 0.5 * ties) / (n_pos * n_neg)


def point_biserial(scores: list[float], labels: list[int]) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    if s.std() == 0 or y.std() == 0: return float("nan")
    return float(np.corrcoef(s, y)[0, 1])


def cohens_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2: return float("nan")
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    pooled = np.sqrt(((a_arr.std(ddof=1) ** 2) + (b_arr.std(ddof=1) ** 2)) / 2)
    if pooled == 0: return float("nan")
    return float((a_arr.mean() - b_arr.mean()) / pooled)


def report(pairs: list[dict], label: str) -> None:
    print(f"\n=== {label} ===")
    n = len(pairs)
    n_fail = sum(1 for p in pairs if not p["variant_success"])
    print(f"n_pairs = {n}, variant_failures = {n_fail} ({100*n_fail/n:.1f}%)")
    if n_fail == 0 or n_fail == n:
        print("  (no variance in outcome — skipping)")
        return

    labels = [int(not p["variant_success"]) for p in pairs]

    print(f"\n  {'signal':25s}  {'AUC':>6s}  {'r_pb':>6s}  {'cohens_d':>9s}  {'mean_fail':>10s}  {'mean_succ':>10s}")
    rows = []
    for sig in SIGNALS:
        # For naive_final_match higher = good (match), so failing pairs would have LOWER value.
        # We flip its sign so all signals point the same direction (high = bad).
        scores_raw = [p["metrics"][sig] for p in pairs]
        scores = [-s for s in scores_raw] if sig == "naive_final_match" else scores_raw
        a = auc(scores, labels)
        r = point_biserial(scores, labels)
        fails = [s for s, y in zip(scores_raw, labels) if y == 1]
        succs = [s for s, y in zip(scores_raw, labels) if y == 0]
        d = cohens_d(fails, succs)
        rows.append({"signal": sig, "auc": a, "r_pb": r, "cohens_d": d, "mean_fail": statistics.mean(fails), "mean_succ": statistics.mean(succs)})
        print(f"  {sig:25s}  {a:>6.3f}  {r:>+6.3f}  {d:>+9.3f}  {statistics.mean(fails):>10.3f}  {statistics.mean(succs):>10.3f}")
    return rows


def main() -> None:
    r = json.loads(Path("results.json").read_text(encoding="utf-8"))
    pairs = [p for p in r["pairs"] if p.get("variant_success") is not None]
    print(f"loaded {len(pairs)} pairs with variant_success defined")

    # Subset A: golden-passed pairs only — the proper "regression" subset.
    golden_passed = [p for p in pairs if p.get("golden_success")]
    rows_a = report(golden_passed, "Regression-relevant subset (golden_success=True)")

    # Subset B: full set — any pair, asks "does drift predict variant failure overall?"
    rows_b = report(pairs, "Full set (any variant_success)")

    # Subset C: per-config — does drift predict failure separately within each config?
    print("\n=== Per-config AUC (signal=drift, label=variant_failure, golden_passed only) ===")
    by_cfg: dict[str, list[dict]] = {}
    for p in golden_passed:
        by_cfg.setdefault(p["configuration_id"], []).append(p)
    print(f"  {'config':25s}  {'n':>4s}  {'fails':>5s}  {'AUC':>6s}")
    for cfg, ps in sorted(by_cfg.items()):
        labels = [int(not p["variant_success"]) for p in ps]
        scores = [p["metrics"]["drift"] for p in ps]
        a = auc(scores, labels)
        n_fail = sum(labels)
        print(f"  {cfg:25s}  {len(ps):>4d}  {n_fail:>5d}  {a:>6.3f}")

    # Save
    out = {
        "n_pairs_total": len(pairs),
        "n_golden_passed": len(golden_passed),
        "regression_subset_signals": rows_a,
        "full_set_signals": rows_b,
    }
    Path("drift_failure_corr.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote drift_failure_corr.json")


if __name__ == "__main__":
    main()
