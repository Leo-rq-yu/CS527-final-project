"""Analyze hand labels against drift scores and baselines.

Computes:
  - Distribution of labels
  - Drift AUC at predicting "regression" label
  - Comparison: drift vs baselines (rouge_l, bleu, d_action, d_thought) on the SAME labeled subset
  - Per-config breakdown
  - Agreement between hand labels and variant_success-based labels (does drift align better with hand labels or with binary success?)

Usage:
  PYTHONPATH=. python scripts/analyze_labels.py [--labels labels.json] [--results results.json]
"""
from __future__ import annotations
import argparse
import json
import statistics
from pathlib import Path

import numpy as np


def auc(scores: list[float], labels: list[int]) -> float:
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                ties += 1
    return (wins + 0.5 * ties) / (n_pos * n_neg)


def cohens_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    aa, bb = np.asarray(a), np.asarray(b)
    pooled = np.sqrt(((aa.std(ddof=1) ** 2) + (bb.std(ddof=1) ** 2)) / 2)
    if pooled == 0:
        return float("nan")
    return float((aa.mean() - bb.mean()) / pooled)


def _build_pair_id(p: dict) -> str:
    return f"{p['task_id']}|{p['configuration_id']}|{p['run_id']}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--results", default="results.json")
    args = ap.parse_args()

    state = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    labels = state["labels"]
    sample = state["sample"]
    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    metrics_by_id = {_build_pair_id(p): p for p in res["pairs"]}

    print(f"loaded {len(labels)}/{len(sample)} labeled pairs")

    counts: dict[str, int] = {}
    for v in labels.values():
        counts[v["label"]] = counts.get(v["label"], 0) + 1
    print(f"label distribution: {counts}")

    # Build labeled pair list with metrics
    rows = []
    for sample_pair in sample:
        pid = _build_pair_id(sample_pair)
        if pid not in labels:
            continue
        if pid not in metrics_by_id:
            continue
        rows.append({
            "pair_id": pid,
            "configuration_id": sample_pair["configuration_id"],
            "label": labels[pid]["label"],
            "metrics": metrics_by_id[pid]["metrics"],
            "variant_success": metrics_by_id[pid]["variant_success"],
        })

    # Binary task: regression vs not (treat U as not-regression for AUC; report separately)
    decided = [r for r in rows if r["label"] in ("R", "A")]
    print(f"\ndecided (R or A) labels: {len(decided)}")

    if not decided:
        print("No R/A labels yet — finish labeling more pairs and re-run.")
        return 0

    y = [1 if r["label"] == "R" else 0 for r in decided]
    n_R = sum(y)
    n_A = len(y) - n_R
    print(f"  R={n_R}, A={n_A}, base rate(R)={n_R/len(y):.2%}")

    print(f"\n=== Signal AUC at predicting R label ===")
    signals = ["drift", "d_action", "d_thought", "rouge_l_thoughts", "bleu_actions"]
    print(f"  {'signal':25s}  {'AUC':>6s}  {'cohens_d':>9s}  {'mean(R)':>8s}  {'mean(A)':>8s}")
    for sig in signals:
        scores = [r["metrics"][sig] for r in decided]
        a = auc(scores, y)
        rs = [s for s, yi in zip(scores, y) if yi == 1]
        as_ = [s for s, yi in zip(scores, y) if yi == 0]
        d = cohens_d(rs, as_)
        m_r = statistics.mean(rs) if rs else 0.0
        m_a = statistics.mean(as_) if as_ else 0.0
        print(f"  {sig:25s}  {a:>6.3f}  {d:>+9.3f}  {m_r:>8.3f}  {m_a:>8.3f}")

    print(f"\n=== Per-config R rate ===")
    by_cfg: dict[str, list[dict]] = {}
    for r in decided:
        by_cfg.setdefault(r["configuration_id"], []).append(r)
    for cfg, rs in sorted(by_cfg.items()):
        n = len(rs)
        n_R = sum(1 for r in rs if r["label"] == "R")
        ds = [r["metrics"]["drift"] for r in rs]
        ys = [1 if r["label"] == "R" else 0 for r in rs]
        a = auc(ds, ys)
        print(f"  {cfg:25s}  n={n:>2d}  R rate={n_R/n:.2%}  drift AUC={a:.3f}")

    # Agreement of drift-based judgement with hand label vs variant_success-based
    print(f"\n=== Does drift agree more with hand labels or with variant_success? ===")
    # Use median drift as a single threshold for illustration
    drifts = [r["metrics"]["drift"] for r in decided]
    if len(drifts) >= 2:
        thr = statistics.median(drifts)
        drift_says_R = [int(r["metrics"]["drift"] > thr) for r in decided]
        human_R = [int(r["label"] == "R") for r in decided]
        success_says_R = [int(not r["variant_success"]) for r in decided]

        def _agree(a, b):
            return sum(1 for x, y in zip(a, b) if x == y) / len(a)

        print(f"  drift(>median) vs hand R label    : {_agree(drift_says_R, human_R):.2%}")
        print(f"  drift(>median) vs variant_failure : {_agree(drift_says_R, success_says_R):.2%}")
        print(f"  hand R label vs variant_failure   : {_agree(human_R, success_says_R):.2%}")

    out_path = Path("labels_analysis.json")
    out_path.write_text(json.dumps({
        "n_labeled": len(labels),
        "label_counts": counts,
        "n_decided": len(decided),
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
