"""Auto-label every pair in results.json using a simple heuristic.

Rule (per user spec):
  if |golden_steps - variant_steps| < 3 AND normalized(golden_answer) == normalized(variant_answer):
      label = "A" (acceptable)
  else:
      label = "R" (regression)

Output: labels.json in the same schema label_pairs.py uses, so
scripts/analyze_labels.py picks it up unchanged.

Usage:
  PYTHONPATH=. python scripts/auto_label.py [--out labels.json] [--step-diff 3]
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def _norm(x) -> str:
    return str(x).strip().lower() if x is not None else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.json")
    ap.add_argument("--out", default="labels.json")
    ap.add_argument(
        "--step-diff",
        type=int,
        default=3,
        help="strict-less-than threshold for step_diff (default 3)",
    )
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    pairs = [p for p in res["pairs"] if p.get("variant_success") is not None]

    sample: list[dict] = []
    labels: dict[str, dict] = {}
    counts: Counter = Counter()

    for p in pairs:
        pid = f"{p['task_id']}|{p['configuration_id']}|{p['run_id']}"
        step_diff = abs(p["golden_steps"] - p["variant_steps"])
        same_answer = _norm(p["golden_answer"]) == _norm(p["variant_answer"])
        if step_diff < args.step_diff and same_answer:
            lab = "A"
        else:
            lab = "R"

        sample.append(p)
        labels[pid] = {
            "label": lab,
            "ts": datetime.now().isoformat(timespec="seconds"),
            "auto": True,
            "step_diff": step_diff,
            "same_answer": same_answer,
        }
        counts[lab] += 1

    state = {
        "sample": sample,
        "labels": labels,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "auto_labeled": True,
        "rule": f"step_diff<{args.step_diff} AND same_answer -> A else R",
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"auto-labeled {len(labels)} pairs -> {out_path}")
    print(f"  rule: step_diff < {args.step_diff} AND same_answer -> A else R")
    print(f"  distribution: {dict(counts)}")
    print(f"  A rate: {counts['A'] / len(labels):.2%}")

    by_cfg: dict[str, Counter] = {}
    for p in sample:
        cfg = p["configuration_id"]
        pid = f"{p['task_id']}|{p['configuration_id']}|{p['run_id']}"
        by_cfg.setdefault(cfg, Counter())[labels[pid]["label"]] += 1
    print()
    print(f"  per-config breakdown:")
    for cfg, c in sorted(by_cfg.items()):
        n = sum(c.values())
        print(f"    {cfg:25s}  A={c['A']:3d}  R={c['R']:3d}  ({c['A']/n:.2%} acceptable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
