"""Print a tidy summary of results.json: per-config means for drift + baselines.

Usage: python scripts/summarize_results.py [results.json]
"""
from __future__ import annotations
import json
import sys
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else "results.json"
r = json.load(open(path, encoding="utf-8"))

print(f"n_pairs: {r['n_pairs']}  embedder: {r['embedder']}  alpha: {r['alpha']}")
print()

cols = ["drift", "d_action", "d_thought", "naive_final_match", "rouge_l_thoughts", "bleu_actions"]
header = f"{'config':25s}  " + "  ".join(f"{c:>17s}" for c in cols)
print(header)
print("-" * len(header))
for cfg, m in r["aggregate"].items():
    cells = [f"{m[k]['mean']:.3f}+-{m[k]['stdev']:.3f}" for k in cols]
    print(f"{cfg:25s}  " + "  ".join(f"{c:>17s}" for c in cells))

print()
print("--- per-task drift (mean across 3 repeats vs golden), by config ---")
by_task: dict[str, dict[str, list[float]]] = {}
levels: dict[str, str] = {}
for p in r["pairs"]:
    t = p["task_id"][:8]
    levels[t] = p.get("level", "?")
    by_task.setdefault(t, {}).setdefault(p["configuration_id"], []).append(p["metrics"]["drift"])

cfgs = ["drop_be_concise", "swap_tool_descriptions", "reorder_examples", "model_swap"]
print(f"{'task':10s} L  " + "  ".join(f"{c:>22s}" for c in cfgs))
for t, by_cfg in by_task.items():
    cells = []
    for c in cfgs:
        vs = by_cfg.get(c, [])
        if vs:
            cells.append(f"{sum(vs) / len(vs):.3f}")
        else:
            cells.append("-")
    print(f"{t:10s} {levels[t]}  " + "  ".join(f"{c:>22s}" for c in cells))

print()
print("--- success/fail breakdown ---")
ok = sum(1 for p in r["pairs"] if p["variant_success"])
total_with_gt = sum(1 for p in r["pairs"] if p["variant_success"] is not None)
print(f"variant runs scored as correct: {ok}/{total_with_gt}")
err_count = Counter(
    p["configuration_id"] for p in r["pairs"] if p.get("variant_error")
)
print(f"runs with errors by config: {dict(err_count)}")
