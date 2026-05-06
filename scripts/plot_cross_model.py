"""Cross-model comparison: gpt-4o-mini grid vs gpt-5 grid.

Three panels:
  1. Per-config mean drift (gpt-4o-mini vs gpt-5)
  2. Per-config drift AUC at predicting auto-label R (gpt-4o-mini vs gpt-5)
  3. Drift distributions for swap_tool_descriptions only — the headline finding
     (drift was blind to it on gpt-4o-mini, AUC 0.557; visible on gpt-5, AUC 0.805)

Usage:
  PYTHONPATH=. python scripts/plot_cross_model.py
"""
from __future__ import annotations
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CONFIGS = ["drop_be_concise", "swap_tool_descriptions", "reorder_examples", "model_swap"]
SHORT = {
    "drop_be_concise": "drop\nconcise",
    "swap_tool_descriptions": "swap\ntools",
    "reorder_examples": "reorder\nexamples",
    "model_swap": "model\nswap",
}


def auc(scores, labels):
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


def _norm(x):
    return str(x).strip().lower() if x is not None else ""


def auto_label_R(p):
    """Same rule as scripts/auto_label.py: step_diff<3 AND same_answer -> A else R."""
    step_diff = abs(p["golden_steps"] - p["variant_steps"])
    same_answer = _norm(p["golden_answer"]) == _norm(p["variant_answer"])
    return 0 if (step_diff < 3 and same_answer) else 1


def per_config_stats(results):
    """Compute per-config drift stats and two AUCs:
      - auc_auto: vs auto-label R (within-grid signal)
      - auc_fail: vs variant_failure on golden_success subset (apples-to-apples cross-grid)
    """
    pairs = [p for p in results["pairs"] if p.get("variant_success") is not None]
    out = {}
    for cfg in CONFIGS:
        cfg_pairs = [p for p in pairs if p["configuration_id"] == cfg]
        drifts = [p["metrics"]["drift"] for p in cfg_pairs]
        auto_labels = [auto_label_R(p) for p in cfg_pairs]

        gp_pairs = [p for p in cfg_pairs if p.get("golden_success")]
        gp_drifts = [p["metrics"]["drift"] for p in gp_pairs]
        gp_fail = [0 if p["variant_success"] else 1 for p in gp_pairs]

        out[cfg] = {
            "n": len(cfg_pairs),
            "mean": statistics.mean(drifts) if drifts else 0.0,
            "stdev": statistics.stdev(drifts) if len(drifts) > 1 else 0.0,
            "auc_auto": auc(drifts, auto_labels),
            "n_gp": len(gp_pairs),
            "n_gp_fail": sum(gp_fail),
            "auc_fail": auc(gp_drifts, gp_fail),
            "drifts": drifts,
        }
    return out


def main():
    r_old = json.loads(Path("results.json").read_text(encoding="utf-8"))
    r_new = json.loads(Path("results_gpt5.json").read_text(encoding="utf-8"))

    s_old = per_config_stats(r_old)
    s_new = per_config_stats(r_new)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    bar_w = 0.36
    x = np.arange(len(CONFIGS))
    labels = [SHORT[c] for c in CONFIGS]

    # Panel 1: mean drift per config
    ax = axes[0]
    means_old = [s_old[c]["mean"] for c in CONFIGS]
    stds_old = [s_old[c]["stdev"] for c in CONFIGS]
    means_new = [s_new[c]["mean"] for c in CONFIGS]
    stds_new = [s_new[c]["stdev"] for c in CONFIGS]
    ax.bar(x - bar_w / 2, means_old, bar_w, yerr=stds_old, capsize=3,
           label="gpt-4o-mini", color="#7aa2c8")
    ax.bar(x + bar_w / 2, means_new, bar_w, yerr=stds_new, capsize=3,
           label="gpt-5-mini", color="#d97757")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean drift (± stdev)")
    ax.set_title("Mean drift by config")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: per-config AUC (drift -> variant_failure on golden_success subset)
    # This is the defensible cross-grid metric — same definition both sides.
    ax = axes[1]
    aucs_old = [s_old[c]["auc_fail"] for c in CONFIGS]
    aucs_new = [s_new[c]["auc_fail"] for c in CONFIGS]
    ax.bar(x - bar_w / 2, aucs_old, bar_w, label="gpt-4o-mini", color="#7aa2c8")
    ax.bar(x + bar_w / 2, aucs_new, bar_w, label="gpt-5-mini", color="#d97757")
    ax.axhline(0.5, ls="--", color="gray", lw=1, label="random")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("drift AUC vs variant_failure\n(golden_success subset)")
    ax.set_title("Drift's failure-prediction across model generations")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    # annotate the swap_tool jump (the headline cross-grid finding)
    cfg_idx = CONFIGS.index("swap_tool_descriptions")
    old_v = s_old["swap_tool_descriptions"]["auc_fail"]
    new_v = s_new["swap_tool_descriptions"]["auc_fail"]
    ax.annotate(f"{old_v:.2f}→{new_v:.2f}",
                xy=(cfg_idx, max(old_v, new_v) + 0.04),
                ha="center", fontsize=9, color="black",
                fontweight="bold")

    # Panel 3: swap_tool_descriptions drift histogram (the headline)
    ax = axes[2]
    drifts_old = s_old["swap_tool_descriptions"]["drifts"]
    drifts_new = s_new["swap_tool_descriptions"]["drifts"]
    bins = np.linspace(0, 1, 21)
    ax.hist(drifts_old, bins=bins, alpha=0.6, label=f"gpt-4o-mini (n={len(drifts_old)})",
            color="#7aa2c8", edgecolor="black", linewidth=0.4)
    ax.hist(drifts_new, bins=bins, alpha=0.6, label=f"gpt-5-mini (n={len(drifts_new)})",
            color="#d97757", edgecolor="black", linewidth=0.4)
    ax.axvline(statistics.mean(drifts_old), color="#3c5d7a", ls="--", lw=1)
    ax.axvline(statistics.mean(drifts_new), color="#a04a30", ls="--", lw=1)
    ax.set_xlabel("drift score")
    ax.set_ylabel("count")
    ax.set_title("swap_tool_descriptions: distribution shift")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = Path("plots/cross_model_v1.png")
    out_path.parent.mkdir(exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")

    print("\n=== Per-config summary ===")
    print(f"  {'config':25s}  {'auto_auc(old)':>14s}  {'auto_auc(new)':>14s}  "
          f"{'fail_auc(old)':>14s}  {'fail_auc(new)':>14s}  "
          f"{'n_gp(old)':>10s}  {'n_gp(new)':>10s}")
    for cfg in CONFIGS:
        print(f"  {cfg:25s}  {s_old[cfg]['auc_auto']:>14.3f}  {s_new[cfg]['auc_auto']:>14.3f}  "
              f"{s_old[cfg]['auc_fail']:>14.3f}  {s_new[cfg]['auc_fail']:>14.3f}  "
              f"{s_old[cfg]['n_gp']:>10d}  {s_new[cfg]['n_gp']:>10d}")


if __name__ == "__main__":
    main()
