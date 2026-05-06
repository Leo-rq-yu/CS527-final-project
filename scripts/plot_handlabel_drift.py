"""F3: Drift score distribution on hand-labelled set, R vs A overlay.
F4: Per-config drift distributions (Grid B, all 600 pairs as box plots).

Two figures, one script.

Usage:
  PYTHONPATH=. python scripts/plot_handlabel_drift.py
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


def _build_pair_id(p):
    return f"{p['task_id']}|{p['configuration_id']}|{p['run_id']}"


def main():
    labels = json.loads(Path("labels_human.json").read_text(encoding="utf-8"))
    res = json.loads(Path("results_gpt5.json").read_text(encoding="utf-8"))
    metrics_by_id = {_build_pair_id(p): p for p in res["pairs"]}

    rows = []
    for sample in labels["sample"]:
        pid = _build_pair_id(sample)
        if pid not in labels["labels"] or pid not in metrics_by_id:
            continue
        rows.append({
            "label": labels["labels"][pid]["label"],
            "drift": metrics_by_id[pid]["metrics"]["drift"],
            "configuration_id": sample["configuration_id"],
        })

    drift_R = [r["drift"] for r in rows if r["label"] == "R"]
    drift_A = [r["drift"] for r in rows if r["label"] == "A"]
    drift_U = [r["drift"] for r in rows if r["label"] == "U"]
    print(f"hand-labelled: R={len(drift_R)} A={len(drift_A)} U={len(drift_U)}")
    print(f"  mean(R)={statistics.mean(drift_R):.3f}  mean(A)={statistics.mean(drift_A):.3f}")

    # F3: Histogram with R/A overlay + medians
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = np.linspace(0, max(max(drift_R, default=0), max(drift_A, default=0)) * 1.05, 18)
    ax.hist(drift_A, bins=bins, alpha=0.65, label=f"Acceptable (A, n={len(drift_A)})",
            color="#4f9e74", edgecolor="black", linewidth=0.4)
    ax.hist(drift_R, bins=bins, alpha=0.65, label=f"Regression (R, n={len(drift_R)})",
            color="#c75a5a", edgecolor="black", linewidth=0.4)
    if drift_A:
        ax.axvline(statistics.median(drift_A), color="#2e6b4a", ls="--", lw=1.5,
                   label=f"median A = {statistics.median(drift_A):.3f}")
    if drift_R:
        ax.axvline(statistics.median(drift_R), color="#8a3a3a", ls="--", lw=1.5,
                   label=f"median R = {statistics.median(drift_R):.3f}")
    ax.set_xlabel("drift score $\\Delta$")
    ax.set_ylabel("count")
    ax.set_title(f"Hand-labelled drift distribution (Grid B, $n$={len(drift_R) + len(drift_A)} decided)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = Path("plots/handlabel_drift_v1.png")
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")
    plt.close()

    # F4: Per-config drift box plot (full 600-pair Grid B)
    pairs = [p for p in res["pairs"] if p.get("variant_success") is not None]
    by_cfg = {cfg: [] for cfg in CONFIGS}
    for p in pairs:
        if p["configuration_id"] in by_cfg:
            by_cfg[p["configuration_id"]].append(p["metrics"]["drift"])

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    data = [by_cfg[cfg] for cfg in CONFIGS]
    bp = ax.boxplot(data, labels=[SHORT[c] for c in CONFIGS], patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5),
                    boxprops=dict(linewidth=0.6),
                    whiskerprops=dict(linewidth=0.6),
                    capprops=dict(linewidth=0.6),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="gray", alpha=0.5))
    palette = ["#7aa2c8", "#d97757", "#9c8db5", "#c8a14b"]
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    # overlay golden self-drift (mean ~0.06 typically) as a reference line
    ax.set_ylabel("drift score $\\Delta$")
    ax.set_title(f"Per-configuration drift distribution (Grid B, $n$=150 each)")
    ax.grid(axis="y", alpha=0.3)
    # annotate median
    for i, cfg in enumerate(CONFIGS):
        m = statistics.median(by_cfg[cfg])
        ax.text(i + 1, m + 0.02, f"{m:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    out = Path("plots/perconfig_drift_v1.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")
    plt.close()


if __name__ == "__main__":
    main()
