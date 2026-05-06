"""Plot drift distributions split by variant success/failure (golden-passed subset)
plus a per-config AUC bar chart."""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    r = json.loads(Path("results.json").read_text(encoding="utf-8"))
    pairs = [p for p in r["pairs"] if p.get("variant_success") is not None and p.get("golden_success")]

    fail_drift = [p["metrics"]["drift"] for p in pairs if not p["variant_success"]]
    succ_drift = [p["metrics"]["drift"] for p in pairs if p["variant_success"]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    ax.hist(succ_drift, bins=bins, alpha=0.6, color="C2", label=f"variant succeeded (n={len(succ_drift)})", edgecolor="black")
    ax.hist(fail_drift, bins=bins, alpha=0.6, color="C3", label=f"variant failed (n={len(fail_drift)})", edgecolor="black")
    ax.axvline(np.mean(succ_drift), color="C2", linestyle="--", linewidth=2)
    ax.axvline(np.mean(fail_drift), color="C3", linestyle="--", linewidth=2)
    ax.set_xlabel("Drift score")
    ax.set_ylabel("Number of pairs")
    ax.set_title(f"Drift conditional on variant outcome\n(golden-passed subset, AUC=0.661, Cohen's d=+0.57)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    by_cfg: dict[str, list[dict]] = {}
    for p in pairs:
        by_cfg.setdefault(p["configuration_id"], []).append(p)

    def auc(scores, labels):
        n_pos = sum(labels); n_neg = len(labels) - n_pos
        if n_pos == 0 or n_neg == 0: return float("nan")
        pos = [s for s, y in zip(scores, labels) if y == 1]
        neg = [s for s, y in zip(scores, labels) if y == 0]
        wins = ties = 0
        for p_ in pos:
            for n in neg:
                if p_ > n: wins += 1
                elif p_ == n: ties += 1
        return (wins + 0.5 * ties) / (n_pos * n_neg)

    cfgs_order = ["drop_be_concise", "reorder_examples", "swap_tool_descriptions", "model_swap"]
    aucs, ns = [], []
    for cfg in cfgs_order:
        ps = by_cfg.get(cfg, [])
        if not ps:
            aucs.append(float("nan")); ns.append(0); continue
        labels = [int(not p["variant_success"]) for p in ps]
        scores = [p["metrics"]["drift"] for p in ps]
        aucs.append(auc(scores, labels))
        ns.append(len(ps))

    colors = ["C0" if cfg != "model_swap" else "C1" for cfg in cfgs_order]
    bars = ax.bar(range(len(cfgs_order)), aucs, color=colors, edgecolor="black")
    for i, (a, n) in enumerate(zip(aucs, ns)):
        ax.text(i, a + 0.02, f"AUC={a:.2f}\nn={n}", ha="center", fontsize=10)
    ax.axhline(0.5, color="gray", linestyle=":", label="random (AUC=0.5)")
    ax.set_xticks(range(len(cfgs_order)))
    ax.set_xticklabels([c.replace("_", "\n") for c in cfgs_order], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC: drift -> variant failure")
    ax.set_title("Per-config: how strongly drift predicts failure\n(blue = prompt regression, orange = nuisance)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out = Path("plots") / "drift_failure_v1.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
