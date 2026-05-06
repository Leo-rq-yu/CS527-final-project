"""Plot the adaptive vs fixed recall-FP frontier on the 50-task analysis."""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib.pyplot as plt

from agentdrift.threshold import evaluate


def main() -> None:
    th_data = json.loads(Path("thresholds.json").read_text(encoding="utf-8"))
    res = json.loads(Path("results.json").read_text(encoding="utf-8"))
    pairs = res["pairs"]
    base = {tid: (v["mean"], v["stdev"]) for tid, v in th_data["thresholds"].items()}

    ks = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    adaptive_pts = []
    for k in ks:
        thresholds = {
            tid: {"mean": m, "stdev": s, "tau": max(0.0, m + k * s), "n": 3}
            for tid, (m, s) in base.items()
        }
        ev = evaluate(pairs, thresholds, fixed_taus=[])
        a = ev["strategies"][0]
        adaptive_pts.append((a["nuisance_fp_rate"], a["regression_recall"], k))

    fixed_taus = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    ev = evaluate(pairs, {}, fixed_taus=fixed_taus, fallback_tau=0.10)
    fixed_pts = []
    for s in ev["strategies"][1:]:
        tau = float(s["strategy"].split("_")[1])
        fixed_pts.append((s["nuisance_fp_rate"], s["regression_recall"], tau))

    fig, ax = plt.subplots(figsize=(7, 5.5))

    fp_a = [p[0] for p in adaptive_pts]
    rc_a = [p[1] for p in adaptive_pts]
    ax.plot(fp_a, rc_a, "o-", color="C0", label="adaptive (k sweep)", linewidth=2, markersize=7)
    for fp, rc, k in adaptive_pts:
        ax.annotate(f"k={k}", (fp, rc), textcoords="offset points", xytext=(6, 6), fontsize=8, color="C0")

    fp_f = [p[0] for p in fixed_pts]
    rc_f = [p[1] for p in fixed_pts]
    ax.plot(fp_f, rc_f, "s--", color="C1", label="fixed (tau sweep)", linewidth=2, markersize=7)
    for fp, rc, tau in fixed_pts:
        ax.annotate(f"{tau:.2f}", (fp, rc), textcoords="offset points", xytext=(6, -10), fontsize=8, color="C1")

    ax.plot([0, 1], [0, 1], ":", color="gray", linewidth=1, label="random (recall = fp_rate)")

    ax.set_xlabel("Nuisance false-positive rate (model_swap pairs alerted)")
    ax.set_ylabel("Regression recall (prompt-regression pairs alerted)")
    ax.set_title("AgentDrift v1: recall vs nuisance FP\n50-task GAIA, 432 regression / 144 nuisance pairs")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    out = Path("plots") / "recall_fp_v1.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
