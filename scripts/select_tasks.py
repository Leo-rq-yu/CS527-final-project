"""Select 10 GAIA validation tasks for the v1 grid.

Deterministic selection: text-only (no file attachments), 4 L1 + 4 L2 + 2 L3,
sorted by task_id, take the first N from each level. Persists to data/tasks.json.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

from datasets import load_dataset


PER_LEVEL = {"1": 16, "2": 26, "3": 8}


def main() -> None:
    ds = load_dataset("gaia-benchmark/GAIA", "2023_all")["validation"]
    text_only = [ex for ex in ds if not ex["file_name"]]

    by_level: dict[str, list[dict]] = {"1": [], "2": [], "3": []}
    for ex in sorted(text_only, key=lambda e: e["task_id"]):
        by_level[ex["Level"]].append(ex)

    selected: list[dict] = []
    for lvl, n in PER_LEVEL.items():
        for ex in by_level[lvl][:n]:
            selected.append(
                {
                    "task_id": ex["task_id"],
                    "level": ex["Level"],
                    "question": ex["Question"],
                    "ground_truth": ex["Final answer"],
                }
            )

    out = Path("data/tasks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"wrote {len(selected)} tasks to {out}")
    for t in selected:
        q = t["question"][:90].replace("\n", " ")
        print(f"  L{t['level']} {t['task_id'][:8]}  {q}...")


if __name__ == "__main__":
    main()
