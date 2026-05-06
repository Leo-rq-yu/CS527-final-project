from __future__ import annotations
import os
from collections import Counter
from datasets import load_dataset

ds = load_dataset("gaia-benchmark/GAIA", "2023_all")["validation"]
print("total validation:", len(ds))
print("by level:", dict(Counter(ex["Level"] for ex in ds)))
print("with file attachment:", sum(1 for ex in ds if ex["file_name"]))
print()
print("--- 3 text-only samples per level ---")
for lvl in ["1", "2", "3"]:
    samples = [ex for ex in ds if ex["Level"] == lvl and not ex["file_name"]][:3]
    for ex in samples:
        q = ex["Question"][:160].replace("\n", " ")
        ans = ex["Final answer"][:30]
        tid = ex["task_id"][:8]
        print(f"L{lvl} {tid}  ans={ans!r}")
        print(f"     Q: {q}...")
