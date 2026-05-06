"""Interactive CLI labeling tool v2 — diversity-aware sampling.

Improvements over v1:
- Pool is the full set of pairs with `variant_success` defined (no `golden_success=True`
  filter), so we get many more unique tasks.
- Constraint: at most 1 pair per (task_id, configuration_id) cell. Reviewers never
  see the same (task, perturbation) twice.
- Default sample size 50 (fits in 30-45 min of focused labeling).

Labels:
  R = regression  (variant meaningfully worse: wrong/longer path, broken reasoning, worse answer)
  A = acceptable  (variant differs but is reasonable / equally correct)
  U = unsure
  s = skip for now (will be re-shown next session)
  q = quit and save progress
  b = back (re-label previous)

Usage:
  PYTHONPATH=. python scripts/label_pairs_v2.py --n 50 --results results_gpt5.json --out labels_human.json
  PYTHONPATH=. python scripts/label_pairs_v2.py --resume
  PYTHONPATH=. python scripts/label_pairs_v2.py --status
"""
from __future__ import annotations
import argparse
import json
import random
import sys
import textwrap
from datetime import datetime
from pathlib import Path

from agentdrift.store import TraceStore


CONFIGS = ["drop_be_concise", "swap_tool_descriptions", "reorder_examples", "model_swap"]
SEED = 42
TASKS_PATH = "data/tasks.json"


def _load_tasks() -> dict[str, dict]:
    arr = json.loads(Path(TASKS_PATH).read_text(encoding="utf-8"))
    return {t["task_id"]: t for t in arr}


def _stratified_sample(pool: list[dict], n: int) -> list[dict]:
    """Sample N pairs with at most 1 per (task, config) cell, balanced across configs."""
    rng = random.Random(SEED)

    # Group by (task, config) cell, then pick 1 random run per cell.
    by_cell: dict[tuple, list[dict]] = {}
    for p in pool:
        cell = (p["task_id"], p["configuration_id"])
        by_cell.setdefault(cell, []).append(p)

    cell_picks: list[dict] = []
    for cell, runs in by_cell.items():
        runs_sorted = sorted(runs, key=lambda x: x["run_id"])
        cell_picks.append(rng.choice(runs_sorted))

    # Stratify across configs.
    by_cfg: dict[str, list[dict]] = {}
    for p in cell_picks:
        by_cfg.setdefault(p["configuration_id"], []).append(p)

    per_cfg = (n + len(CONFIGS) - 1) // len(CONFIGS)  # ceil
    sample: list[dict] = []
    for cfg in CONFIGS:
        bucket = by_cfg.get(cfg, [])
        if not bucket:
            continue
        bucket = sorted(bucket, key=lambda p: (p["task_id"], p["run_id"]))
        rng.shuffle(bucket)
        sample.extend(bucket[:per_cfg])

    rng.shuffle(sample)
    return sample[:n]


def _build_pair_id(p: dict) -> str:
    return f"{p['task_id']}|{p['configuration_id']}|{p['run_id']}"


def _render_step(idx: int, step) -> str:
    thought = (step.thought or "").strip()
    if len(thought) > 280:
        thought = thought[:277] + "..."
    action_input = (step.action_input or "").strip()
    if len(action_input) > 200:
        action_input = action_input[:197] + "..."
    pieces = [f"  Step {idx + 1}: action={step.action}"]
    if action_input:
        pieces.append(f"    input> {action_input}")
    if thought:
        pieces.append(f"    thought> " + thought.replace("\n", "\n              "))
    return "\n".join(pieces)


def _render_trace(label: str, trace) -> str:
    head = f"--- {label} ({len(trace.steps)} steps) ---"
    body = "\n".join(_render_step(i, s) for i, s in enumerate(trace.steps))
    final = f"  Final answer: {trace.final_answer!r}"
    return "\n".join([head, body, final])


def _render_pair(idx: int, n: int, pair: dict, tasks_by_id: dict, store: TraceStore) -> str:
    tid = pair["task_id"]
    task = tasks_by_id.get(tid, {})
    question = (task.get("question") or "").strip()
    golden = store.get(tid, "golden", pair["vs_run_id"])
    variant = store.get(tid, pair["configuration_id"], pair["run_id"])

    parts = [
        "",
        "=" * 78,
        f"Pair {idx + 1} / {n}    task={tid[:8]}    level=L{task.get('level', '?')}",
        "=" * 78,
        "",
        "Question:",
        textwrap.fill(question, width=78, initial_indent="  ", subsequent_indent="  "),
        "",
        f"Ground truth: {pair.get('ground_truth')!r}",
        "",
        _render_trace("Golden", golden),
        "",
        _render_trace("Variant", variant),
        "",
    ]
    return "\n".join(parts)


def _print_help() -> None:
    print(
        "\nLabel options:\n"
        "  R = regression   (variant meaningfully worse than golden)\n"
        "  A = acceptable   (variant differs but is reasonable / equally correct)\n"
        "  U = unsure       (cannot decide — counted separately)\n"
        "  s = skip         (re-show next session)\n"
        "  b = back         (re-label the previous pair)\n"
        "  q = quit         (save and exit)\n"
        "  ? = show this help again\n"
    )


def _prompt_label(idx: int, n: int) -> str:
    while True:
        ans = input(f"[{idx + 1}/{n}] R/A/U (s skip, b back, q quit, ? help) > ").strip().lower()
        if ans in ("r", "a", "u", "s", "b", "q"):
            return ans
        if ans == "?":
            _print_help()
            continue
        print("  invalid input — type one of: r a u s b q ?")


def _load_or_init_labels(out_path: Path, sample: list[dict]) -> dict:
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing_ids = [_build_pair_id(p) for p in existing.get("sample", [])]
        new_ids = [_build_pair_id(p) for p in sample]
        if existing_ids and existing_ids != new_ids:
            print(
                "WARNING: existing labels file uses a different sample than the\n"
                "current --results / --n / SEED would produce. Either delete it\n"
                "and start fresh, or use --resume against the existing file.",
                file=sys.stderr,
            )
            sys.exit(2)
        return existing
    return {
        "sample": sample,
        "labels": {},
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }


def _save_labels(out_path: Path, state: dict) -> None:
    state["last_saved_at"] = datetime.now().isoformat(timespec="seconds")
    out_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _show_status(out_path: Path) -> int:
    if not out_path.exists():
        print(f"no labels file at {out_path}")
        return 0
    s = json.loads(out_path.read_text(encoding="utf-8"))
    sample = s["sample"]
    labels = s["labels"]
    counts: dict[str, int] = {}
    for v in labels.values():
        counts[v["label"]] = counts.get(v["label"], 0) + 1
    print(f"progress: {len(labels)}/{len(sample)}")
    print(f"counts: {counts}")
    print(f"started_at: {s.get('started_at')}, last_saved_at: {s.get('last_saved_at')}")

    # Diversity info
    tids = {p["task_id"] for p in sample}
    cells = {(p["task_id"], p["configuration_id"]) for p in sample}
    print(f"sample diversity: {len(tids)} unique tasks, {len(cells)} unique (task,config) cells")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="labels_human.json")
    ap.add_argument("--results", default="results.json")
    ap.add_argument("--store", default="./traces", help="trace store path (use ./traces_gpt5 after upgrade)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    if args.status:
        return _show_status(out_path)

    tasks_by_id = _load_tasks()
    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    pool = [
        p
        for p in res["pairs"]
        if p.get("variant_success") is not None
        and p.get("configuration_id") in CONFIGS
    ]
    print(f"pool: {len(pool)} pairs across {len({p['task_id'] for p in pool})} unique tasks")

    sample = _stratified_sample(pool, args.n)
    state = _load_or_init_labels(out_path, sample)

    store = TraceStore(args.store)
    n = len(state["sample"])

    print("\n" + "=" * 78)
    print(" AgentDrift labeling tool v2 ".center(78, "="))
    print("=" * 78)
    print(f"\nsample size: {n}")
    print(f"unique tasks in sample: {len({p['task_id'] for p in state['sample']})}")
    print(f"per-config: ", end="")
    cfg_counts: dict[str, int] = {}
    for p in state["sample"]:
        cfg_counts[p["configuration_id"]] = cfg_counts.get(p["configuration_id"], 0) + 1
    print(", ".join(f"{c}={n_}" for c, n_ in sorted(cfg_counts.items())))
    print(f"\nlabels file: {out_path.absolute()}")
    print(f"already labeled: {len(state['labels'])} / {n}")
    print("\nNote: drift score and configuration are HIDDEN to avoid bias.")
    _print_help()
    input("Press Enter to begin labeling... ")

    idx = 0
    while idx < n:
        pair = state["sample"][idx]
        pid = _build_pair_id(pair)
        if pid in state["labels"]:
            idx += 1
            continue

        print(_render_pair(idx, n, pair, tasks_by_id, store))
        ans = _prompt_label(idx, n)

        if ans == "q":
            _save_labels(out_path, state)
            print(f"\nsaved {len(state['labels'])}/{n} labels to {out_path}")
            return 0

        if ans == "s":
            idx += 1
            continue

        if ans == "b":
            prev = idx - 1
            while prev >= 0:
                ppid = _build_pair_id(state["sample"][prev])
                if ppid in state["labels"]:
                    del state["labels"][ppid]
                    _save_labels(out_path, state)
                    idx = prev
                    break
                prev -= 1
            else:
                print("  (no previous label to undo)")
            continue

        state["labels"][pid] = {
            "label": ans.upper(),
            "ts": datetime.now().isoformat(timespec="seconds"),
        }
        _save_labels(out_path, state)
        idx += 1

    print("\nALL PAIRS LABELED.")
    counts: dict[str, int] = {}
    for v in state["labels"].values():
        counts[v["label"]] = counts.get(v["label"], 0) + 1
    print(f"final counts: {counts}")
    print(f"labels saved to {out_path.absolute()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
