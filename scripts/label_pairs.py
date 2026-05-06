"""Interactive CLI labeling tool for trace pairs.

For each (golden, variant) pair, prompts the reviewer to label as:
  R = regression  (variant meaningfully worse: wrong/longer path, broken reasoning, worse answer)
  A = acceptable  (variant differs but is reasonable / equally correct)
  U = unsure
  s = skip for now (will be re-shown next session)
  q = quit and save progress
  b = back (re-label previous)

The drift score and configuration_id are HIDDEN to avoid biasing reviewers.

Usage:
  PYTHONPATH=. python scripts/label_pairs.py --n 100 --out labels.json
  PYTHONPATH=. python scripts/label_pairs.py --resume        # continue where you left off
  PYTHONPATH=. python scripts/label_pairs.py --status        # show progress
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
LABELS_PATH_DEFAULT = "labels.json"
TASKS_PATH = "data/tasks.json"
RESULTS_PATH = "results.json"
STORE_PATH = "./traces"


def _load_tasks() -> dict[str, dict]:
    arr = json.loads(Path(TASKS_PATH).read_text(encoding="utf-8"))
    return {t["task_id"]: t for t in arr}


def _stratified_sample(pairs: list[dict], n: int) -> list[dict]:
    """Stratified random sample across non-golden configs."""
    rng = random.Random(SEED)
    by_cfg: dict[str, list[dict]] = {}
    for p in pairs:
        by_cfg.setdefault(p["configuration_id"], []).append(p)

    per_cfg = n // len(CONFIGS)
    sampled: list[dict] = []
    for cfg in CONFIGS:
        bucket = by_cfg.get(cfg, [])
        if not bucket:
            continue
        bucket = sorted(bucket, key=lambda p: (p["task_id"], p["run_id"]))
        rng.shuffle(bucket)
        sampled.extend(bucket[:per_cfg])

    rng.shuffle(sampled)
    return sampled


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
        f"Question:",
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
        "  R = regression   (variant is meaningfully worse than golden)\n"
        "  A = acceptable   (variant differs but is reasonable / equally correct)\n"
        "  U = unsure       (cannot decide — counted separately, no drift evaluation)\n"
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
        # Sanity: same sample (sample_id list should match)
        existing_ids = [_build_pair_id(p) for p in existing.get("sample", [])]
        new_ids = [_build_pair_id(p) for p in sample]
        if existing_ids and existing_ids != new_ids:
            print(
                "WARNING: existing labels file uses a different sample. "
                "Either delete it and start fresh, or pass --resume.",
                file=sys.stderr,
            )
            sys.exit(2)
        return existing
    return {
        "sample": sample,
        "labels": {},  # pair_id -> {"label": str, "ts": str}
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
    n = len(sample)
    n_done = len(labels)
    counts: dict[str, int] = {}
    for v in labels.values():
        counts[v["label"]] = counts.get(v["label"], 0) + 1
    print(f"progress: {n_done}/{n}")
    print(f"counts: {counts}")
    print(f"started_at: {s.get('started_at')}, last_saved_at: {s.get('last_saved_at')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="total sample size (will be split equally across the 4 non-golden configs)")
    ap.add_argument("--out", default=LABELS_PATH_DEFAULT)
    ap.add_argument("--results", default=RESULTS_PATH)
    ap.add_argument("--resume", action="store_true", help="continue where you left off (default if labels file exists)")
    ap.add_argument("--status", action="store_true", help="show progress and exit")
    args = ap.parse_args()

    out_path = Path(args.out)
    if args.status:
        return _show_status(out_path)

    tasks_by_id = _load_tasks()
    res = json.loads(Path(args.results).read_text(encoding="utf-8"))
    pool = [
        p
        for p in res["pairs"]
        if p.get("golden_success") is True
        and p.get("variant_success") is not None
        and p.get("configuration_id") in CONFIGS
    ]
    if len(pool) < args.n:
        print(
            f"warning: only {len(pool)} eligible pairs in golden-passed subset; "
            f"reducing sample size from {args.n}",
            file=sys.stderr,
        )

    sample = _stratified_sample(pool, args.n)
    state = _load_or_init_labels(out_path, sample)

    store = TraceStore(STORE_PATH)
    n = len(state["sample"])

    print("\n" + "=" * 78)
    print(" AgentDrift labeling tool ".center(78, "="))
    print("=" * 78)
    print(f"\nsample size: {n}")
    print(f"labels file: {out_path.absolute()}")
    print(f"already labeled: {len(state['labels'])} / {n}")
    print("\nNote: drift score and configuration are HIDDEN to avoid bias.\n")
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
            # find previous labeled index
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
