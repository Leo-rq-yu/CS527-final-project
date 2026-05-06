"""Pairwise scoring + baselines across the trace store.

For every (task, non-golden config, repeat) we compare against the golden trace
at the same repeat index, computing:
  - drift (alpha * d_action + (1-alpha) * d_thought)
  - d_action, d_thought
  - naive_final_answer_match  (baseline)
  - rouge_l_thoughts          (baseline)
  - bleu_actions              (baseline)

Output is a JSON file with one record per pair, plus an aggregate summary.
"""
from __future__ import annotations
import json
import statistics
from pathlib import Path
from typing import Any

from .baselines import bleu_actions, naive_final_answer_match, rouge_l_thoughts
from .gateway import OpenAIEmbedder, get_client
from .score import action_consistency, drift, thought_distance
from .store import TraceStore


GOLDEN_CONFIG = "golden"


def score_pair(golden, variant, embedder, alpha: float = 0.5) -> dict[str, Any]:
    d_action = action_consistency(golden, variant)
    d_thought = thought_distance(golden, variant, embedder)
    return {
        "drift": alpha * d_action + (1.0 - alpha) * d_thought,
        "d_action": d_action,
        "d_thought": d_thought,
        "alpha": alpha,
        "naive_final_match": naive_final_answer_match(golden, variant),
        "rouge_l_thoughts": rouge_l_thoughts(golden, variant),
        "bleu_actions": bleu_actions(golden, variant),
    }


def analyze(
    store: TraceStore,
    tasks: list[dict],
    *,
    alpha: float = 0.5,
    embedder: OpenAIEmbedder | None = None,
) -> dict[str, Any]:
    if embedder is None:
        embedder = OpenAIEmbedder(get_client())

    pairs: list[dict[str, Any]] = []
    skipped: list[str] = []

    for task in tasks:
        task_id = task["task_id"]
        # Discover available golden repeats for this task.
        golden_runs = sorted(
            p.stem for p in (store.root / task_id / GOLDEN_CONFIG).glob("*.json")
        ) if (store.root / task_id / GOLDEN_CONFIG).exists() else []
        if not golden_runs:
            skipped.append(f"{task_id}: no golden runs")
            continue

        # Discover non-golden configs.
        task_dir = store.root / task_id
        configs = sorted(p.name for p in task_dir.iterdir() if p.is_dir())
        for cfg in configs:
            if cfg == GOLDEN_CONFIG:
                continue
            cfg_dir = task_dir / cfg
            for run_path in sorted(cfg_dir.glob("*.json")):
                run_id = run_path.stem
                # Pair with same-index golden if available, else fall back to run 0.
                gid = run_id if run_id in golden_runs else golden_runs[0]
                try:
                    golden = store.get(task_id, GOLDEN_CONFIG, gid)
                    variant = store.get(task_id, cfg, run_id)
                except Exception as e:  # noqa: BLE001
                    skipped.append(f"{task_id}/{cfg}/{run_id}: {e}")
                    continue

                metrics = score_pair(golden, variant, embedder, alpha=alpha)
                pairs.append(
                    {
                        "task_id": task_id,
                        "level": task.get("level"),
                        "configuration_id": cfg,
                        "run_id": run_id,
                        "vs_run_id": gid,
                        "golden_model": golden.model,
                        "variant_model": variant.model,
                        "golden_steps": len(golden.steps),
                        "variant_steps": len(variant.steps),
                        "golden_success": golden.success,
                        "variant_success": variant.success,
                        "golden_error": golden.metadata.get("error"),
                        "variant_error": variant.metadata.get("error"),
                        "ground_truth": variant.metadata.get("ground_truth"),
                        "golden_answer": golden.final_answer,
                        "variant_answer": variant.final_answer,
                        "metrics": metrics,
                    }
                )

    aggregate = _aggregate(pairs)
    return {
        "n_pairs": len(pairs),
        "alpha": alpha,
        "embedder": embedder.name,
        "skipped": skipped,
        "aggregate": aggregate,
        "pairs": pairs,
    }


def _agg(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "stdev": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _aggregate(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["drift", "d_action", "d_thought", "naive_final_match", "rouge_l_thoughts", "bleu_actions"]
    by_config: dict[str, dict[str, dict]] = {}
    for p in pairs:
        cfg = p["configuration_id"]
        bucket = by_config.setdefault(cfg, {k: [] for k in keys})
        for k in keys:
            bucket[k].append(p["metrics"][k])
    return {cfg: {k: _agg(vs) for k, vs in m.items()} for cfg, m in by_config.items()}


def main(
    store_path: str = "./traces",
    tasks_path: str = "data/tasks.json",
    out_path: str = "results.json",
    alpha: float = 0.5,
) -> None:
    tasks = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    store = TraceStore(store_path)
    out = analyze(store, tasks, alpha=alpha)
    Path(out_path).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {out_path}: {out['n_pairs']} pairs, {len(out['skipped'])} skipped")
    print("aggregate (mean drift by config):")
    for cfg, metrics in out["aggregate"].items():
        d = metrics["drift"]
        print(f"  {cfg:25s}  mean={d['mean']:.3f}  stdev={d['stdev']:.3f}  n={d['n']}")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
