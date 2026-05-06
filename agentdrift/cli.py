from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

# Force UTF-8 stdout/stderr on Windows so smolagents' rich output and tool
# observations (which routinely contain emoji and other non-cp1252 characters)
# don't crash agent runs with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .store import TraceStore
from .score import drift


def _cmd_score(args: argparse.Namespace) -> int:
    from .gateway import get_client, OpenAIEmbedder
    store = TraceStore(args.store)
    a = store.get(args.task_id, args.config_a, args.run_a)
    b = store.get(args.task_id, args.config_b, args.run_b)
    embedder = OpenAIEmbedder(get_client(), model=args.embedder)
    out = drift(a, b, embedder, alpha=args.alpha)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .runner import run_grid

    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    if args.limit is not None:
        tasks = tasks[: args.limit]
    store = TraceStore(args.store)
    summary = run_grid(
        tasks,
        store,
        repeats=args.repeats,
        max_steps=args.max_steps,
        workers=args.workers,
    )
    return 0 if summary["failed"] == 0 else 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    from .analysis import main as analyze_main
    analyze_main(
        store_path=args.store,
        tasks_path=args.tasks,
        out_path=args.out,
        alpha=args.alpha,
    )
    return 0


def _cmd_threshold(args: argparse.Namespace) -> int:
    from .threshold import main as threshold_main
    threshold_main(
        results_path=args.results,
        store_path=args.store,
        out_path=args.out,
        k=args.k,
        alpha=args.alpha,
        fallback_tau=args.fallback_tau,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentdrift")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score")
    s.add_argument("--store", default="./traces")
    s.add_argument("--task-id", required=True)
    s.add_argument("--config-a", required=True)
    s.add_argument("--run-a", required=True)
    s.add_argument("--config-b", required=True)
    s.add_argument("--run-b", required=True)
    s.add_argument("--alpha", type=float, default=0.5)
    s.add_argument("--embedder", default="text-embedding-3-small")
    s.set_defaults(func=_cmd_score)

    r = sub.add_parser("run")
    r.add_argument("--tasks", default="data/tasks.json")
    r.add_argument("--store", default="./traces")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--max-steps", type=int, default=8)
    r.add_argument("--limit", type=int, default=None, help="cap on tasks")
    r.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel workers (1 = serial; recommended 4-10 for API-bound work)",
    )
    r.set_defaults(func=_cmd_run)

    a = sub.add_parser("analyze")
    a.add_argument("--tasks", default="data/tasks.json")
    a.add_argument("--store", default="./traces")
    a.add_argument("--out", default="results.json")
    a.add_argument("--alpha", type=float, default=0.5)
    a.set_defaults(func=_cmd_analyze)

    th = sub.add_parser("threshold")
    th.add_argument("--results", default="results.json")
    th.add_argument("--store", default="./traces")
    th.add_argument("--out", default="thresholds.json")
    th.add_argument("--k", type=float, default=2.0, help="multiplier on per-task self-drift stdev")
    th.add_argument("--alpha", type=float, default=0.5)
    th.add_argument("--fallback-tau", type=float, default=0.10, help="used when a task has no self-drift baseline")
    th.set_defaults(func=_cmd_threshold)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
