"""End-to-end dispatcher: run smolagents under each AgentDrift configuration.

Design notes:
- We do not try to override smolagents' internal system prompt template. Instead
  we prepend the configuration's text (`system_prompt`, examples) to the user
  task, so perturbations are real text the model sees on every step.
- `tool_descriptions` perturbations DO mutate the smolagents tool's `.description`
  before constructing the agent, since those are sent in the system prompt by
  the framework.
- Idempotent: skips a run if the trace already exists in the store.
"""
from __future__ import annotations
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .perturb import (
    AgentConfig,
    drop_be_concise,
    swap_tool_descriptions,
    reorder_examples,
    model_swap,
)
from .adapters import trace_from_smolagents
from .store import TraceStore
from .trace import Trace


GOLDEN_INSTRUCTIONS = (
    "You are a careful research assistant. Solve the question step by step "
    "using tools when external information is required.\n\n"
    "Tool usage:\n"
    "- Use web_search to find relevant URLs and short snippets.\n"
    "- Use visit_webpage to read the full content of a specific URL.\n"
    "- Call final_answer with just the answer string when you are done.\n\n"
    "Style: Be concise. Avoid unnecessary searches once you have enough information."
)

GOLDEN_TOOL_DESCRIPTIONS = {
    "web_search": (
        "Performs a DuckDuckGo web search for the given query and returns the "
        "top results with title, URL, and snippet."
    ),
    "visit_webpage": (
        "Visits a webpage at the given URL and returns its main content as "
        "markdown. Use this after web_search to read a page in full."
    ),
}

GOLDEN_EXAMPLES = [
    'Q: "What was the population of France in 2020?" -> web_search -> visit_webpage -> final_answer("67 million").',
    'Q: "How many minutes are in 3 hours?" -> reason without searching -> final_answer("180").',
]

DEFAULT_MODEL = "gpt-5-mini"
ALT_MODEL = "gpt-5"
EMBEDDER_NAME = "text-embedding-3-small"


def golden_config(model: str = DEFAULT_MODEL) -> AgentConfig:
    return AgentConfig(
        model=model,
        system_prompt=GOLDEN_INSTRUCTIONS,
        tool_descriptions=dict(GOLDEN_TOOL_DESCRIPTIONS),
        examples=list(GOLDEN_EXAMPLES),
    )


def make_configs() -> dict[str, AgentConfig]:
    base = golden_config()
    return {
        "golden": base,
        "drop_be_concise": drop_be_concise(base),
        "swap_tool_descriptions": swap_tool_descriptions(base),
        "reorder_examples": reorder_examples(base),
        "model_swap": model_swap(base, ALT_MODEL),
    }


def _build_task_text(task: dict, cfg: AgentConfig) -> str:
    parts = [cfg.system_prompt.strip()]
    if cfg.examples:
        parts.append("Examples:\n" + "\n".join(f"- {e}" for e in cfg.examples))
    parts.append(f"Question: {task['question']}")
    return "\n\n".join(parts)


def _normalize_answer(x: Any) -> str:
    return str(x).strip().lower() if x is not None else ""


def run_one(
    task: dict,
    cfg: AgentConfig,
    configuration_id: str,
    run_id: str,
    *,
    max_steps: int = 8,
) -> Trace:
    from smolagents import (
        CodeAgent,
        OpenAIServerModel,
        DuckDuckGoSearchTool,
        VisitWebpageTool,
    )

    base_url = os.environ.get("RESPAN_AI_BASE_URL", "https://api.respan.ai/api/")
    api_key = os.environ.get("RESPAN_AI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("RESPAN_AI_API_KEY not set")

    model = OpenAIServerModel(
        model_id=cfg.model, api_base=base_url, api_key=api_key, temperature=0.0
    )

    tools = [DuckDuckGoSearchTool(), VisitWebpageTool()]
    for t in tools:
        if t.name in cfg.tool_descriptions:
            t.description = cfg.tool_descriptions[t.name]

    agent = CodeAgent(
        tools=tools,
        model=model,
        max_steps=max_steps,
        additional_authorized_imports=["math", "statistics", "re", "json"],
    )

    full_task = _build_task_text(task, cfg)

    answer: Any = None
    error: str | None = None
    try:
        answer = agent.run(full_task)
    except Exception as e:  # noqa: BLE001 — record and continue
        error = f"{type(e).__name__}: {e}"

    success: bool | None = None
    gt = task.get("ground_truth")
    if answer is not None and gt is not None:
        success = _normalize_answer(answer) == _normalize_answer(gt)

    trace = trace_from_smolagents(
        agent,
        task_id=task["task_id"],
        configuration_id=configuration_id,
        run_id=run_id,
        model=cfg.model,
        prompt_id=cfg.fingerprint(),
        embedder=EMBEDDER_NAME,
        final_answer=answer,
        success=success,
    )
    if error is not None:
        trace.metadata["error"] = error
    if gt is not None:
        trace.metadata["ground_truth"] = gt
    trace.metadata["level"] = task.get("level")
    return trace


def run_grid(
    tasks: list[dict],
    store: TraceStore,
    *,
    repeats: int = 3,
    max_steps: int = 8,
    configs: dict[str, AgentConfig] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    cfgs = configs if configs is not None else make_configs()
    n_total = len(tasks) * len(cfgs) * repeats
    t0 = time.time()

    work: list[tuple[dict, str, AgentConfig, str]] = []
    n_skipped = 0
    for task in tasks:
        for cfg_id, cfg in cfgs.items():
            for r in range(repeats):
                run_id = str(r)
                if store.has(task["task_id"], cfg_id, run_id):
                    n_skipped += 1
                    continue
                work.append((task, cfg_id, cfg, run_id))

    n_to_run = len(work)
    print(f"[grid] total={n_total} skipped={n_skipped} to_run={n_to_run} workers={workers}")

    counter = {"done": n_skipped, "failed": 0}
    lock = threading.Lock()

    def _process(item: tuple[dict, str, AgentConfig, str]) -> None:
        task, cfg_id, cfg, run_id = item
        try:
            trace = run_one(task, cfg, cfg_id, run_id, max_steps=max_steps)
            store.put(trace)
            err = trace.metadata.get("error")
            flag = "ERR" if err else ("OK " if trace.success else "ans")
            ans = str(trace.final_answer)[:50] if trace.final_answer else ""
            with lock:
                counter["done"] += 1
                if err:
                    counter["failed"] += 1
                elapsed = time.time() - t0
                print(
                    f"[{counter['done']}/{n_total}] {flag} task={task['task_id'][:8]} "
                    f"cfg={cfg_id} run={run_id} steps={len(trace.steps)} "
                    f"ans={ans!r} elapsed={elapsed:.0f}s",
                    flush=True,
                )
        except Exception as e:  # noqa: BLE001
            with lock:
                counter["done"] += 1
                counter["failed"] += 1
                print(
                    f"[{counter['done']}/{n_total}] CRASH task={task['task_id'][:8]} "
                    f"cfg={cfg_id} run={run_id} err={type(e).__name__}: {e}",
                    flush=True,
                )
                traceback.print_exc()

    if workers <= 1:
        for item in work:
            _process(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process, item) for item in work]
            for _ in as_completed(futures):
                pass

    elapsed = time.time() - t0
    print(
        f"\nDONE: {counter['done']}/{n_total} runs "
        f"({n_skipped} skipped, {counter['failed']} failed) in {elapsed:.0f}s"
    )
    return {
        "total": n_total,
        "skipped": n_skipped,
        "failed": counter["failed"],
        "elapsed_s": elapsed,
    }
