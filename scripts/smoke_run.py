"""Smallest smolagents run that emits a Trace.

Usage:
    python scripts/smoke_run.py "What is 2+2?"

Confirms three things in one shot:
  1. Respan AI gateway accepts requests and shows the call on its dashboard.
  2. smolagents can complete a trivial task end to end.
  3. The smolagents adapter produces a valid Trace.
"""
from __future__ import annotations
import os
import sys

from agentdrift.adapters import trace_from_smolagents


def main(task: str) -> int:
    base_url = os.environ.get("RESPAN_AI_BASE_URL", "https://api.respan.ai/api/")
    api_key = os.environ.get("RESPAN_AI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Set RESPAN_AI_API_KEY or OPENAI_API_KEY", file=sys.stderr)
        return 2

    from smolagents import CodeAgent, OpenAIServerModel  # type: ignore

    model_id = "gpt-4o-mini-2024-07-18"
    model = OpenAIServerModel(model_id=model_id, api_base=base_url, api_key=api_key)
    agent = CodeAgent(tools=[], model=model)
    answer = agent.run(task)

    trace = trace_from_smolagents(
        agent,
        task_id="smoke",
        configuration_id="golden",
        run_id="0",
        model=model_id,
        prompt_id="default",
        embedder="text-embedding-3-small",
        final_answer=answer,
    )
    print(trace.to_json())
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python scripts/smoke_run.py <task>", file=sys.stderr)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
