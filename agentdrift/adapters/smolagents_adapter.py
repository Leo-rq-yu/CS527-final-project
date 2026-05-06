from __future__ import annotations
import json
import re
from typing import Any

from ..trace import Trace, TraceStep

# smolagents tool name -> canonical action. Extend as we wire up new tools.
SMOLAGENTS_ACTION_MAP: dict[str, str] = {
    "python_interpreter": "code",
    "execute_python": "code",
    "code_interpreter": "code",
    "web_search": "search",
    "duckduckgo_search": "search",
    "google_search": "search",
    "wikipedia_search": "search",
    "visit_webpage": "web",
    "browse": "web",
    "read_file": "view",
    "view_file": "view",
    "edit_file": "edit",
    "write_file": "edit",
    "shell": "bash",
    "bash": "bash",
    "final_answer": "final_answer",
}


# Names a CodeAgent step's tool_calls can wrap when the *real* tool calls are
# inside the generated source code. When tool_calls is just one of these, we
# scan code_action for the inner calls.
_CODEAGENT_WRAPPER_NAMES = frozenset({
    "python_interpreter",
    "execute_python",
    "code_interpreter",
})


def canonicalize_action(name: str) -> str:
    return SMOLAGENTS_ACTION_MAP.get(name, "other")


def _stringify(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        return json.dumps(x, default=str, ensure_ascii=False)
    except Exception:
        return str(x)


# Match identifier( ... ) calls. We don't try to balance nested parens; we just
# capture up to the matching opening paren and a small tail for context.
_CALL_PATTERN = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")


def _scan_code_for_tools(code: str) -> list[tuple[str, str]]:
    """Linear scan of source code for tool calls in execution order.

    Returns a list of (tool_name, snippet) pairs. Only names registered in
    SMOLAGENTS_ACTION_MAP are emitted; everything else is treated as ordinary
    Python and ignored.
    """
    if not code:
        return []
    out: list[tuple[str, str]] = []
    for m in _CALL_PATTERN.finditer(code):
        name = m.group(1)
        if name not in SMOLAGENTS_ACTION_MAP:
            continue
        # Capture up to the next newline or 120 chars, whichever comes first.
        tail = code[m.end():]
        nl = tail.find("\n")
        end = m.end() + (nl if 0 <= nl < 120 else min(len(tail), 120))
        out.append((name, code[m.start():end]))
    return out


def _tool_call_name(tc: Any) -> str | None:
    if isinstance(tc, dict):
        return tc.get("name")
    return getattr(tc, "name", None)


def _tool_call_args(tc: Any) -> Any:
    if isinstance(tc, dict):
        return tc.get("arguments")
    return getattr(tc, "arguments", None)


def steps_from_smolagents(memory_steps: list[Any]) -> list[TraceStep]:
    out: list[TraceStep] = []
    for s in memory_steps:
        if type(s).__name__ != "ActionStep":
            continue
        thought = _stringify(getattr(s, "model_output", "") or "")
        observation = _stringify(getattr(s, "observations", "") or "")
        tool_calls = getattr(s, "tool_calls", None) or []
        code_action = _stringify(getattr(s, "code_action", "") or "")
        action_output = getattr(s, "action_output", None)
        is_final = bool(getattr(s, "is_final_answer", False))

        top_names = [_tool_call_name(tc) for tc in tool_calls]
        is_codeagent_wrapper = bool(code_action) and (
            not tool_calls
            or all(n in _CODEAGENT_WRAPPER_NAMES or n is None for n in top_names)
        )

        if is_codeagent_wrapper:
            inner = _scan_code_for_tools(code_action)
            if inner:
                for name, snippet in inner:
                    out.append(
                        TraceStep(
                            thought=thought,
                            action=canonicalize_action(name),
                            action_input=snippet[:200],
                            observation=observation,
                        )
                    )
            else:
                # Code that doesn't call any registered tool — record once as code.
                out.append(
                    TraceStep(
                        thought=thought,
                        action="code",
                        action_input=code_action[:200],
                        observation=observation,
                    )
                )
            continue

        if tool_calls:
            for tc in tool_calls:
                name = _tool_call_name(tc) or "other"
                args = _tool_call_args(tc)
                out.append(
                    TraceStep(
                        thought=thought,
                        action=canonicalize_action(name),
                        action_input=_stringify(args)[:200],
                        observation=observation,
                    )
                )
            continue

        if action_output is not None or is_final:
            out.append(
                TraceStep(
                    thought=thought,
                    action="final_answer",
                    action_input="",
                    observation=_stringify(action_output),
                )
            )
            continue

        # Parsing failures and other "no actionable content" steps still carry
        # information (the thought differs across configs). Record them so drift
        # detects the difference instead of collapsing to 0 steps.
        if thought:
            err = getattr(s, "error", None)
            out.append(
                TraceStep(
                    thought=thought,
                    action="other",
                    action_input="",
                    observation=observation or _stringify(err) if err else observation,
                )
            )
    return out


def trace_from_smolagents(
    agent: Any,
    *,
    task_id: str,
    configuration_id: str,
    run_id: str,
    model: str,
    prompt_id: str,
    embedder: str,
    final_answer: Any = None,
    success: bool | None = None,
) -> Trace:
    memory = getattr(agent, "memory", None)
    memory_steps = getattr(memory, "steps", []) if memory is not None else []
    return Trace(
        task_id=task_id,
        configuration_id=configuration_id,
        run_id=run_id,
        model=model,
        prompt_id=prompt_id,
        embedder=embedder,
        steps=steps_from_smolagents(memory_steps),
        final_answer=_stringify(final_answer) if final_answer is not None else None,
        success=success,
    )
