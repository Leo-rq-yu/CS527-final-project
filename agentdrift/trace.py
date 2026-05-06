from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Any
import json

# Canonical vocabulary. Adapters map their tool names to one of these so
# action_consistency stays comparable across harnesses (smolagents now,
# SWE-Agent later).
CANONICAL_ACTIONS = frozenset({
    "view",
    "edit",
    "bash",
    "search",
    "web",
    "code",
    "final_answer",
    "other",
})


@dataclass
class TraceStep:
    thought: str
    action: str
    action_input: str
    observation: str

    def __post_init__(self):
        if self.action not in CANONICAL_ACTIONS:
            raise ValueError(
                f"action {self.action!r} not in {sorted(CANONICAL_ACTIONS)}"
            )


@dataclass
class Trace:
    task_id: str
    configuration_id: str
    run_id: str
    model: str
    prompt_id: str
    embedder: str
    steps: list[TraceStep]
    final_answer: Optional[str] = None
    success: Optional[bool] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Trace":
        d = json.loads(s)
        steps = [TraceStep(**st) for st in d.pop("steps")]
        return cls(steps=steps, **d)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.task_id, self.configuration_id, self.run_id)
