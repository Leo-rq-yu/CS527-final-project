from __future__ import annotations
from dataclasses import dataclass, field, replace
import copy
import hashlib
import json
import re


@dataclass
class AgentConfig:
    model: str
    system_prompt: str
    tool_descriptions: dict[str, str] = field(default_factory=dict)
    examples: list[str] = field(default_factory=list)

    def fingerprint(self) -> str:
        s = json.dumps(
            {
                "model": self.model,
                "system_prompt": self.system_prompt,
                "tool_descriptions": self.tool_descriptions,
                "examples": self.examples,
            },
            sort_keys=True,
        )
        return hashlib.sha1(s.encode()).hexdigest()[:12]


def drop_be_concise(cfg: AgentConfig) -> AgentConfig:
    new_prompt = re.sub(
        r"\b(?:please\s+)?be\s+concise[.!]?\s*", "", cfg.system_prompt, flags=re.I
    )
    return replace(cfg, system_prompt=new_prompt)


def swap_tool_descriptions(cfg: AgentConfig) -> AgentConfig:
    new = copy.deepcopy(cfg.tool_descriptions)
    keys = list(new.keys())
    if len(keys) >= 2:
        a, b = keys[0], keys[1]
        new[a], new[b] = new[b], new[a]
    return replace(cfg, tool_descriptions=new)


def reorder_examples(cfg: AgentConfig) -> AgentConfig:
    return replace(cfg, examples=list(reversed(cfg.examples)))


def model_swap(cfg: AgentConfig, new_model: str) -> AgentConfig:
    return replace(cfg, model=new_model)


PERTURBATIONS = {
    "drop_be_concise": drop_be_concise,
    "swap_tool_descriptions": swap_tool_descriptions,
    "reorder_examples": reorder_examples,
}
