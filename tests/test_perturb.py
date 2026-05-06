from agentdrift.perturb import (
    AgentConfig,
    drop_be_concise,
    model_swap,
    reorder_examples,
    swap_tool_descriptions,
)


def test_drop_be_concise_strips_phrase():
    cfg = AgentConfig(model="m", system_prompt="You are helpful. Be concise. Always answer.")
    out = drop_be_concise(cfg)
    assert "concise" not in out.system_prompt.lower()
    assert "You are helpful" in out.system_prompt
    assert "Always answer" in out.system_prompt


def test_drop_be_concise_idempotent_when_absent():
    cfg = AgentConfig(model="m", system_prompt="No such phrase here.")
    out = drop_be_concise(cfg)
    assert out.system_prompt == cfg.system_prompt


def test_swap_tool_descriptions_swaps_first_two():
    cfg = AgentConfig(
        model="m",
        system_prompt="",
        tool_descriptions={"a": "A desc", "b": "B desc", "c": "C desc"},
    )
    out = swap_tool_descriptions(cfg)
    assert out.tool_descriptions["a"] == "B desc"
    assert out.tool_descriptions["b"] == "A desc"
    assert out.tool_descriptions["c"] == "C desc"


def test_swap_tool_descriptions_noop_with_one():
    cfg = AgentConfig(model="m", system_prompt="", tool_descriptions={"a": "A"})
    out = swap_tool_descriptions(cfg)
    assert out.tool_descriptions == {"a": "A"}


def test_reorder_examples_reverses():
    cfg = AgentConfig(model="m", system_prompt="", examples=["one", "two", "three"])
    out = reorder_examples(cfg)
    assert out.examples == ["three", "two", "one"]


def test_model_swap_changes_model_only():
    cfg = AgentConfig(model="gpt-4o-mini", system_prompt="x")
    out = model_swap(cfg, "gpt-4o")
    assert out.model == "gpt-4o"
    assert out.system_prompt == "x"


def test_fingerprint_stable_and_sensitive():
    a = AgentConfig(model="m", system_prompt="x", examples=["a", "b"])
    b = AgentConfig(model="m", system_prompt="x", examples=["a", "b"])
    c = AgentConfig(model="m", system_prompt="x", examples=["b", "a"])
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()
