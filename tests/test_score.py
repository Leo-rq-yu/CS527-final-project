import numpy as np

from agentdrift.trace import Trace, TraceStep
from agentdrift.score import (
    action_consistency,
    aligned_cosine_distance,
    drift,
    levenshtein,
    thought_distance,
)


class FakeEmbedder:
    name = "fake"

    def __init__(self, mapping):
        self.mapping = mapping

    def embed(self, texts):
        return np.stack([self.mapping[t] for t in texts])


def _step(thought="", action="other", obs=""):
    return TraceStep(thought=thought, action=action, action_input="", observation=obs)


def _trace(steps, cfg="golden", run="0"):
    return Trace(
        task_id="t",
        configuration_id=cfg,
        run_id=run,
        model="m",
        prompt_id="p",
        embedder="fake",
        steps=steps,
    )


def test_levenshtein_basic():
    assert levenshtein([], []) == 0
    assert levenshtein(["a"], []) == 1
    assert levenshtein(["a", "b"], ["a", "c"]) == 1
    assert levenshtein(["a", "b", "c"], ["a", "b", "c"]) == 0


def test_action_consistency_identical():
    a = _trace([_step(action="search"), _step(action="final_answer")])
    b = _trace([_step(action="search"), _step(action="final_answer")])
    assert action_consistency(a, b) == 0.0


def test_action_consistency_disjoint():
    a = _trace([_step(action="search"), _step(action="final_answer")])
    b = _trace([_step(action="code"), _step(action="edit")])
    assert action_consistency(a, b) == 1.0


def test_action_consistency_empty_pair():
    assert action_consistency(_trace([]), _trace([])) == 0.0


def test_aligned_cosine_distance_identical():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert aligned_cosine_distance(A, A) < 1e-9


def test_aligned_cosine_distance_orthogonal():
    A = np.array([[1.0, 0.0]])
    B = np.array([[0.0, 1.0]])
    d = aligned_cosine_distance(A, B)
    assert 0.49 < d < 0.51


def test_drift_combination():
    emb = FakeEmbedder({"x": np.array([1.0, 0.0]), "y": np.array([0.0, 1.0])})
    a = _trace([_step(thought="x", action="search"), _step(thought="x", action="final_answer")])
    b = _trace([_step(thought="y", action="search"), _step(thought="y", action="final_answer")])
    out = drift(a, b, emb, alpha=0.5)
    assert out["d_action"] == 0.0
    assert 0.0 < out["d_thought"] < 1.0
    assert abs(out["drift"] - (0.5 * out["d_action"] + 0.5 * out["d_thought"])) < 1e-9


def test_thought_distance_empty_one_side():
    emb = FakeEmbedder({"x": np.array([1.0, 0.0])})
    a = _trace([_step(thought="x", action="search")])
    b = _trace([])
    assert thought_distance(a, b, emb) == 1.0


def test_trace_json_roundtrip():
    a = _trace([_step(thought="hi", action="search", obs="ok")])
    s = a.to_json()
    b = Trace.from_json(s)
    assert b.steps[0].thought == "hi"
    assert b.steps[0].action == "search"
    assert b.key == a.key
