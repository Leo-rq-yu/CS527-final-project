from __future__ import annotations
from typing import Protocol, Sequence
import numpy as np

from .trace import Trace


class Embedder(Protocol):
    name: str
    def embed(self, texts: list[str]) -> np.ndarray: ...


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    cur = [0] * (n + 1)
    for i in range(1, m + 1):
        cur[0] = i
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev, cur = cur, prev
    return prev[n]


def action_consistency(a: Trace, b: Trace) -> float:
    aa = [s.action for s in a.steps]
    bb = [s.action for s in b.steps]
    if not aa and not bb:
        return 0.0
    return levenshtein(aa, bb) / max(len(aa), len(bb))


def _cosine_distance_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    b_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    sim = a_norm @ b_norm.T
    return np.clip(1.0 - sim, 0.0, 1.0)


def aligned_cosine_distance(A: np.ndarray, B: np.ndarray, gap: float = 1.0) -> float:
    # Needleman-Wunsch with cosine distance as substitution cost.
    # Normalized by (m + n) so the value stays in [0, 1] regardless of length.
    m, n = A.shape[0], B.shape[0]
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return 1.0
    cost = _cosine_distance_matrix(A, B)
    dp = np.zeros((m + 1, n + 1))
    dp[0, :] = np.arange(n + 1) * gap
    dp[:, 0] = np.arange(m + 1) * gap
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i, j] = min(
                dp[i - 1, j - 1] + cost[i - 1, j - 1],
                dp[i - 1, j] + gap,
                dp[i, j - 1] + gap,
            )
    return float(dp[m, n] / (m + n))


def thought_distance(a: Trace, b: Trace, embedder: Embedder) -> float:
    a_thoughts = [s.thought for s in a.steps]
    b_thoughts = [s.thought for s in b.steps]
    if not a_thoughts and not b_thoughts:
        return 0.0
    if not a_thoughts or not b_thoughts:
        return 1.0
    return aligned_cosine_distance(
        embedder.embed(a_thoughts), embedder.embed(b_thoughts)
    )


def drift(a: Trace, b: Trace, embedder: Embedder, alpha: float = 0.5) -> dict:
    d_action = action_consistency(a, b)
    d_thought = thought_distance(a, b, embedder)
    return {
        "d_action": d_action,
        "d_thought": d_thought,
        "drift": alpha * d_action + (1.0 - alpha) * d_thought,
        "alpha": alpha,
        "embedder": embedder.name,
    }
