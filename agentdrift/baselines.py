from __future__ import annotations
import math
from collections import Counter

from .trace import Trace


def _tokens(text: str) -> list[str]:
    return text.split()


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def naive_final_answer_match(a: Trace, b: Trace) -> float:
    # 1.0 = different (drift), 0.0 = same. Mirrors the direction of drift().
    if a.final_answer is None or b.final_answer is None:
        return 1.0
    return 0.0 if a.final_answer.strip() == b.final_answer.strip() else 1.0


def rouge_l(ref: str, hyp: str) -> float:
    r, h = _tokens(ref), _tokens(hyp)
    if not r and not h:
        return 0.0
    if not r or not h:
        return 1.0
    m, n = len(r), len(h)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if r[i - 1] == h[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 1.0
    p = lcs / n
    rec = lcs / m
    f = 2 * p * rec / (p + rec)
    return 1.0 - f


def rouge_l_thoughts(a: Trace, b: Trace) -> float:
    ref = " ".join(s.thought for s in a.steps)
    hyp = " ".join(s.thought for s in b.steps)
    return rouge_l(ref, hyp)


def bleu_actions(a: Trace, b: Trace, max_n: int = 4) -> float:
    ref = [s.action for s in a.steps]
    hyp = [s.action for s in b.steps]
    if not ref and not hyp:
        return 0.0
    if not ref or not hyp:
        return 1.0
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / max(len(hyp), 1))
    precisions = []
    for n in range(1, max_n + 1):
        ref_ng = Counter(_ngrams(ref, n))
        hyp_ng = Counter(_ngrams(hyp, n))
        if not hyp_ng:
            return 1.0
        overlap = sum((hyp_ng & ref_ng).values())
        total = sum(hyp_ng.values())
        if overlap == 0:
            return 1.0
        precisions.append(overlap / total)
    geo = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    return 1.0 - bp * geo
