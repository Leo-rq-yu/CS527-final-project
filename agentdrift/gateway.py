from __future__ import annotations
import os
import numpy as np
from openai import OpenAI

# Default points at Respan AI's OpenAI-compatible proxy. Override via
# RESPAN_AI_BASE_URL if their docs change.
DEFAULT_BASE_URL = "https://api.respan.ai/api/"


def get_client() -> OpenAI:
    api_key = os.environ.get("RESPAN_AI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set RESPAN_AI_API_KEY (preferred) or OPENAI_API_KEY")
    base_url = os.environ.get("RESPAN_AI_BASE_URL", DEFAULT_BASE_URL)
    return OpenAI(api_key=api_key, base_url=base_url)


class OpenAIEmbedder:
    # Pinned. Do not change `model` mid-study or RQ2 becomes confounded.
    def __init__(self, client: OpenAI, model: str = "text-embedding-3-small"):
        self.client = client
        self.name = model
        self._cache: dict[str, np.ndarray] = {}

    # OpenAI's embeddings endpoint rejects empty strings, so we substitute a
    # constant placeholder. All such steps then share the same embedding vector,
    # which keeps distances well-defined (zero-distance to other empties).
    _EMPTY_PLACEHOLDER = "<empty>"

    def embed(self, texts: list[str]) -> np.ndarray:
        normalized = [t if t and t.strip() else self._EMPTY_PLACEHOLDER for t in texts]
        out: list[np.ndarray | None] = [None] * len(normalized)
        misses: list[str] = []
        miss_idx: list[int] = []
        for i, t in enumerate(normalized):
            v = self._cache.get(t)
            if v is not None:
                out[i] = v
            else:
                misses.append(t)
                miss_idx.append(i)
        if misses:
            resp = self.client.embeddings.create(model=self.name, input=misses)
            for t, d, i in zip(misses, resp.data, miss_idx):
                v = np.array(d.embedding, dtype=np.float32)
                self._cache[t] = v
                out[i] = v
        return np.stack(out)  # type: ignore[arg-type]
