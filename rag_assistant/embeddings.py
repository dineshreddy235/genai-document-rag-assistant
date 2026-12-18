"""Deterministic, offline TF-IDF embeddings (standard library only).

This is the default embedding backend so the project runs and its tests pass
with no API key and no downloads. The interface (fit / embed -> sparse dict)
mirrors what a hosted embedding model or a vector database client would
expose, so swapping in OpenAI embeddings + ChromaDB later only touches this
module and retrieval.py.
"""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "when", "where", "why", "how", "do", "does", "did", "can", "could",
    "in", "on", "of", "to", "for", "and", "or", "with", "at", "by",
    "from", "it", "its", "this", "that", "be", "as", "if", "than",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class TfidfEmbedder:
    """Sparse TF-IDF vectors: dict[token, weight], L2-normalised."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}
        self._fitted = False

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        n = len(texts)
        doc_freq: Counter[str] = Counter()
        for text in texts:
            for token in set(tokenize(text)):
                doc_freq[token] += 1
        self.idf = {
            token: math.log((1 + n) / (1 + df)) + 1.0
            for token, df in doc_freq.items()
        }
        self._fitted = True
        return self

    def embed(self, text: str) -> dict[str, float]:
        if not self._fitted:
            raise RuntimeError("embedder must be fitted before embed()")
        counts = Counter(t for t in tokenize(text) if t in self.idf)
        if not counts:
            return {}
        vec = {t: (1.0 + math.log(c)) * self.idf[t]
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())
