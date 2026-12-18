"""In-memory vector store with cosine search, MMR and metadata filtering.

The class is deliberately shaped like a vector-database client (add / search
with top_k and a metadata filter) so it can be replaced by ChromaDB, FAISS
or pgvector without changing callers.
"""
from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk
from .embeddings import TfidfEmbedder, cosine


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {"source": self.chunk.source, "chunk_id": self.chunk.chunk_id,
                "score": round(self.score, 4), "text": self.chunk.text}


class VectorStore:
    def __init__(self) -> None:
        self.embedder = TfidfEmbedder()
        self.chunks: list[Chunk] = []
        self.vectors: list[dict[str, float]] = []

    def add(self, chunks: list[Chunk]) -> int:
        """Index chunks. Re-fits IDF over the full corpus for correctness."""
        self.chunks.extend(chunks)
        self.embedder.fit([c.text for c in self.chunks])
        self.vectors = [self.embedder.embed(c.text) for c in self.chunks]
        return len(chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, top_k: int = 4,
               metadata_filter: dict | None = None,
               use_mmr: bool = False, mmr_lambda: float = 0.7
               ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks:
            return []
        qvec = self.embedder.embed(query)
        scored: list[RetrievedChunk] = []
        for chunk, vec in zip(self.chunks, self.vectors):
            if metadata_filter and not self._matches(chunk, metadata_filter):
                continue
            scored.append(RetrievedChunk(chunk, cosine(qvec, vec)))
        scored.sort(key=lambda r: r.score, reverse=True)
        if not use_mmr:
            return scored[:top_k]
        return self._mmr(scored, top_k, mmr_lambda)

    @staticmethod
    def _matches(chunk: Chunk, metadata_filter: dict) -> bool:
        for key, value in metadata_filter.items():
            actual = getattr(chunk, key, None)
            if isinstance(value, (list, tuple, set)):
                if actual not in value:
                    return False
            elif actual != value:
                return False
        return True

    def _mmr(self, ranked: list[RetrievedChunk], top_k: int,
             mmr_lambda: float) -> list[RetrievedChunk]:
        """Maximal Marginal Relevance: relevance minus redundancy."""
        if not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1")
        vec_by_id = {c.chunk_id: v
                     for c, v in zip(self.chunks, self.vectors)}
        selected: list[RetrievedChunk] = []
        candidates = list(ranked)
        while candidates and len(selected) < top_k:
            best, best_score = None, None
            for cand in candidates:
                redundancy = 0.0
                if selected:
                    redundancy = max(
                        cosine(vec_by_id[cand.chunk.chunk_id],
                               vec_by_id[s.chunk.chunk_id])
                        for s in selected)
                score = (mmr_lambda * cand.score
                         - (1 - mmr_lambda) * redundancy)
                if best_score is None or score > best_score:
                    best, best_score = cand, score
            selected.append(best)
            candidates.remove(best)
        return selected
