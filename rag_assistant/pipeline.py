"""End-to-end pipeline: ingest -> index -> retrieve -> cited answer."""
from __future__ import annotations

from pathlib import Path

from .answering import Answer, compose_answer, llm_answer
from .chunking import chunk_text, load_documents
from .retrieval import RetrievedChunk, VectorStore

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


class RagAssistant:
    def __init__(self) -> None:
        self.store = VectorStore()

    def ingest_directory(self, directory: str | Path) -> int:
        return self.store.add(load_documents(directory))

    def ingest_text(self, source: str, text: str) -> int:
        return self.store.add(chunk_text(source, text))

    def load_sample_data(self) -> int:
        return self.ingest_directory(SAMPLE_DIR)

    def retrieve(self, question: str, top_k: int = 4,
                 metadata_filter: dict | None = None,
                 use_mmr: bool = False) -> list[RetrievedChunk]:
        return self.store.search(question, top_k=top_k,
                                 metadata_filter=metadata_filter,
                                 use_mmr=use_mmr)

    def ask(self, question: str, top_k: int = 4,
            metadata_filter: dict | None = None,
            use_mmr: bool = False, use_llm: bool = False) -> Answer:
        retrieved = self.retrieve(question, top_k, metadata_filter, use_mmr)
        if use_llm:
            answer = llm_answer(question, retrieved)
            if answer is not None:
                return answer
        return compose_answer(question, retrieved)
