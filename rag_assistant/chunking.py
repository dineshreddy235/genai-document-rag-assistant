"""Document loading and chunking with source metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Chunk:
    source: str
    chunk_id: str
    text: str
    start: int
    end: int

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(source: str, text: str, chunk_size: int = 500,
               overlap: int = 100) -> list[Chunk]:
    """Split text into overlapping chunks, preferring word boundaries.

    Offsets refer to positions in the cleaned text, so a citation can be
    traced back to the exact span it came from.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    cleaned = clean_text(text)
    if not cleaned:
        return []
    chunks: list[Chunk] = []
    start = 0
    idx = 0
    n = len(cleaned)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Back up to the last whitespace so we do not cut a word.
            boundary = cleaned.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(Chunk(source=source,
                                chunk_id=f"{source}:{idx}",
                                text=piece, start=start, end=end))
            idx += 1
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_documents(directory: str | Path) -> list[Chunk]:
    """Load every .txt/.md file in a directory (non-recursive), sorted."""
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"document directory not found: {directory}")
    chunks: list[Chunk] = []
    for file in sorted(path.iterdir()):
        if file.suffix.lower() in {".txt", ".md"} and file.is_file():
            chunks.extend(chunk_text(file.name,
                                     file.read_text(encoding="utf-8")))
    return chunks
