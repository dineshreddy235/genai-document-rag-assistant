"""Citation-grounded answering with abstention.

Default mode is extractive and fully offline: answer sentences are selected
from retrieved chunks and every sentence carries a [source:chunk] citation,
so nothing in the answer can be hallucinated. If the best retrieval score is
below a threshold the assistant abstains instead of guessing.

Optional LLM mode: if OPENAI_API_KEY is set, the same retrieved context is
sent to an OpenAI-compatible chat endpoint with instructions to answer only
from the context and cite every claim. It is never required.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

from .embeddings import tokenize
from .retrieval import RetrievedChunk

ABSTAIN_MESSAGE = ("I don't have enough evidence in the provided "
                   "documents to answer that.")
DEFAULT_THRESHOLD = 0.08
SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]")


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    top_score: float = 0.0
    mode: str = "extractive"

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.answer,
                "citations": self.citations, "abstained": self.abstained,
                "top_score": round(self.top_score, 4), "mode": self.mode}


def compose_answer(question: str, retrieved: list[RetrievedChunk],
                   threshold: float = DEFAULT_THRESHOLD,
                   max_sentences: int = 3) -> Answer:
    top_score = retrieved[0].score if retrieved else 0.0
    if not retrieved or top_score < threshold:
        return Answer(question, ABSTAIN_MESSAGE, [], True, top_score)

    q_terms = set(tokenize(question))
    # Coverage gate: a single common word (e.g. "year") can produce a high
    # cosine score for an out-of-scope question. Require the top chunk to
    # cover at least a third of the question's content terms.
    if len(q_terms) > 1:
        covered = q_terms & set(tokenize(retrieved[0].chunk.text))
        if len(covered) / len(q_terms) < 0.34:
            return Answer(question, ABSTAIN_MESSAGE, [], True, top_score)
    candidates: list[tuple[float, str, str]] = []
    for item in retrieved:
        for sentence in SENTENCE_RE.findall(item.chunk.text):
            sentence = sentence.strip()
            if len(sentence) < 15:
                continue
            overlap = len(q_terms & set(tokenize(sentence)))
            # Require at least two matching content terms for longer
            # questions, so a stray shared word cannot enter the answer.
            if overlap < (2 if len(q_terms) >= 3 else 1):
                continue
            score = overlap + item.score
            candidates.append((score, sentence, item.chunk.chunk_id))
    if not candidates:
        return Answer(question, ABSTAIN_MESSAGE, [], True, top_score)

    candidates.sort(key=lambda c: c[0], reverse=True)
    chosen, seen = [], set()
    for _, sentence, chunk_id in candidates:
        if sentence in seen:
            continue
        seen.add(sentence)
        chosen.append((sentence, chunk_id))
        if len(chosen) >= max_sentences:
            break

    text = " ".join(f"{s} [{cid}]" for s, cid in chosen)
    citations = sorted({cid for _, cid in chosen})
    return Answer(question, text, citations, False, top_score)


def llm_answer(question: str, retrieved: list[RetrievedChunk],
               threshold: float = DEFAULT_THRESHOLD) -> Answer | None:
    """Optional OpenAI-compatible generation. None if no API key is set."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    top_score = retrieved[0].score if retrieved else 0.0
    if not retrieved or top_score < threshold:
        return Answer(question, ABSTAIN_MESSAGE, [], True, top_score,
                      mode="llm")
    context = "\n\n".join(f"[{r.chunk.chunk_id}] {r.chunk.text}"
                          for r in retrieved)
    payload = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {"role": "system", "content":
             "Answer only from the provided context. Cite every claim with "
             "its [source:chunk] marker. If the context is insufficient, "
             f"reply exactly: {ABSTAIN_MESSAGE}"},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0,
    }
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    request = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read())
    text = data["choices"][0]["message"]["content"].strip()
    citations = sorted(set(re.findall(r"\[([^\]]+:\d+)\]", text)))
    return Answer(question, text, citations,
                  text.startswith("I don't have enough"), top_score,
                  mode="llm")
