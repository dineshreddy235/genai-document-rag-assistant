"""Evaluation harness: retrieval quality, citations and abstention.

Metrics (over the labelled set in eval/questions.json):
- Precision@k / Recall@k / MRR: expected source document in retrieved top-k
  (answerable questions only).
- Citation coverage: share of answered answerable questions whose answer
  carries at least one citation.
- Abstention accuracy: share of unanswerable questions correctly abstained.
"""
from __future__ import annotations

import json
from pathlib import Path

from .pipeline import RagAssistant

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def precision_recall_mrr(retrieved_sources: list[str],
                         expected: set[str]) -> tuple[float, float, float]:
    if not retrieved_sources or not expected:
        return 0.0, 0.0, 0.0
    hits = [s for s in retrieved_sources if s in expected]
    precision = len(hits) / len(retrieved_sources)
    recall = len(set(hits)) / len(expected)
    mrr = 0.0
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in expected:
            mrr = 1.0 / rank
            break
    return precision, recall, mrr


def run_evaluation(assistant: RagAssistant, questions: list[dict],
                   top_k: int = 3) -> dict:
    rows = []
    precisions, recalls, mrrs = [], [], []
    answered_with_citation = answered = 0
    unanswerable = correct_abstentions = 0
    for item in questions:
        retrieved = assistant.retrieve(item["question"], top_k=top_k)
        sources = [r.chunk.source for r in retrieved]
        answer = assistant.ask(item["question"], top_k=top_k)
        row = {"question": item["question"],
               "expected_sources": item.get("expected_sources", []),
               "retrieved_sources": sources,
               "abstained": answer.abstained,
               "citations": answer.citations}
        if item.get("answerable", True):
            p, r, m = precision_recall_mrr(
                sources, set(item.get("expected_sources", [])))
            precisions.append(p); recalls.append(r); mrrs.append(m)
            row.update({"precision_at_k": round(p, 4),
                        "recall_at_k": round(r, 4), "mrr": round(m, 4)})
            if not answer.abstained:
                answered += 1
                if answer.citations:
                    answered_with_citation += 1
        else:
            unanswerable += 1
            if answer.abstained:
                correct_abstentions += 1
        rows.append(row)

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "top_k": top_k,
        "questions": len(questions),
        "answerable": len(precisions),
        "unanswerable": unanswerable,
        "precision_at_k": mean(precisions),
        "recall_at_k": mean(recalls),
        "mrr": mean(mrrs),
        "citation_coverage": (round(answered_with_citation / answered, 4)
                              if answered else 0.0),
        "abstention_accuracy": (round(correct_abstentions / unanswerable, 4)
                                if unanswerable else 0.0),
        "rows": rows,
    }


def main() -> dict:
    assistant = RagAssistant()
    assistant.load_sample_data()
    questions = json.loads((EVAL_DIR / "questions.json").read_text())
    results = run_evaluation(assistant, questions)
    (EVAL_DIR / "results.json").write_text(json.dumps(results, indent=2))
    summary = {k: v for k, v in results.items() if k != "rows"}
    print(json.dumps(summary, indent=2))
    return results


if __name__ == "__main__":
    main()
