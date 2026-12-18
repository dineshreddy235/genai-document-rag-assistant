"""Tests — run with: python -m unittest discover -s tests -v
(also collectable by pytest if installed; no third-party deps required)."""
import json
import os
import threading
import unittest
import urllib.request
from unittest import mock

from rag_assistant.answering import ABSTAIN_MESSAGE, compose_answer, llm_answer
from rag_assistant.api import make_handler
from rag_assistant.chunking import chunk_text, clean_text
from rag_assistant.embeddings import TfidfEmbedder, cosine, tokenize
from rag_assistant.evaluation import precision_recall_mrr, run_evaluation
from rag_assistant.pipeline import RagAssistant
from http.server import ThreadingHTTPServer


class TestChunking(unittest.TestCase):
    def test_overlap_and_metadata(self):
        text = " ".join(f"word{i}" for i in range(300))
        chunks = chunk_text("doc.txt", text, chunk_size=200, overlap=50)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "doc.txt:0")
        self.assertEqual(chunks[0].source, "doc.txt")
        self.assertLess(chunks[1].start, chunks[0].end)  # overlap exists

    def test_empty_text(self):
        self.assertEqual(chunk_text("doc.txt", "   \n\n "), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("doc.txt", "hello world", chunk_size=100, overlap=100)

    def test_clean_text(self):
        self.assertEqual(clean_text("a\r\n\r\n\r\nb  c"), "a\n\nb c")


class TestEmbeddings(unittest.TestCase):
    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is the Revenue?"), ["revenue"])

    def test_cosine_identical_is_one(self):
        emb = TfidfEmbedder().fit(["revenue growth report", "paid time off"])
        vec = emb.embed("revenue growth")
        self.assertAlmostEqual(cosine(vec, vec), 1.0, places=6)

    def test_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            TfidfEmbedder().embed("hello")


class TestRetrievalAndAnswering(unittest.TestCase):
    def setUp(self):
        self.assistant = RagAssistant()
        self.assistant.load_sample_data()

    def test_retrieval_ranks_expected_source_first(self):
        results = self.assistant.retrieve(
            "How many days of paid time off do employees get?", top_k=3)
        self.assertEqual(results[0].chunk.source, "company_policy.txt")
        self.assertGreater(results[0].score, 0)

    def test_metadata_filter(self):
        results = self.assistant.retrieve(
            "revenue growth", top_k=3,
            metadata_filter={"source": "sample_sec_filing_excerpt.txt"})
        self.assertTrue(results)
        self.assertTrue(all(r.chunk.source ==
                            "sample_sec_filing_excerpt.txt"
                            for r in results))

    def test_mmr_returns_top_k_distinct(self):
        results = self.assistant.retrieve(
            "paid time off remote work policy", top_k=3, use_mmr=True)
        ids = [r.chunk.chunk_id for r in results]
        self.assertEqual(len(ids), 3)
        self.assertEqual(len(set(ids)), 3)

    def test_answer_has_citations(self):
        answer = self.assistant.ask(
            "How many days of paid time off do full-time employees receive?")
        self.assertFalse(answer.abstained)
        self.assertIn("20 days", answer.answer)
        self.assertTrue(answer.citations)
        for citation in answer.citations:
            self.assertIn(f"[{citation}]", answer.answer)

    def test_abstains_out_of_scope(self):
        answer = self.assistant.ask("What is the capital of France?")
        self.assertTrue(answer.abstained)
        self.assertEqual(answer.answer, ABSTAIN_MESSAGE)
        self.assertEqual(answer.citations, [])

    def test_abstains_on_single_common_word_match(self):
        # "year" appears in the docs, but the question is out of scope.
        answer = self.assistant.ask(
            "Who won the football championship last year?")
        self.assertTrue(answer.abstained)

    def test_compose_answer_empty_retrieval_abstains(self):
        self.assertTrue(compose_answer("anything", []).abstained)

    def test_llm_mode_disabled_without_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(llm_answer("q", []))


class TestEvaluation(unittest.TestCase):
    def test_metric_calculation(self):
        p, r, m = precision_recall_mrr(["a.txt", "b.txt", "a.txt"], {"a.txt"})
        self.assertAlmostEqual(p, 2 / 3)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(m, 1.0)
        p, r, m = precision_recall_mrr(["b.txt", "a.txt"], {"a.txt"})
        self.assertAlmostEqual(m, 0.5)

    def test_evaluation_harness_on_sample_data(self):
        assistant = RagAssistant()
        assistant.load_sample_data()
        questions = [
            {"question": "How many days of paid time off do employees get?",
             "expected_sources": ["company_policy.txt"], "answerable": True},
            {"question": "What is the capital of France?",
             "expected_sources": [], "answerable": False},
        ]
        results = run_evaluation(assistant, questions, top_k=3)
        self.assertEqual(results["recall_at_k"], 1.0)
        self.assertEqual(results["citation_coverage"], 1.0)
        self.assertEqual(results["abstention_accuracy"], 1.0)


class TestApi(unittest.TestCase):
    def setUp(self):
        self.assistant = RagAssistant()
        self.assistant.load_sample_data()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                          make_handler(self.assistant))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _post(self, path, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read())

    def test_health(self):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/health", timeout=5) as resp:
            data = json.loads(resp.read())
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["chunks_indexed"], 0)

    def test_ask_and_ingest(self):
        data = self._post("/ask", {"question":
                                   "How much does the Growth plan cost?"})
        self.assertIn("99 dollars", data["answer"])
        self.assertTrue(data["citations"])
        added = self._post("/ingest", {"documents": [
            {"source": "extra.txt",
             "text": "The office gym opens at 6am every weekday morning."}]})
        self.assertGreaterEqual(added["chunks_added"], 1)
        data = self._post("/ask", {"question": "When does the office gym open?"})
        self.assertIn("6am", data["answer"])


if __name__ == "__main__":
    unittest.main()
