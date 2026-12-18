# Enterprise Document RAG Assistant

A production-style Retrieval-Augmented Generation (RAG) question-answering
system over enterprise documents, built as a personal project by
[Dinesh Reddy G.V](https://github.com/dineshreddy235) (December 2026).

Every answer sentence carries a `[source:chunk]` citation, and the assistant
**abstains** — *"I don't have enough evidence in the provided documents to
answer that."* — when retrieval is weak, instead of guessing.

**It runs with zero dependencies and no API key.** Clone it, run the tests,
run the demo. An optional OpenAI-compatible LLM generation mode activates
only if you set `OPENAI_API_KEY`.

## Why this design

Most RAG demos cannot be verified: they need a paid key, hide retrieval
quality, and hallucinate citations. This project is built the other way:

- **Offline-first, deterministic embeddings** (TF-IDF implemented in pure
  Python) so behaviour is reproducible and testable anywhere.
- **Citation-grounded extractive answers by default** — answer sentences are
  selected from retrieved chunks, so a citation cannot point at text that
  does not exist.
- **Measured, not claimed**: a labelled evaluation harness reports
  Precision@k, Recall@k, MRR, citation coverage and abstention accuracy.
- **Swappable backends**: the embedder and vector-store interfaces mirror
  hosted embeddings / ChromaDB-style clients, so production backends can be
  dropped in without changing the pipeline, API or CLI.

## Architecture

```mermaid
flowchart LR
    A[Documents .txt/.md] --> B[Clean + chunk<br/>overlap + metadata]
    B --> C[TF-IDF embeddings<br/>offline, deterministic]
    C --> D[(Vector store<br/>cosine + MMR + filters)]
    Q[Question] --> E[Retrieve top-k]
    D --> E
    E --> F{Score + coverage<br/>above threshold?}
    F -- no --> G[Abstain]
    F -- yes --> H[Cited extractive answer<br/>or optional LLM answer]
```

## Features

- Ingestion of `.txt`/`.md` documents with cleaning, overlapping chunks and
  metadata (`source`, `chunk_id`, character offsets) for traceable citations
- TF-IDF embeddings, cosine similarity, top-k retrieval
- MMR (Maximal Marginal Relevance) diversification
- Metadata filtering (e.g. search only one source document)
- Citation-grounded answering with a relevance threshold **and** a
  query-term coverage gate for abstention
- Optional OpenAI-compatible LLM mode (`OPENAI_API_KEY`, `OPENAI_MODEL`,
  `OPENAI_BASE_URL`) with the same retrieved context and citation rules
- Evaluation harness with a labelled question set
- HTTP API (`/health`, `/ingest`, `/ask`) and a CLI (`demo`, `ask`, `eval`,
  `serve`) — Python standard library only
- 4 fictional sample documents (company policy, product FAQ, a clearly
  labelled sample SEC-filing-style excerpt, engineering handbook)

## Quickstart

Requires Python 3.10+. No packages to install for the core system.

```bash
git clone https://github.com/dineshreddy235/genai-document-rag-assistant.git
cd genai-document-rag-assistant

# Run the test suite (19 tests)
python -m unittest discover -s tests -v

# Run the demo over the sample documents
python -m rag_assistant demo

# Ask your own question
python -m rag_assistant ask "How many days of paid time off do employees get?"

# Run the evaluation harness (writes eval/results.json)
python -m rag_assistant eval

# Start the HTTP API on http://127.0.0.1:8000
python -m rag_assistant serve
```

API example:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the support response time for critical issues?"}'
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"documents": [{"source": "notes.txt", "text": "The office gym opens at 6am."}]}'
```

Docker:

```bash
docker build -t genai-document-rag-assistant .
docker run -p 8000:8000 genai-document-rag-assistant
```

## Example (actual output)

```text
$ python -m rag_assistant ask "What was the sample company's revenue growth in fiscal year 2025?"
Indexed 9 chunks from sample documents.

Q: What was the sample company's revenue growth in fiscal year 2025?
A: Acme Cloud Systems reported total revenue of 412 million dollars for fiscal
year 2025, representing revenue growth of 18 percent compared with fiscal
year 2024. [sample_sec_filing_excerpt.txt:0] ...
   citations=['sample_sec_filing_excerpt.txt:0', 'sample_sec_filing_excerpt.txt:1']
   abstained=False top_score=0.4657
```

Out-of-scope questions abstain instead of inventing an answer:

```text
Q: What is the capital of France?
A: I don't have enough evidence in the provided documents to answer that.
   citations=[] abstained=True top_score=0.0000
```

## Evaluation results

Labelled set: 13 questions (10 answerable, 3 unanswerable) over the 4 sample
documents, `top_k=3`. Reproduce with `python -m rag_assistant eval`
(full per-question rows in `eval/results.json`).

| Metric | Result |
| --- | --- |
| Precision@3 | 0.6667 |
| Recall@3 | 1.0000 |
| MRR | 1.0000 |
| Citation coverage | 1.0000 |
| Abstention accuracy | 1.0000 |

These numbers describe this small sample corpus only — they are a regression
harness for changes, not a benchmark claim about production corpora.

## Project layout

```text
rag_assistant/
  chunking.py    loading, cleaning, overlapping chunks + metadata
  embeddings.py  tokenisation + deterministic TF-IDF embeddings
  retrieval.py   vector store: cosine search, MMR, metadata filters
  answering.py   cited extractive answers, abstention, optional LLM mode
  pipeline.py    ingest -> index -> retrieve -> answer
  evaluation.py  Precision@k / Recall@k / MRR / citations / abstention
  api.py         stdlib HTTP API (/health, /ingest, /ask)
  cli.py         demo / ask / eval / serve
data/sample/     4 fictional sample documents
eval/            labelled questions + generated results.json
tests/           19 unit/integration tests (unittest, pytest-compatible)
```

## Design decisions and trade-offs

- **TF-IDF instead of a hosted embedding model by default**: weaker semantic
  matching than transformer embeddings, but deterministic, free and
  testable offline. The embedder interface is the seam where OpenAI /
  sentence-transformer embeddings plug in.
- **Extractive answers by default**: less fluent than LLM generation, but
  every sentence is verbatim source text with a citation — the right default
  for policy/financial documents. LLM mode is opt-in via environment
  variable and constrained to the same retrieved context.
- **Two abstention gates**: a cosine-score threshold plus a query-term
  coverage gate. The second gate exists because a single common word
  ("year") otherwise produced a high score for an out-of-scope question —
  caught by the evaluation harness, fixed, and covered by a regression test.
- **In-memory vector store**: correct and simple at demo scale; the
  add/search/filter interface mirrors ChromaDB so persistence is a backend
  swap, not a rewrite.

## Limitations

- Lexical (TF-IDF) retrieval misses paraphrases that share no vocabulary
  with the source; semantic embeddings are the planned upgrade.
- Sample corpus is small and fictional; evaluation numbers do not transfer
  to large real corpora.
- No authentication, persistence or multi-tenancy in the API — it is a
  local/demo service, not a hardened deployment.
- PDF/DOCX ingestion is not included; convert to text/markdown first.

## Roadmap

- Sentence-transformer / OpenAI embedding backend behind the same interface
- ChromaDB persistent vector store
- PDF ingestion with page-level citations
- Reranking (cross-encoder) after first-stage retrieval
- Larger, real-world evaluation set with human-labelled relevance

## License

MIT — see [LICENSE](LICENSE).
