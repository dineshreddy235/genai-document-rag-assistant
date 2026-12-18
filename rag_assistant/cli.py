"""Command-line interface: demo, ask, eval, serve."""
from __future__ import annotations

import argparse
import json

from . import evaluation
from .api import serve
from .pipeline import RagAssistant

DEMO_QUESTIONS = [
    "How many days of paid time off do employees get?",
    "What was the sample company's revenue growth?",
    "What is the support response time for critical issues?",
    "What is the capital of France?",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag_assistant",
        description="Enterprise Document RAG Assistant (offline by default)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="run demo questions over the sample docs")
    ask = sub.add_parser("ask", help="ask one question over the sample docs")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=4)
    ask.add_argument("--llm", action="store_true",
                     help="use OpenAI-compatible LLM if OPENAI_API_KEY set")
    sub.add_parser("eval", help="run the evaluation harness")
    serve_cmd = sub.add_parser("serve", help="start the HTTP API")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "eval":
        evaluation.main()
        return 0
    if args.command == "serve":
        serve(args.host, args.port).serve_forever()
        return 0

    assistant = RagAssistant()
    chunks = assistant.load_sample_data()
    print(f"Indexed {chunks} chunks from sample documents.\n")
    questions = DEMO_QUESTIONS if args.command == "demo" else [args.question]
    for question in questions:
        answer = assistant.ask(question,
                               top_k=getattr(args, "top_k", 4),
                               use_llm=getattr(args, "llm", False))
        print(f"Q: {question}")
        print(f"A: {answer.answer}")
        print(f"   citations={answer.citations} "
              f"abstained={answer.abstained} "
              f"top_score={answer.top_score:.4f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
