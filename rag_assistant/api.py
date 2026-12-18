"""HTTP API using only the standard library (http.server).

Endpoints:
  GET  /health  -> {"status": "ok", "chunks_indexed": N}
  POST /ingest  -> {"documents": [{"source": "a.txt", "text": "..."}]}
  POST /ask     -> {"question": "...", "top_k": 4}

A FastAPI version would expose the same three routes; keeping the default
dependency-free means reviewers can run it with a stock Python install.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .pipeline import RagAssistant


def make_handler(assistant: RagAssistant):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self):  # noqa: N802 - http.server API
            if self.path == "/health":
                self._send(200, {"status": "ok",
                                 "chunks_indexed": len(assistant.store)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            try:
                data = self._body()
                if self.path == "/ingest":
                    added = 0
                    for doc in data.get("documents", []):
                        added += assistant.ingest_text(doc["source"],
                                                       doc["text"])
                    self._send(200, {"chunks_added": added,
                                     "chunks_indexed": len(assistant.store)})
                elif self.path == "/ask":
                    question = (data.get("question") or "").strip()
                    if not question:
                        self._send(400, {"error": "question is required"})
                        return
                    answer = assistant.ask(
                        question, top_k=int(data.get("top_k", 4)),
                        metadata_filter=data.get("metadata_filter"),
                        use_mmr=bool(data.get("use_mmr", False)))
                    self._send(200, answer.to_dict())
                else:
                    self._send(404, {"error": "not found"})
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, *args):  # keep test/demo output clean
            pass

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000,
          load_sample: bool = True) -> ThreadingHTTPServer:
    assistant = RagAssistant()
    if load_sample:
        assistant.load_sample_data()
    server = ThreadingHTTPServer((host, port), make_handler(assistant))
    print(f"Serving on http://{host}:{port} "
          f"({len(assistant.store)} chunks indexed)")
    return server


if __name__ == "__main__":
    serve().serve_forever()
