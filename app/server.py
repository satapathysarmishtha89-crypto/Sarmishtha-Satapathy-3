"""Zero-dependency HTTP server serving the REST API and interactive web dashboard."""

from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from app.assistant import GroundedAssistant
from app.config import DEFAULT_EVAL_RESULTS_DIR, AssistantConfig

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_handler(
    assistant: GroundedAssistant,
    eval_results_path: Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to an assistant instance."""
    results_file = eval_results_path or (DEFAULT_EVAL_RESULTS_DIR / "latest.json")

    class AssistantHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server logs concise during normal runs and tests.
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _serve_static(self, rel_path: str) -> None:
            safe_rel = rel_path.lstrip("/") or "index.html"
            target = (STATIC_DIR / safe_rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "kb": assistant.kb_summary()})
                return

            if path == "/api/knowledge-base":
                sections = [
                    {
                        "section_id": c.section_id,
                        "doc_id": c.doc_id,
                        "doc_title": c.doc_title,
                        "title": c.title,
                        "category": c.category,
                        "version": c.version,
                        "content": c.content,
                    }
                    for c in assistant.retriever.chunks
                ]
                self._send_json(HTTPStatus.OK, {"sections": sections})
                return

            if path == "/api/eval-results":
                if not results_file.is_file():
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "No evaluation results yet. Run `python -m evals.run_eval`."},
                    )
                    return
                data = json.loads(results_file.read_text(encoding="utf-8"))
                self._send_json(HTTPStatus.OK, data)
                return

            if path.startswith("/api/session/"):
                sid = path.rsplit("/", 1)[-1]
                ledger = assistant.get_session(sid)
                self._send_json(HTTPStatus.OK, ledger.to_dict())
                return

            if path == "/":
                self._serve_static("index.html")
                return

            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(min(length, 32768))
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            query = payload.get("query")
            if not isinstance(query, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'query' string is required"})
                return

            session_id = payload.get("session_id")
            if session_id is not None and not isinstance(session_id, str):
                session_id = None

            resp = assistant.ask(query, session_id=session_id)
            ledger = assistant.get_session(resp.session_id)
            body = resp.to_dict()
            body["session"] = ledger.to_dict()
            self._send_json(HTTPStatus.OK, body)

    return AssistantHandler


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the local HTTP server."""
    assistant = GroundedAssistant(AssistantConfig.from_env())
    server = ThreadingHTTPServer((host, port), create_handler(assistant))
    print(f"Northstar Grounded Assistant running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    run_server(host=host, port=port)
