"""Integration tests for the stdlib HTTP API server."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from app.assistant import GroundedAssistant
from app.server import create_handler


def test_server_health_and_chat_endpoints() -> None:
    assistant = GroundedAssistant()
    server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(assistant))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["kb"]["documents"] == 6

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat",
            data=json.dumps({"query": "What is the Pro monthly price?", "session_id": "http-t"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["action"] == "answer"
            assert "$99/month" in body["answer"]
            assert body["session"]["turns"] == 1
            assert body["usage"]["total_tokens"] > 0

        with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Northstar Cloud" in html
    finally:
        server.shutdown()
        server.server_close()
