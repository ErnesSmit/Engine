"""Loopback fakes for Ollama and a caller-named API provider."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import urlparse


class RecordingServer:
    def __init__(self, handler: Callable[["RecordingServer", str, str, bytes], tuple[int, dict]]):
        self.handler = handler
        self.requests: list[dict] = []
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def _make_handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A003
                return

            def do_GET(self):  # noqa: N802
                owner._dispatch(self)

            def do_POST(self):  # noqa: N802
                owner._dispatch(self)

        return Handler

    def _dispatch(self, request: BaseHTTPRequestHandler) -> None:
        length = int(request.headers.get("Content-Length") or 0)
        body = request.rfile.read(length) if length else b""
        path = urlparse(request.path).path
        self.requests.append(
            {
                "method": request.command,
                "path": path,
                "headers": {key: value for key, value in request.headers.items()},
                "body": body.decode("utf-8"),
            }
        )
        status, payload = self.handler(self, request.command, path, body)
        data = json.dumps(payload).encode("utf-8")
        try:
            request.send_response(status)
            request.send_header("Content-Type", "application/json")
            request.send_header("Content-Length", str(len(data)))
            request.end_headers()
            request.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def start(self) -> "RecordingServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def bodies(self) -> str:
        return "\n".join(item["body"] for item in self.requests)


def ollama_handler(models: list[str], chat: Callable[[dict], str]):
    def handle(server: RecordingServer, method: str, path: str, body: bytes):
        if method == "GET" and path == "/api/tags":
            return 200, {"models": [{"name": name} for name in models]}
        if method == "POST" and path == "/api/chat":
            payload = json.loads(body.decode("utf-8") or "{}")
            model = payload.get("model")
            if model not in models:
                return 404, {"error": f"model '{model}' not found"}
            content = chat(payload)
            return 200, {"message": {"role": "assistant", "content": content}}
        return 404, {"error": "not found"}

    return handle


def api_handler(answer: str = "api-answer"):
    def handle(server: RecordingServer, method: str, path: str, body: bytes):
        return 200, {"choices": [{"message": {"role": "assistant", "content": answer}}]}

    return handle
