"""Local web server for the Live Chatbot UI."""

from __future__ import annotations

import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from chatbot_engine import LiveChatbot, run_demo

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_OUTPUT_PATH = BASE_DIR / "sample_output.txt"

BOT = LiveChatbot()
run_demo(BOT, save_path=SAMPLE_OUTPUT_PATH)


class ChatbotHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_bytes(self, content: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(data, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if index_file.exists():
                self._send_bytes(index_file.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send_bytes(b"index.html not found", "text/plain; charset=utf-8", status=404)
            return

        if path == "/api/info":
            self._send_json(BOT.info())
            return

        if path == "/output":
            text = SAMPLE_OUTPUT_PATH.read_text(encoding="utf-8") if SAMPLE_OUTPUT_PATH.exists() else run_demo(BOT, SAMPLE_OUTPUT_PATH)
            html = (
                "<!doctype html><html><head><meta charset='utf-8'><title>Live Chatbot Output</title>"
                "<style>body{background:#0f172a;color:#e2e8f0;font-family:ui-monospace,Consolas,monospace;"
                "padding:24px;line-height:1.6}a{color:#38bdf8}pre{background:#1e293b;padding:20px;"
                "border-radius:12px;overflow:auto;border:1px solid #334155}</style></head><body>"
                "<p><a href='/'>&larr; Back to Live Chatbot</a></p>"
                f"<h2>Saved Sample Output</h2><pre>{text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}</pre>"
                "</body></html>"
            )
            self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/health":
            self._send_json({"status": "ok", "engine": BOT.engine_name})
            return

        candidate = (STATIC_DIR / path.lstrip("/")).resolve()
        if str(candidate).startswith(str(STATIC_DIR.resolve())) and candidate.is_file():
            ctype = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
            self._send_bytes(candidate.read_bytes(), ctype)
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/chat":
            self._send_json({"error": "Not found"}, status=404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            message = str(payload.get("message", "")).strip()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON request: {exc}"}, status=400)
            return

        result = BOT.get_response(message)
        self._send_json(result)


def main() -> None:
    env_port = os.environ.get("PORT")
    default_host = "0.0.0.0" if env_port else "127.0.0.1"
    host = os.environ.get("CHATBOT_HOST", default_host)
    port = int(env_port or os.environ.get("CHATBOT_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), ChatbotHandler)
    print(f"Live Chatbot server running at http://{host}:{port}")
    print(f"Sample output view:         http://{host}:{port}/output")
    print(f"Engine:                     {BOT.engine_name}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
