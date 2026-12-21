import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
MAX_BODY_BYTES = 25 * 1024 * 1024  # 25 MB max per audio chunk request
RATE_LIMIT_WINDOW_SEC = 60
RATE_LIMIT_MAX_REQ = 60  # requests per IP per minute

MODEL_RE = re.compile(r"^gemini-[a-zA-Z0-9._-]+$")
_ip_hits: dict[str, deque[float]] = defaultdict(deque)


def is_rate_limited(ip: str) -> bool:
    now = time.time()
    q = _ip_hits[ip]
    cutoff = now - RATE_LIMIT_WINDOW_SEC
    while q and q[0] < cutoff:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX_REQ:
        return True
    q.append(now)
    return False


class LinguaVoiceHandler(BaseHTTPRequestHandler):
    server_version = "LinguaVoice/1.0"

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {self.address_string()} {format % args}")

    def _send_json(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _send_index(self) -> None:
        if not INDEX_HTML.exists():
            self._send_json(404, {"error": {"message": "index.html not found."}})
            return
        body = INDEX_HTML.read_bytes()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _client_ip(self) -> str:
        forwarded = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        return forwarded or self.client_address[0]

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/config":
            self._send_json(
                200,
                {
                    "hasServerKey": bool(GEMINI_API_KEY),
                    "defaultModel": DEFAULT_MODEL,
                    "defaultTtsModel": DEFAULT_TTS_MODEL,
                },
            )
            return
        if path == "/healthz":
            self._send_json(200, {"ok": True})
            return
        if path in ("/", "/index.html") or not path.startswith("/api/"):
            self._send_index()
            return
        self._send_json(404, {"error": {"message": "Not found."}})

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path != "/api/gemini":
            self._send_json(404, {"error": {"message": "Not found."}})
            return

        if is_rate_limited(self._client_ip()):
            self._send_json(
                429,
                {"error": {"message": "Too many requests. Please wait a minute and try again."}},
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0

        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(
                400,
                {"error": {"message": "Invalid or oversized request payload (max 25 MB)."}},
            )
            return

        try:
            raw_body = self.rfile.read(content_length)
            req_data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": {"message": "Invalid JSON body."}})
            return

        model = str(req_data.get("model") or DEFAULT_MODEL).strip()
        payload = req_data.get("payload")
        if not MODEL_RE.match(model):
            self._send_json(400, {"error": {"message": f"Invalid model name: {model}"}})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": {"message": "Missing payload object."}})
            return

        override_key = (self.headers.get("X-Gemini-Key") or "").strip()
        api_key = override_key or GEMINI_API_KEY
        if not api_key:
            self._send_json(
                500,
                {
                    "error": {
                        "message": "GEMINI_API_KEY is not configured on the server. Add it in Render Environment Variables."
                    }
                },
            )
            return

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model, safe='')}:generateContent"
            f"?key={urllib.parse.quote(api_key, safe='')}"
        )
        upstream_req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(upstream_req, timeout=120) as resp:
                resp_bytes = resp.read()
                status = resp.status
                ctype = resp.headers.get("Content-Type", "application/json; charset=utf-8")
        except urllib.error.HTTPError as err:
            resp_bytes = err.read() or json.dumps({"error": {"message": str(err)}}).encode("utf-8")
            status = err.code
            ctype = err.headers.get("Content-Type", "application/json; charset=utf-8")
        except Exception as err:
            self._send_json(502, {"error": {"message": f"Upstream Gemini error: {err}"}})
            return

        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(resp_bytes)
        except BrokenPipeError:
            pass


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), LinguaVoiceHandler)
    key_state = "configured" if GEMINI_API_KEY else "NOT set"
    print(f"LinguaVoice server listening on 0.0.0.0:{port} (GEMINI_API_KEY: {key_state})")
    server.serve_forever()


if __name__ == "__main__":
    main()
