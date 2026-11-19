"""Private loopback transport for the desktop controls. No external services."""
from __future__ import annotations

from concurrent.futures import TimeoutError
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import parse_qs, urlsplit


_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src 'self' blob: data:; connect-src 'self'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'none'")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 16

    def __init__(self, bridge):
        self.bridge = bridge
        self.slots = threading.BoundedSemaphore(12)
        super().__init__(("127.0.0.1", 0), _Handler)

    def get_request(self):
        request, address = super().get_request()
        request.settimeout(4)
        return request, address

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def handle_error(self, request, address):
        # Browser navigation/close can drop sockets. Never log frame data, paths,
        # capability tokens, or request headers into the camera application's log.
        pass


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "EyeTrack"
    sys_version = ""

    def log_message(self, *_args):
        pass

    @property
    def bridge(self):
        return self.server.bridge

    def _reply(self, status, body=b"", kind="application/json", *, headers=None, close=False):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if close:
            self.close_connection = True
            self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _json(self, status, payload, *, close=False):
        self._reply(status, json.dumps(payload, allow_nan=False).encode("utf-8"), close=close)

    def _trusted_host(self):
        if self.headers.get("Host") != self.bridge.authority:
            self._json(403, {"error": "Invalid local host"}, close=True)
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin != self.bridge.origin:
            self._json(403, {"error": "Cross-origin requests are not allowed"}, close=True)
            return False
        return True

    def _authenticate(self):
        if not self._trusted_host():
            return False
        authorization = self.headers.get("Authorization", "")
        with self.bridge._lock:
            valid = hmac.compare_digest(authorization.encode("utf-8"), ("Bearer " + self.bridge._token).encode("ascii"))
        if not valid:
            self._json(401, {"error": "Open these controls from the EyeTrack launcher."}, close=True)
        return valid

    def do_GET(self):
        if not self._trusted_host():
            return
        parsed = urlsplit(self.path)
        if parsed.path in _ASSETS:
            body, kind = self.bridge.assets[parsed.path]
            self._reply(200, body, kind)
            return
        if parsed.path == "/favicon.ico":
            self._reply(204)
            return
        if not self._authenticate():
            return
        if parsed.path == "/api/state":
            with self.bridge._lock:
                self.bridge._last_seen = time.monotonic()
            self._reply(200, self.bridge.controller.state_bytes())
            return
        if parsed.path in ("/api/frame/right_eye", "/api/frame/left_eye",
                           "/api/frame/world"):
            query = parse_qs(parsed.query, max_num_fields=5)
            runtime_id = query.get("runtime_id", [""])[0]
            role = parsed.path.rsplit("/", 1)[1]
            packet = self.bridge.controller.frame(role, runtime_id)
            # A reconnect can rotate credentials while an image is being encoded.
            with self.bridge._lock:
                still_authorized = hmac.compare_digest(
                    self.headers.get("Authorization", "").encode("utf-8"),
                    ("Bearer " + self.bridge._token).encode("ascii"))
            if not still_authorized:
                self._json(401, {"error": "Camera session changed."})
            elif packet is None:
                self._reply(204)
            else:
                png, metadata = packet
                if (query.get("after", [""])[0] == str(metadata["sequence"]) and
                    query.get("generation", [""])[0] == str(metadata["generation"])):
                    self._reply(204)
                else:
                    self._reply(200, png, "image/png", headers={
                        "X-EyeTrack-Frame": json.dumps(metadata, allow_nan=False, separators=(",", ":"))})
            return
        self._json(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if not self._authenticate():
            return
        if self.path not in ("/api/control", "/api/client"):
            self._json(404, {"error": "Unknown endpoint"}, close=True)
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
            self._json(415, {"error": "Expected JSON"}, close=True)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096 or self.headers.get("Transfer-Encoding"):
                self._json(413, {"error": "Command is too large or incomplete"}, close=True)
                return
            body = self.rfile.read(length)
            if len(body) != length:
                self._json(400, {"error": "Incomplete command"}, close=True)
                return
            command = json.loads(body, parse_constant=lambda _value: (_ for _ in ()).throw(ValueError()))
            if not isinstance(command, dict):
                raise ValueError()
        except (ValueError, UnicodeError):
            self._json(400, {"error": "Malformed command"}, close=True)
            return
        if self.path == "/api/client":
            if set(command) != {"closing"} or type(command["closing"]) is not bool:
                self._json(400, {"error": "Invalid client state"})
                return
            with self.bridge._lock:
                self.bridge._closing_at = time.monotonic() if command["closing"] else None
            self._json(200, {"ok": True})
            return
        future = self.bridge.controller.submit(command)
        try:
            # Calibration may spend ~7 s acquiring blink-verified fiducials;
            # every other command resolves in well under a second.
            result = future.result(timeout=12 if command.get("action") == "calibrate" else 3)
            if result.pop("rotate_token", False):
                with self.bridge._lock:
                    self.bridge._token = secrets.token_urlsafe(32)
                    result["token"] = self.bridge._token
            self._json(200, result)
        except TimeoutError:
            future.cancel()
            self._json(503, {"error": "The camera controls are still busy. Please wait."})
        except (ValueError, RuntimeError) as error:
            self._json(409, {"error": str(error)})

    def do_OPTIONS(self):
        self._reply(403, close=True)


class LocalUiServer:
    def __init__(self, controller, *, asset_directory=None):
        self.controller = controller
        root = Path(asset_directory) if asset_directory else Path(__file__).with_name("web")
        self.assets = {url: ((root / filename).read_bytes(), kind)
                       for url, (filename, kind) in _ASSETS.items()}
        self._token = secrets.token_urlsafe(32)
        self._lock = threading.Lock()
        self._last_seen = 0.0
        self._closing_at = None
        self._started_at = time.monotonic()
        self.server = _Server(self)
        self.authority = f"127.0.0.1:{self.server.server_address[1]}"
        self.origin = f"http://{self.authority}"
        self.thread = None

    @property
    def launch_url(self):
        with self._lock:
            return f"{self.origin}/#session={self._token}"

    @property
    def client_closed(self):
        with self._lock:
            return (self._closing_at is not None and self._last_seen <= self._closing_at and
                    time.monotonic() - self._closing_at >= 3)

    @property
    def client_stale(self):
        """A connected window went silent (killed browser, crashed tab). The
        budget must exceed Chromium's intensive-throttling clamp on hidden tabs
        (~60s poll gaps) so a backgrounded window is not mistaken for a dead one."""
        with self._lock:
            return self._last_seen > 0 and time.monotonic() - self._last_seen > 90

    @property
    def client_never_connected(self):
        """The launch did not produce a connected controls window."""
        with self._lock:
            return self._last_seen == 0 and time.monotonic() - self._started_at > 45

    def start(self):
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.1),
            name="eyetrack-ui-http", daemon=True)
        self.thread.start()

    def close(self):
        if self.thread is not None:
            self.server.shutdown()
            self.thread.join()
        self.server.server_close()
