"""Read-only workspace inspector bound to IPv4 loopback.

Every GET request must match the expected Host header and present the
random token for this run. The page loads no external resources.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from lavett.store import handle_for
from lavett.util import human_bytes, iso


def _storage(memory) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, path in (("database", memory.db_path), ("write-ahead log", Path(str(memory.db_path) + "-wal")),
                        ("Lavett 0.1 store (left untouched)", memory.ws.legacy_db)):
        if path.exists():
            out[label] = human_bytes(path.stat().st_size)
    if memory.db_path.exists():
        counts = memory.store.counts()
        out["content (exact, deduplicated)"] = human_bytes(counts["content_bytes"])
        out["content as stored (compressed)"] = human_bytes(counts["stored_bytes"])
        out["chunks indexed"] = counts["chunks"]
        out["vectors"] = counts["vectors"]
        out["tombstones (no text)"] = counts["tombstones"]
    for label, root in (("snapshots", memory.home / "snapshots" / memory.ws.key),
                        ("model weights and tokenizers", memory.home / "models"), ("queue", memory.ws.queue_dir)):
        out[label] = human_bytes(sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
    out["queued captures"] = memory.ws.queue_size()
    return out


def _recent(memory, limit: int = 60, role: str = "") -> list[dict[str, Any]]:
    if not memory.db_path.exists():
        return []
    sql = "SELECT * FROM events WHERE state='live'"
    params: tuple = ()
    if role:
        sql += " AND role=?"
        params = (role,)
    rows = memory.store.conn.execute(sql + " ORDER BY ts DESC, id DESC LIMIT ?", (*params, limit)).fetchall()
    out = []
    for row in rows:
        text = memory.source(handle_for(row["key"]), raw=True).get("text") or ""
        out.append({"handle": handle_for(row["key"]), "role": row["role"], "kind": row["kind"], "date": iso(row["ts"]),
                    "path": row["path"], "host": row["host"], "preview": " ".join(text.split())[:220],
                    "bytes": row["size"]})
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "lavett-inspector"
    memory = None
    token = ""
    page = b""

    def log_message(self, *args) -> None:  # quiet
        return

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; "
                         "form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, code: int = 200) -> None:
        self._send(code, json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        host = self.headers.get("Host", "")
        port = self.server.server_address[1]
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self._send(403, b"forbidden host", "text/plain")
            return
        url = urlparse(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        supplied = query.get("t") or self.headers.get("X-Lavett-Token", "")
        if not secrets.compare_digest(supplied, self.token):
            self._send(403, b"missing or wrong token", "text/plain")
            return
        try:
            if url.path == "/":
                self._send(200, self.page, "text/html; charset=utf-8")
                return
            with self.memory._read() as view:
                self._respond(view, url.path, query)
        except (BrokenPipeError, ConnectionResetError):
            return  # the client closed or navigated away before the response
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def _respond(self, memory, path, query):
        if path == "/api/lookup":
            self._json(memory.lookup(query.get("q", ""), limit=int(query.get("limit", 10))))
        elif path == "/api/overview":
            from lavett import hosts
            self._json({"status": memory.status(), "hosts": hosts.matrix(), "version": _version()})
        elif path == "/api/search":
            q = query.get("q", "")
            self._json(memory.search(q, limit=int(query.get("limit", 10))).as_dict() if q else {"hits": []})
        elif path == "/api/packet":
            q = query.get("q", "")
            self._json(memory.packet(q).as_dict() if q else {})
        elif path == "/api/source":
            self._json(memory.source(query.get("h", ""), context=int(query.get("context", 0))))
        elif path == "/api/current":
            self._json(memory.current() if memory.db_path.exists() else {})
        elif path == "/api/recent":
            self._json(_recent(memory, int(query.get("limit", 60)), query.get("role", "")))
        elif path == "/api/health":
            self._json(memory.doctor())
        elif path == "/api/storage":
            self._json(_storage(memory))
        elif path == "/api/impact":
            self._json(memory.impact())
        else:
            self._send(404, b"not found", "text/plain")


def _version() -> str:
    from lavett import __version__

    return __version__


def make_server(memory, *, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    token = secrets.token_urlsafe(24)
    page = resources.files("lavett").joinpath("inspector.html").read_bytes()
    handler = type("BoundHandler", (Handler,), {"memory": memory, "token": token, "page": page})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/?t={token}"
    return server, url


def serve(memory, *, port: int = 0, open_browser: bool = True, duration: float | None = None) -> int:
    server, url = make_server(memory, port=port)
    # A client reading a pipe needs the address immediately.
    print(f"Lavett inspector for {memory.ws.root}: {url}", flush=True)
    print("Local and read-only. Press Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        if duration:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            time.sleep(duration)
        else:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown() if duration else None
        server.server_close()
    return 0
