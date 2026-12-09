"""
Zero-extra-dependency local web and live inference server for PachaQaway (Cordillera Blanca 3 km).

Runs purely on Python's standard library + requirements.txt (torch, numpy, pandas, requests).
Serves:
  - Static frontend from app/web/dist/ (or fallback info page if not built yet)
  - GET  /api/health
  - GET  /api/forecast          (live Open-Meteo GFS -> models/modelo.pt with 2h cache)
  - POST /api/forecast/refresh  (force refresh from Open-Meteo -> models/modelo.pt)
  - POST /api/chat              (grounded ES / Quechua Ancashino / EN agricultural advisor)

Usage:
    python app/server.py
    python app/server.py --port 8000 --device cpu
"""
from __future__ import annotations

import argparse
import gzip
import json
import mimetypes
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from agro_engine import answer_chat_question
from generate_forecast import generate_snapshot


class ForecastCacheState:
    def __init__(
        self,
        ckpt_path: Path,
        static_path: Path,
        snapshot_path: Path,
        device: Optional[str] = None,
        ttl_hours: float = 2.0,
    ) -> None:
        self.ckpt_path = ckpt_path
        self.static_path = static_path
        self.snapshot_path = snapshot_path
        self.device = device
        self.ttl_sec = ttl_hours * 3600.0
        self._lock = threading.Lock()
        self._cached_bytes: Optional[bytes] = None
        self._cached_gzip: Optional[bytes] = None
        self._cached_at: float = 0.0

    def get_payload_bytes(self, force_refresh: bool = False) -> Tuple_Bytes:
        with self._lock:
            now = time.time()
            if not force_refresh and self._cached_bytes is not None and (now - self._cached_at) < self.ttl_sec:
                return self._cached_bytes, self._cached_gzip

            if not force_refresh and self.snapshot_path.is_file():
                age = now - self.snapshot_path.stat().st_mtime
                if age < self.ttl_sec:
                    raw = self.snapshot_path.read_bytes()
                    gz = gzip.compress(raw, compresslevel=6)
                    self._cached_bytes, self._cached_gzip, self._cached_at = raw, gz, now
                    return raw, gz

            generate_snapshot(
                ckpt_path=self.ckpt_path,
                static_path=self.static_path,
                out_path=self.snapshot_path,
                forecast_hours=48,
                include_frost_case=True,
                device=self.device,
            )
            raw = self.snapshot_path.read_bytes()
            gz = gzip.compress(raw, compresslevel=6)
            self._cached_bytes, self._cached_gzip, self._cached_at = raw, gz, time.time()
            return raw, gz


Tuple_Bytes = tuple[bytes, bytes]


def make_handler(dist_dir: Path, cache_state: ForecastCacheState):
    class AppHandler(BaseHTTPRequestHandler):
        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.end_headers()

        def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "model": str(cache_state.ckpt_path.name),
                        "live_backend": True,
                    }
                )
                return

            if path == "/api/forecast":
                try:
                    raw, gz = cache_state.get_payload_bytes(force_refresh=False)
                    accept_enc = self.headers.get("Accept-Encoding", "")
                    use_gz = "gzip" in accept_enc
                    payload = gz if use_gz else raw
                    self.send_response(HTTPStatus.OK)
                    self._send_cors()
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    if use_gz:
                        self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/forecast/refresh":
                try:
                    cache_state.get_payload_bytes(force_refresh=True)
                    self._send_json({"status": "refreshed"})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            if path == "/api/chat":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw_body = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw_body.decode("utf-8"))
                    result = answer_chat_question(
                        question=str(body.get("question", "")),
                        lang=str(body.get("lang", "es")),
                        context=body.get("context", {}),
                    )
                    self._send_json(result)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({"error": "Not found"}, status=404)

        def _serve_static(self, req_path: str) -> None:
            if not dist_dir.is_dir():
                self._send_json(
                    {
                        "message": "Frontend not built yet. Run: cd app/web && npm install && npm run build",
                        "api_endpoints": ["/api/health", "/api/forecast", "/api/chat"],
                    },
                    status=200,
                )
                return

            clean_rel = req_path.lstrip("/") or "index.html"
            candidate = (dist_dir / clean_rel).resolve()
            if not str(candidate).startswith(str(dist_dir.resolve())) or not candidate.is_file():
                candidate = dist_dir / "index.html"

            ctype, _ = mimetypes.guess_type(str(candidate))
            raw = candidate.read_bytes()
            self.send_response(HTTPStatus.OK)
            self._send_cors()
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[server] {self.address_string()} - {fmt % args}")

    return AppHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="PachaQaway local web + live model server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "models" / "modelo.pt")
    parser.add_argument("--static", type=Path, default=REPO_ROOT / "data" / "static.npz")
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=APP_DIR / "web" / "public" / "data" / "forecast_snapshot.json",
    )
    parser.add_argument("--dist", type=Path, default=APP_DIR / "web" / "dist")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cache_state = ForecastCacheState(
        ckpt_path=args.ckpt,
        static_path=args.static,
        snapshot_path=args.snapshot,
        device=args.device,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.dist, cache_state))
    print(f"PachaQaway server listening on http://localhost:{args.port}")
    print(f"Model checkpoint: {args.ckpt}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
