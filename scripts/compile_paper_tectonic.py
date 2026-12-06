"""Compile paper/main.tex with Tectonic using streaming HTTP Range relay over verified HTTPS mirrors."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TECTONIC = ROOT / ".tools/tectonic/tectonic.exe"
PAPER_DIR = ROOT / "paper"
UPSTREAM_MIRRORS = (
    "https://ttassets.z13.web.core.windows.net",
    "https://data1.fullyjustified.net",
)
SSL_CTX = ssl.create_default_context()


class BundleRelayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _proxy(self, method: str) -> None:
        headers = {"User-Agent": "tectonic/0.15.0"}
        if "Range" in self.headers:
            headers["Range"] = self.headers["Range"]
        last_code = 502
        for attempt in range(8):
            base = UPSTREAM_MIRRORS[attempt % len(UPSTREAM_MIRRORS)]
            req = urllib.request.Request(base + self.path, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, context=SSL_CTX, timeout=30) as resp:
                    self.send_response(resp.status)
                    for k, v in resp.headers.items():
                        kl = k.lower()
                        if kl in ("content-type", "content-length", "content-range", "accept-ranges", "etag", "location"):
                            self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if method != "HEAD":
                        while True:
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                    return
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                # Tectonic intentionally closes non-Range probe GETs right after reading headers.
                return
            except urllib.error.HTTPError as err:
                last_code = err.code
                if err.code in (404, 416):
                    break
                time.sleep(0.35 * (attempt + 1))
            except Exception:
                time.sleep(0.35 * (attempt + 1))
        try:
            self.send_response(last_code)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            pass

    def do_HEAD(self) -> None:
        self._proxy("HEAD")

    def do_GET(self) -> None:
        self._proxy("GET")


def main() -> int:
    # Fast offline path using cached bundle index on port 59439
    cached_cmd = [
        str(TECTONIC),
        "-C",
        "-w",
        "http://127.0.0.1:59439/tlextras-2022.0r0.tar",
        "--keep-logs",
        "main.tex",
    ]
    proc_cached = subprocess.run(cached_cmd, cwd=PAPER_DIR)
    if proc_cached.returncode == 0:
        return 0

    server = ThreadingHTTPServer(("127.0.0.1", 0), BundleRelayHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    bundle_url = f"http://127.0.0.1:{port}/tlextras-2022.0r0.tar"
    try:
        env = os.environ.copy()
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(k, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        cmd = [
            str(TECTONIC),
            "-w",
            bundle_url,
            "--keep-logs",
            "main.tex",
        ]
        print("Running:", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=PAPER_DIR, env=env)
        return proc.returncode
    finally:
        server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
