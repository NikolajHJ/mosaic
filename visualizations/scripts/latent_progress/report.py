"""Refresh, rebuild offline, or serve the local BRD4 optimization progress report."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import webbrowser
import urllib.request
from urllib.parse import urlsplit
import zipfile

from dataset import load_report
from molecules import molecule_view
from publish import exports, html, paragraph
from source import atomic, fetch

DEFAULT_OUT = Path.home() / "mosaic-artifacts/latent-optimization-report"
HERE = Path(__file__).resolve().parent
PORT = 8798


@contextmanager
def writer_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "publish.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another refresh is in progress. Reload after it finishes.") from error
        yield


def build(out, online):
    with writer_lock(out):
        cache = out / "records"
        if online:
            fetch(cache)
        data = load_report(cache)
        data["moleculeView"], drawings = molecule_view(cache, data)
        data["paragraph"] = paragraph(data)
        stamp = datetime.fromisoformat(data["captured"]).strftime("%Y%m%dT%H%M%S%fZ")
        code = hashlib.sha256()
        for p in sorted(HERE.glob("*")):
            if p.suffix in (".py", ".css", ".js", ".html"):
                code.update(p.read_bytes())
        version = stamp + "-" + code.hexdigest()[:8] + "-" + data["sourceSha256"][:8]
        assets = out / "exports"
        assets.mkdir(exist_ok=True)
        dest = assets / version
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=assets) as temporary:
                stage = Path(temporary) / "snapshot"
                stage.mkdir()
                exports(data, stage)
                portable = html(data, "assets", portable=True)
                files = list(stage.iterdir())
                with zipfile.ZipFile(stage / "interactive-report.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
                    bundle.writestr("index.html", portable)
                    for file in files:
                        bundle.write(file, "assets/" + file.name)
                    for name, svg in drawings.items():
                        raw = svg.encode("utf-8")
                        (stage / name).write_bytes(raw)
                        bundle.writestr("assets/" + name, raw)
                stage.rename(dest)
        if os.name == "nt":
            launcher = (
                '@echo off\r\npy "' + str(HERE / "report.py") + '" refresh --output "%~dp0."\r\n'
                "if errorlevel 1 (pause & exit /b 1)\r\n"
            )
            atomic(out / "Refresh report.cmd", launcher.encode("utf-8"))
            live = (
                '@echo off\r\npy "' + str(HERE / "report.py") + '" serve --open --output "%~dp0."\r\n'
                "if errorlevel 1 pause\r\n"
            )
            atomic(out / "Open live report.cmd", live.encode("utf-8"))
        for name in (
            "thesis-insert.zip",
            "interactive-report.zip",
            "hessian-relaxed-loss.png",
            "results.md",
        ):
            atomic(out / name, (dest / name).read_bytes())
        atomic(out / "index.html", html(data, "exports/" + version).encode("utf-8"))
        return ", ".join(f"{r['title']} {r['n']}/{r['target']}" for r in data["runs"].values())


def serve(out, open_browser=False):
    # A previous viewer can keep serving its snapshot while a newer one takes over refreshes.
    for port in (PORT, PORT + 1):
        origin = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(origin, timeout=5) as existing:
                if existing.headers.get("X-Mosaic-Refresh-Worker") == "subprocess":
                    if open_browser:
                        webbrowser.open(origin)
                    return
        except ConnectionError:
            break
        except urllib.error.URLError as error:
            if isinstance(error.reason, ConnectionRefusedError):
                break
    else:
        raise RuntimeError("Both report ports are occupied")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") != origin.split("//")[1]:
                return self.send_error(403)
            request = urlsplit(self.path).path
            if request in ("/", "/index.html"):
                file = out / "index.html"
            else:
                parts = request.strip("/").split("/")
                if (
                    len(parts) != 3
                    or parts[0] != "exports"
                    or any(
                        not p or not all(c.isalnum() or c in "._-" for c in p) or p in (".", "..")
                        for p in parts
                    )
                ):
                    return self.send_error(404)
                file = out.joinpath(*parts)
            if not file.is_file():
                return self.send_error(404)
            with file.open("rb") as stream:
                self.send_response(200)
                self.send_header("X-Mosaic-Refresh-Worker", "subprocess")
                self.send_header(
                    "Content-Type", mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                )
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.send_header(
                    "Cache-Control", "no-store" if file.name == "index.html" else "private, max-age=86400"
                )
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)

        def do_POST(self):
            if (
                self.path != "/refresh"
                or self.headers.get("Host") != origin.split("//")[1]
                or (self.headers.get("Origin") != origin or self.headers.get("X-Mosaic-Refresh") != "1")
            ):
                return self.send_error(403)
            try:
                # Pick up newly registered runs when this viewer stays open between launches.
                refresh = subprocess.run(
                    [sys.executable, str(HERE / "report.py"), "refresh", "--output", str(out)],
                    capture_output=True, text=True, timeout=600,
                )
                if refresh.returncode:
                    raise RuntimeError(refresh.stderr.strip() or "Report refresh failed")
                body = refresh.stdout.strip()
                status = HTTPStatus.OK
            except Exception as error:
                body = str(error)
                status = HTTPStatus.SERVICE_UNAVAILABLE
            raw = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print("Report available at " + origin, flush=True)
        if open_browser:
            webbrowser.open(origin)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("refresh", "offline", "serve"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--open", action="store_true", help="Open the live report in the default browser when serving"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if args.action == "serve":
        if not (out / "index.html").exists():
            build(out, True)
        serve(out, args.open)
    else:
        print(build(out, args.action == "refresh"))
        print(out / "index.html")


if __name__ == "__main__":
    main()
