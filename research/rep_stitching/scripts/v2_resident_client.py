#!/usr/bin/env python3
"""Lightweight JSON-lines client for long-lived resident GPU worker processes.

Eliminates per-round cold Python/PyTorch/model/CCD reloads while keeping separate
virtual environments (`venv-stitch` for Boltz-2, `venv-px` for Protenix) completely
isolated with clean process teardown on exit or error.
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional


class ResidentWorkerClient:
    """Manages one persistent subprocess speaking newline-delimited JSON on stdin/stdout."""

    def __init__(
        self,
        name: str,
        python_bin: Path | str,
        worker_script: Path | str,
        extra_args: Optional[list[str]] = None,
        env_overrides: Optional[dict[str, str]] = None,
    ):
        self.name = str(name)
        self.python_bin = str(python_bin)
        self.worker_script = str(worker_script)
        self.extra_args = list(extra_args or [])
        self.env_overrides = dict(env_overrides or {})
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._stderr_thread: Optional[threading.Thread] = None
        self._last_stderr: list[str] = []
        atexit.register(self.close)

    def _drain_stderr(self, pipe):
        try:
            for line in iter(pipe.readline, ""):
                s = line.rstrip("\n")
                self._last_stderr.append(s)
                if len(self._last_stderr) > 80:
                    self._last_stderr = self._last_stderr[-80:]
                if any(k in s for k in ("[RESIDENT-", "ERROR", "Traceback", "WARN")):
                    print(f"  [{self.name}] {s}", flush=True)
        except Exception:
            pass

    def _ensure_started(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        env = dict(os.environ)
        env.update(self.env_overrides)
        cmd = [self.python_bin, "-u", self.worker_script, *self.extra_args]
        t0 = time.time()
        self._last_stderr = []
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
        )
        self._stderr_thread.start()
        resp = self._send_recv({"cmd": "ping"}, timeout=300.0)
        if not resp.get("ok"):
            tail = "\n".join(self._last_stderr[-20:])
            self.close()
            raise RuntimeError(f"Resident worker {self.name} failed startup ping: {resp}\n{tail}")
        print(
            f"[RESIDENT-CLIENT] Started {self.name} in {time.time() - t0:.1f}s "
            f"(pid={self._proc.pid}, info={resp.get('info', {})})",
            flush=True,
        )

    def _send_recv(self, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

        box: list[Any] = [None]
        err_box: list[Optional[Exception]] = [None]

        def _reader():
            try:
                box[0] = self._proc.stdout.readline()  # type: ignore[union-attr]
            except Exception as exc:
                err_box[0] = exc

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout=timeout)
        if th.is_alive():
            tail = "\n".join(self._last_stderr[-25:])
            self.close()
            raise TimeoutError(f"Resident worker {self.name} timed out after {timeout:.0f}s on cmd={payload.get('cmd')}\n{tail}")
        if err_box[0] is not None:
            tail = "\n".join(self._last_stderr[-25:])
            self.close()
            raise RuntimeError(f"Resident worker {self.name} read error: {err_box[0]}\n{tail}")
        raw = box[0]
        if not raw:
            rc = self._proc.poll()
            tail = "\n".join(self._last_stderr[-30:])
            self.close()
            raise RuntimeError(f"Resident worker {self.name} exited unexpectedly (rc={rc}) on cmd={payload.get('cmd')}\n{tail}")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            tail = "\n".join(self._last_stderr[-25:])
            self.close()
            raise RuntimeError(f"Resident worker {self.name} bad JSON ({exc}): {raw[:300]!r}\n{tail}")

    def call(self, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            resp = self._send_recv(payload, timeout=timeout)
            if not resp.get("ok"):
                err = resp.get("error", "unknown worker error")
                tb = resp.get("traceback", "")
                raise RuntimeError(f"Resident worker {self.name} cmd={payload.get('cmd')} failed: {err}\n{tb[-800:]}")
            return resp

    def close(self):
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
