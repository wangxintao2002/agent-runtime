"""Managed persistent multi-worker BM25 + FAISS retrieval service inside the QA cgroup.

Launches N unchanged real retrieval_service.py workers (from agentos-next/motivation/trace)
inside the QA group's cgroup v2 cpuset via enter_cgroup.py, fronted by a round-robin router
also residing in the QA cgroup. Supports clean per-trial request telemetry slicing without
reloading the 100k Wikipedia BM25/FAISS index and BGE-small model between trials.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any


HERE = Path(__file__).resolve().parent
ENTER_CGROUP = HERE / "enter_cgroup.py"
RETRIEVAL_BACKEND = (
    HERE.parent / "trace" / "workloads" / "hotpotqa" / "retrieval_service.py"
)


def pick_free_port_block(count: int) -> int:
    """Find a contiguous block of `count` free loopback TCP ports."""
    for base in range(21000, 58000, count + 2):
        socks = []
        ok = True
        try:
            for offset in range(count):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.bind(("127.0.0.1", base + offset))
                socks.append(s)
        except OSError:
            ok = False
        finally:
            for s in socks:
                s.close()
        if ok:
            return base
    raise RuntimeError(f"Could not find {count} free contiguous TCP ports")


class _PoolHTTPServer(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True


class ManagedRetrievalPool:
    """Warm N-worker shared retrieval pool strictly bounded by the QA group's cgroup."""

    def __init__(
        self,
        qa_cgroup: Path,
        qa_python: Path,
        qa_data: Path,
        out_dir: Path,
        num_workers: int = 4,
    ) -> None:
        self.qa_cgroup = qa_cgroup.resolve()
        self.qa_python = qa_python
        self.qa_data = qa_data.resolve()
        self.out_dir = out_dir.resolve()
        self.num_workers = num_workers
        self.port = pick_free_port_block(num_workers + 1)
        self.worker_ports = [self.port + 1 + i for i in range(num_workers)]
        self.worker_dirs = [self.out_dir / f"worker-{i:02d}" for i in range(num_workers)]
        self.workers: list[subprocess.Popen[Any]] = []
        self.log_streams: list[Any] = []
        self.server: _PoolHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._telemetry_lock = threading.Lock()
        self._trial_records: list[dict[str, Any]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, ready_timeout_s: float = 180.0) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for i, (wport, wdir) in enumerate(zip(self.worker_ports, self.worker_dirs)):
            stream = (self.out_dir / f"worker-{i:02d}.log").open("w", encoding="utf-8")
            self.log_streams.append(stream)
            cmd = [
                str(self.qa_python),
                str(ENTER_CGROUP),
                str(self.qa_cgroup),
                str(self.out_dir),
                str(self.qa_python),
                str(RETRIEVAL_BACKEND),
                "--data", str(self.qa_data),
                "--out", str(wdir),
                "--port", str(wport),
                "--shared-index",
            ]
            self.workers.append(
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )

        deadline = time.monotonic() + ready_timeout_s
        while not all((d / "ready.json").exists() for d in self.worker_dirs):
            for i, w in enumerate(self.workers):
                if w.poll() is not None:
                    log_tail = (self.out_dir / f"worker-{i:02d}.log").read_text(errors="replace")[-1000:]
                    self.stop()
                    raise RuntimeError(f"Retrieval worker {i} exited early ({w.returncode}):\n{log_tail}")
            if time.monotonic() > deadline:
                self.stop()
                raise TimeoutError("Timed out waiting for retrieval workers to load BM25/FAISS/BGE")
            time.sleep(0.2)

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        pool_ref = self

        class RouterHandler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                arrived = time.monotonic()
                worker_idx = -1
                status = 500
                err: str | None = None
                task_id = None
                run_id = None
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if self.path != "/search" or not (0 < size <= 65536):
                        raise ValueError("Invalid /search request")
                    raw = self.rfile.read(size)
                    parsed = json.loads(raw)
                    task_id = parsed.get("task_id")
                    run_id = parsed.get("run_id")
                    with pool_ref._rr_lock:
                        worker_idx = pool_ref._rr_idx
                        pool_ref._rr_idx = (pool_ref._rr_idx + 1) % pool_ref.num_workers
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{pool_ref.worker_ports[worker_idx]}/search",
                        data=raw,
                        headers={"Content-Type": "application/json"},
                    )
                    try:
                        resp = opener.open(req, timeout=120)
                    except urllib.error.HTTPError as exc:
                        resp = exc
                    with resp:
                        body = resp.read()
                        status = resp.code
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    status = 503
                    body = json.dumps({"error": err}).encode()
                finished = time.monotonic()
                with pool_ref._telemetry_lock:
                    pool_ref._trial_records.append({
                        "task_id": task_id,
                        "run_id": run_id,
                        "worker": worker_idx,
                        "arrived_s": arrived,
                        "finished_s": finished,
                        "latency_s": finished - arrived,
                        "status": status,
                        "error": err,
                    })
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = _PoolHTTPServer(("127.0.0.1", self.port), RouterHandler)
        self._server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._server_thread.start()

    def reset_trial_telemetry(self) -> None:
        with self._telemetry_lock:
            self._trial_records = []

    def drain_trial_telemetry(self) -> list[dict[str, Any]]:
        with self._telemetry_lock:
            records = list(self._trial_records)
            self._trial_records = []
            return records

    def check_alive(self) -> None:
        for i, w in enumerate(self.workers):
            if w.poll() is not None:
                raise RuntimeError(f"Retrieval worker {i} died mid-experiment with code {w.returncode}")

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        for w in self.workers:
            if w.poll() is None:
                w.terminate()
        for w in self.workers:
            try:
                w.wait(timeout=5)
            except subprocess.TimeoutExpired:
                w.kill()
                w.wait(timeout=5)
        self.workers.clear()
        for s in self.log_streams:
            try:
                s.close()
            except Exception:
                pass
        self.log_streams.clear()
