"""250 ms Reactive Process-Group Fallback Monitor & Per-Process Usage Sampler.

Safeguards the fast-lane against prediction false negatives and unknown black-box heavy scripts
(directly validated by Experiment 5b):
  - Polls fast-lane tool subprocesses every `poll_s` (default 50 ms).
  - Samples live per-pgid PID count and RSS memory so completion telemetry feeds back accurately
    into `PreExecPredictor.observe_completion()`.
  - Recursively migrates any fast-lane process group exceeding `trigger_s` (default 250 ms) OR
    `pid_burst_threshold` into `heavy_shared`, marking `demoted=True` for immediate online learning!
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import threading
import time
from typing import Any

from runtime.cgroup_manager import migrate_pgid_to_cgroup, sample_pgid_metrics


class ReactiveFallbackMonitor:
    """Background guardian for fast-lane processes + zero-fork `/proc` CPU/RSS/PID sampler."""

    def __init__(
        self,
        demote_cgroup: Path,
        trigger_s: float = 0.25,
        pid_burst_threshold: int = 8,
        mem_burst_mib: float = 512.0,
        poll_s: float = 0.05,
    ) -> None:
        self.demote_cgroup = demote_cgroup
        self.trigger_s = trigger_s
        self.pid_burst_threshold = pid_burst_threshold
        self.mem_burst_mib = mem_burst_mib
        self.poll_s = poll_s

        self._lock = threading.Lock()
        self._tracked: dict[int, dict[str, Any]] = {}
        self._external: dict[str, dict[str, Any]] = {}
        self.demotion_count = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def register(self, proc: subprocess.Popen[Any], allow_demote: bool) -> None:
        with self._lock:
            self._tracked[proc.pid] = {
                "proc": proc,
                "start_s": time.monotonic(),
                "allow_demote": allow_demote,
                "demoted": False,
                "peak_pids": 1,
                "peak_mem_mib": 0.0,
            }

    def unregister(self, pid: int) -> dict[str, Any]:
        with self._lock:
            info = self._tracked.pop(pid, None)
        if info is None:
            return {"demoted": False, "peak_pids": 1, "peak_mem_mib": 0.0}
        return {
            "demoted": bool(info["demoted"]),
            "peak_pids": int(info["peak_pids"]),
            "peak_mem_mib": float(info["peak_mem_mib"]),
        }

    def register_external_pidfile(self, call_id: str, pidfile: Path, allow_demote: bool) -> None:
        """Track an external Claude Code Bash tool running in its own `setsid -w` process group."""
        with self._lock:
            self._external[call_id] = {
                "pidfile": pidfile,
                "pgid": None,
                "start_s": time.monotonic(),
                "allow_demote": allow_demote,
                "demoted": False,
                "peak_pids": 1,
                "peak_mem_mib": 0.0,
            }

    def unregister_external(self, call_id: str) -> dict[str, Any]:
        with self._lock:
            info = self._external.pop(call_id, None)
        if info is None:
            return {"demoted": False, "peak_pids": 1, "peak_mem_mib": 0.0}
        return {
            "demoted": bool(info["demoted"]),
            "peak_pids": int(info["peak_pids"]),
            "peak_mem_mib": float(info["peak_mem_mib"]),
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                snapshot = [(pid, info["proc"], info["start_s"], info["allow_demote"], info["demoted"]) for pid, info in self._tracked.items()]
                ext_snap = [
                    (cid, info["pidfile"], info["pgid"], info["start_s"], info["allow_demote"], info["demoted"])
                    for cid, info in self._external.items()
                ]

            to_demote: list[int] = []
            usage_updates: list[tuple[int, int, float]] = []
            for pid, proc, _start_s, allow_demote, _already_demoted in snapshot:
                if proc.poll() is not None:
                    continue
                n_pids, rss_mib, cpu_s = sample_pgid_metrics(pid)
                if n_pids > 0:
                    usage_updates.append((pid, n_pids, rss_mib))
                if allow_demote and (
                    cpu_s >= self.trigger_s
                    or n_pids >= self.pid_burst_threshold
                    or rss_mib >= self.mem_burst_mib
                ):
                    to_demote.append(pid)

            ext_to_demote: list[tuple[str, int]] = []
            ext_usage_updates: list[tuple[str, int | None, int, float]] = []
            for cid, pidfile, pgid, _start_s, allow_demote, _already_demoted in ext_snap:
                resolved = pgid
                if resolved is None and pidfile.exists():
                    try:
                        txt = pidfile.read_text(encoding="utf-8").strip()
                        if txt.isdigit():
                            resolved = int(txt)
                    except OSError:
                        pass
                if resolved is None:
                    continue
                n_pids, rss_mib, cpu_s = sample_pgid_metrics(resolved)
                if n_pids > 0:
                    ext_usage_updates.append((cid, resolved, n_pids, rss_mib))
                    if allow_demote and (
                        cpu_s >= self.trigger_s
                        or n_pids >= self.pid_burst_threshold
                        or rss_mib >= self.mem_burst_mib
                    ):
                        ext_to_demote.append((cid, resolved))

            with self._lock:
                for pid, n_pids, rss_mib in usage_updates:
                    info = self._tracked.get(pid)
                    if info is not None:
                        if n_pids > info["peak_pids"]:
                            info["peak_pids"] = n_pids
                        if rss_mib > info["peak_mem_mib"]:
                            info["peak_mem_mib"] = rss_mib
                for pid in to_demote:
                    info = self._tracked.get(pid)
                    if info is not None and not info["demoted"]:
                        info["demoted"] = True
                        self.demotion_count += 1

                for cid, resolved, n_pids, rss_mib in ext_usage_updates:
                    info = self._external.get(cid)
                    if info is not None:
                        info["pgid"] = resolved
                        if n_pids > info["peak_pids"]:
                            info["peak_pids"] = n_pids
                        if rss_mib > info["peak_mem_mib"]:
                            info["peak_mem_mib"] = rss_mib
                for cid, _pgid in ext_to_demote:
                    info = self._external.get(cid)
                    if info is not None and not info["demoted"]:
                        info["demoted"] = True
                        self.demotion_count += 1

            for pgid in to_demote:
                migrate_pgid_to_cgroup(pgid, self.demote_cgroup)
            for _cid, pgid in ext_to_demote:
                migrate_pgid_to_cgroup(pgid, self.demote_cgroup)

            self._stop.wait(self.poll_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
