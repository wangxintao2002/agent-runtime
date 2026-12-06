"""Sample live process trees and demote fast-lane calls on CPU, PID or memory pressure."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable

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
        single_core_trigger_s: float | None = None,
        on_demote: Callable[[], None] | None = None,
    ) -> None:
        self.demote_cgroup = demote_cgroup
        self.on_demote = on_demote
        self.trigger_s = trigger_s
        if single_core_trigger_s is None:
            single_core_trigger_s = max(trigger_s, 1.25) if trigger_s >= 0.25 else trigger_s
        self.single_core_trigger_s = single_core_trigger_s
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
                "first_seen_s": time.monotonic(),
                "allow_demote": allow_demote,
                "demoted": False,
                "sampled": False,
                "peak_pids": 1,
                "peak_mem_mib": 0.0,
            }

    def unregister(self, pid: int) -> dict[str, Any]:
        with self._lock:
            info = self._tracked.pop(pid, None)
        if info is None:
            return {"demoted": False, "sampled": False, "peak_pids": 1, "peak_mem_mib": 0.0}
        return {
            "demoted": bool(info["demoted"]),
            "peak_pids": int(info["peak_pids"]),
            "sampled": info["sampled"],
            "peak_mem_mib": float(info["peak_mem_mib"]),
        }

    def register_external_pidfile(self, call_id: str, pidfile: Path, allow_demote: bool) -> None:
        """Track an external Claude Code Bash tool running in its own `setsid -w` process group."""
        with self._lock:
            self._external[call_id] = {
                "pidfile": pidfile,
                "pgid": None,
                "first_seen_s": None,
                "allow_demote": allow_demote,
                "demoted": False,
                "sampled": False,
                "peak_pids": 1,
                "peak_mem_mib": 0.0,
            }

    def unregister_external(self, call_id: str) -> dict[str, Any]:
        with self._lock:
            info = self._external.pop(call_id, None)
        if info is None:
            return {"demoted": False, "sampled": False, "peak_pids": 1, "peak_mem_mib": 0.0}
        return {
            "demoted": bool(info["demoted"]),
            "peak_pids": int(info["peak_pids"]),
            "sampled": info["sampled"],
            "peak_mem_mib": float(info["peak_mem_mib"]),
        }

    def _should_demote(self, cpu_s: float, eff_cores: float, n_pids: int, rss_mib: float) -> bool:
        return ((cpu_s >= self.trigger_s and eff_cores >= 1.55)
                or cpu_s >= self.single_core_trigger_s
                or n_pids >= self.pid_burst_threshold or rss_mib >= self.mem_burst_mib)

    def _sample(self, table, key, info, pid: int, first_seen_s: float) -> None:
        n_pids, rss_mib, cpu_s = sample_pgid_metrics(pid)
        elapsed = time.monotonic() - first_seen_s
        eff = cpu_s / max(0.05, elapsed)
        with self._lock:
            if n_pids == 0 or table.get(key) is not info:
                return
            info["sampled"] = True
            info["peak_pids"] = max(info["peak_pids"], n_pids)
            info["peak_mem_mib"] = max(info["peak_mem_mib"], rss_mib)
            if (info["allow_demote"] and not info["demoted"]
                    and self._should_demote(cpu_s, eff, n_pids, rss_mib)
                    and migrate_pgid_to_cgroup(pid, self.demote_cgroup) > 0):
                info["demoted"] = True
                self.demotion_count += 1
                if self.on_demote is not None:
                    self.on_demote()

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                tracked = list(self._tracked.items())
                external = list(self._external.items())
            for pid, info in tracked:
                if info["proc"].poll() is None:
                    self._sample(self._tracked, pid, info, pid, info["first_seen_s"])
            for cid, info in external:
                if info["pgid"] is None:
                    try:
                        with info["pidfile"].open() as handle:
                            pid = int(handle.read())
                            age = max(0.0, time.time() - os.fstat(handle.fileno()).st_mtime)
                        info["first_seen_s"] = time.monotonic() - age
                        info["pgid"] = pid
                    except (OSError, ValueError):
                        continue
                self._sample(self._external, cid, info, info["pgid"], info["first_seen_s"])
            self._stop.wait(self.poll_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
