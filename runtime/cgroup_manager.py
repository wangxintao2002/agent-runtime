"""Delegated Linux cgroup v2 substrate with 5-dimensional 50ms telemetry and safety guardrails.

Hierarchy under delegated `user@<uid>.service`:
  <root>/
    qa/           # Latency-sensitive retrieval / interactive agents (full pool access; protected clean cores)
    fast/         # Light code tool fast-lane (<0.5s calls; zero heavy queueing)
    heavy/        # Dynamically sized heavy pool controlled by MacroBudgetController
      s0..s{K-1}/ # Disjoint heavy execution slots for true-parallel budget alignment + shared fallback slot
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid
from typing import Any


WHOLE_DISK_RE = re.compile(r"^(?:sd[a-z]+|vd[a-z]+|xvd[a-z]+|nvme\d+n\d+)$")
_CLK_TCK = float(os.sysconf("SC_CLK_TCK"))
_PAGE_MIB = float(os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
_MIB = 2**20


def format_cpu_list(cpus: list[int]) -> str:
    if not cpus:
        raise ValueError("CPU list cannot be empty")
    return ",".join(str(c) for c in sorted(cpus))


def parse_cpu_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(out)


def read_kv_int(path: Path) -> dict[str, int]:
    return {k: int(v) for k, v in (line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def read_psi(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        fields = dict(tok.split("=", 1) for tok in parts[1:])
        out[parts[0]] = {"avg10": float(fields["avg10"]), "total_usec": int(fields["total"])}
    return out


@dataclass
class _PressureWindow:
    """Keep a PSI delta and its elapsed time paired across missing samples."""

    total_usec: int | None
    sampled_at: float
    ratio: float | None = None

    def sample(self, path: Path, now: float) -> float:
        try:
            total = read_psi(path)["some"]["total_usec"]
        except (OSError, ValueError, KeyError):
            return self.ratio or 0.0
        if self.total_usec is not None:
            dt = max(1e-3, now - self.sampled_at)
            ratio = max(0.0, min(1.0, (total - self.total_usec) / 1e6 / dt))
            self.ratio = ratio if self.ratio is None else 0.5 * (self.ratio + ratio)
        self.total_usec, self.sampled_at = total, now
        return self.ratio or 0.0


def read_host_diskstats() -> dict[str, int]:
    reads = writes = r_sec = w_sec = 0
    ds = Path("/proc/diskstats")
    if not ds.exists():
        return {"reads": 0, "writes": 0, "read_sectors": 0, "write_sectors": 0}
    for line in ds.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        if WHOLE_DISK_RE.match(parts[2]):
            reads += int(parts[3])
            r_sec += int(parts[5])
            writes += int(parts[7])
            w_sec += int(parts[9])
    return {"reads": reads, "writes": writes, "read_sectors": r_sec, "write_sectors": w_sec}


def kill_cgroup_procs(group: Path, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        procs_file = group / "cgroup.procs"
        if not procs_file.exists():
            return
        pids = [int(p) for p in procs_file.read_text(encoding="utf-8").split()]
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.02)
    remaining = (group / "cgroup.procs").read_text(encoding="utf-8").split()
    if remaining:
        raise RuntimeError(f"Failed to drain cgroup {group}: remaining {remaining}")


def migrate_pgid_to_cgroup(pgid: int, target_cgroup: Path) -> int:
    """Recursively migrate all live PIDs in process group `pgid` into `target_cgroup`."""
    try:
        res = subprocess.run(
            ["ps", "-o", "pid=", "--no-headers", "-g", str(pgid)],
            capture_output=True,
            text=True,
            timeout=1.0,
        )
    except Exception:
        return 0
    if res.returncode != 0:
        return 0
    moved = 0
    procs_path = target_cgroup / "cgroup.procs"
    for tok in res.stdout.split():
        try:
            pid = int(tok)
            procs_path.write_text(f"{pid}\n", encoding="utf-8")
            moved += 1
        except (ValueError, OSError):
            pass
    return moved


def sample_pgid_metrics(root_pid: int) -> tuple[int, float, float]:
    """Zero-fork `/proc` process-tree sampler: return `(pid_count, rss_mib, cum_cpu_s)`.

    Walks `/proc/<pid>/task/*/children` from `root_pid` and sums live `rss` plus exact accumulated
    CPU time (`utime + stime + cutime + cstime`), eliminating `ps` fork overhead and separating real
    CPU burn from wall-clock CFS/IO wait under high concurrency.
    """
    visited: set[int] = set()
    stack = [root_pid]
    rss_pages = 0
    cpu_ticks = 0
    while stack:
        pid = stack.pop()
        if pid in visited:
            continue
        pdir = Path(f"/proc/{pid}")
        try:
            stat = (pdir / "stat").read_text(encoding="utf-8")
            rp = stat.rfind(")")
            fields = stat[rp + 2:].split()
            cpu_ticks += int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
            rss_pages += int(fields[21])
            visited.add(pid)
        except (OSError, ValueError, IndexError):
            continue
        try:
            for t in (pdir / "task").iterdir():
                try:
                    for tok in (t / "children").read_text(encoding="utf-8").split():
                        cpid = int(tok)
                        if cpid not in visited:
                            stack.append(cpid)
                except (OSError, ValueError):
                    pass
        except OSError:
            pass
    return len(visited), rss_pages * _PAGE_MIB, cpu_ticks / _CLK_TCK


def sample_pgid_usage(pgid: int) -> tuple[int, float]:
    """Zero-fork live `(pid_count, rss_mib)` across process tree rooted at `pgid`."""
    n_pids, rss_mib, _cpu_s = sample_pgid_metrics(pgid)
    return n_pids, rss_mib


def snapshot_group(group: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "cpu_stat": read_kv_int(group / "cpu.stat"),
        "cpu_pressure": read_psi(group / "cpu.pressure"),
        "memory_current": int((group / "memory.current").read_text(encoding="utf-8").strip()),
        "memory_events": read_kv_int(group / "memory.events"),
        "pids_current": int((group / "pids.current").read_text(encoding="utf-8").strip()),
        "cpuset_effective": (group / "cpuset.cpus.effective").read_text(encoding="utf-8").strip(),
    }
    for fname, key in (("memory.pressure", "memory_pressure"), ("io.pressure", "io_pressure")):
        try:
            out[key] = read_psi(group / fname)
        except OSError:
            pass
    try:
        ms = read_kv_int(group / "memory.stat")
    except OSError:
        pass
    else:
        out["memory_stat"] = {
            "anon": ms.get("anon", 0),
            "file": ms.get("file", 0),
            "inactive_file": ms.get("inactive_file", 0),
            "pgmajfault": ms.get("pgmajfault", 0),
        }
    return out


def resolve_delegated_cgroup_root() -> Path:
    """Return the delegated cgroup v2 parent directory for AgentOS domains.

    Uses `AGENTOS_CGROUP_ROOT` when explicitly provided (e.g., a `systemd-run --scope -p Delegate=yes`
    scope under `system.slice` on shared hosts where `user.slice` cannot enable `cpuset`), otherwise
    defaults to the standard systemd user service hierarchy `user@<uid>.service`.
    """
    uid = os.getuid()
    self_cg_line = Path("/proc/self/cgroup").read_text(encoding="utf-8").strip()
    self_rel = self_cg_line.split("::", 1)[-1] if "::" in self_cg_line else self_cg_line.rsplit(":", 1)[-1]
    self_path = Path("/sys/fs/cgroup") / self_rel.lstrip("/")

    override = os.environ.get("AGENTOS_CGROUP_ROOT", "").strip()
    if override:
        delegated = Path(override).resolve()
        try:
            self_path.resolve().relative_to(delegated)
        except ValueError as exc:
            raise RuntimeError(
                f"Current process cgroup ({self_path}) must be inside AGENTOS_CGROUP_ROOT ({delegated})."
            ) from exc
        if self_path.resolve() == delegated:
            raise RuntimeError(
                f"Current process must reside in a leaf child cgroup under AGENTOS_CGROUP_ROOT ({delegated}), "
                "not directly in the root (cgroup v2 no-internal-processes rule)."
            )
        return delegated

    if f"user@{uid}.service/" not in self_cg_line:
        raise RuntimeError(
            "AgentOS runtime must run under `systemd-run --user --scope --quiet --collect` "
            "for delegated cgroup v2 cpuset/memory/pids enforcement (or set AGENTOS_CGROUP_ROOT)."
        )
    return Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")


@dataclass
class RuntimeCgroupDomain:
    """Delegated cgroup v2 tree with `interactive` (LC), `fast` (auto-light), `heavy/shared`, and `heavy/s*`."""

    root: Path
    lc_lane: Path
    fast_lane: Path
    heavy_parent: Path
    heavy_shared: Path
    heavy_slots: dict[str, Path]
    total_cpus: list[int]
    numa_node: int
    memory_max_gib: float
    _lock: threading.Lock
    has_cpu_weight: bool = False
    enable_memory_high: bool = False

    @property
    def qa_lane(self) -> Path:
        """Deprecated alias for `lc_lane` retained for older harness script compatibility."""
        return self.lc_lane

    @classmethod
    def create(
        cls,
        total_cpus: list[int],
        n_heavy_slots: int = 4,
        numa_node: int = 1,
        memory_max_gib: float = 48.0,
        pids_max: int = 32768,
        prefix: str = "agentos_rt",
        *,
        enable_memory_high: bool = False,
    ) -> "RuntimeCgroupDomain":
        delegated = resolve_delegated_cgroup_root()
        controllers = (delegated / "cgroup.controllers").read_text(encoding="utf-8").split()
        for needed in ("cpuset", "memory", "pids"):
            if needed not in controllers:
                raise RuntimeError(f"Missing delegated cgroup controller: {needed}")
        sub_path = delegated / "cgroup.subtree_control"
        sub_controllers = sub_path.read_text(encoding="utf-8").split()
        missing_sub = [c for c in ("cpuset", "memory", "pids") if c not in sub_controllers]
        if missing_sub:
            sub_path.write_text(" ".join(f"+{c}" for c in missing_sub) + "\n", encoding="utf-8")

        ordered = sorted(total_cpus)
        if len(ordered) < 2:
            raise ValueError(f"Need >=2 CPUs, got {ordered}")

        root = delegated / f"{prefix}_{uuid.uuid4().hex[:10]}"
        root.mkdir(exist_ok=False)
        created: list[Path] = []
        try:
            (root / "cpuset.mems").write_text(f"{numa_node}\n", encoding="utf-8")
            (root / "cpuset.cpus").write_text(format_cpu_list(ordered) + "\n", encoding="utf-8")
            max_bytes = int(round(memory_max_gib * 2**30))
            (root / "memory.max").write_text(f"{max_bytes}\n", encoding="utf-8")
            (root / "memory.swap.max").write_text("0\n", encoding="utf-8")
            if enable_memory_high:
                try:
                    (root / "memory.high").write_text(f"{int(round(max_bytes * 0.96))}\n")
                except OSError:
                    pass
            (root / "pids.max").write_text(f"{pids_max}\n", encoding="utf-8")
            (root / "cgroup.subtree_control").write_text("+cpuset +memory +pids\n", encoding="utf-8")

            def _mk(parent: Path, name: str, cpus: list[int], enable_sub: bool = False) -> Path:
                g = parent / name
                g.mkdir()
                created.append(g)
                (g / "cpuset.mems").write_text(f"{numa_node}\n", encoding="utf-8")
                (g / "cpuset.cpus").write_text(format_cpu_list(cpus) + "\n", encoding="utf-8")
                if enable_sub:
                    (g / "cgroup.subtree_control").write_text("+cpuset +memory +pids\n", encoding="utf-8")
                return g

            lc_lane = _mk(root, "interactive", ordered)
            fast_lane = _mk(root, "fast", ordered)
            heavy_parent = _mk(root, "heavy", ordered, enable_sub=True)
            heavy_shared = _mk(heavy_parent, "shared", ordered)

            heavy_slots: dict[str, Path] = {}
            k = max(1, min(n_heavy_slots, len(ordered)))
            for i in range(k):
                heavy_slots[f"heavy_s{i}"] = _mk(heavy_parent, f"s{i}", ordered)

            dom = cls(
                root=root,
                lc_lane=lc_lane,
                fast_lane=fast_lane,
                heavy_parent=heavy_parent,
                heavy_shared=heavy_shared,
                heavy_slots=heavy_slots,
                total_cpus=ordered,
                numa_node=numa_node,
                memory_max_gib=memory_max_gib,
                _lock=threading.Lock(),
                enable_memory_high=enable_memory_high,
            )
            if "cpu" in controllers:
                try:
                    for parent in (delegated, root, heavy_parent):
                        subtree = parent / "cgroup.subtree_control"
                        if "cpu" not in subtree.read_text().split():
                            subtree.write_text("+cpu\n")
                    dom.has_cpu_weight = True
                    dom.set_lane_weights(100, 100, lc_weight=1000)
                except OSError:
                    dom.has_cpu_weight = False
            dom.set_heavy_cpus(ordered)
            return dom
        except BaseException:
            for g in reversed(created):
                if g.exists():
                    kill_cgroup_procs(g)
                    g.rmdir()
            if root.exists():
                kill_cgroup_procs(root)
                root.rmdir()
            raise

    def set_lane_weights(self, fast_weight: int, heavy_weight: int, lc_weight: int | None = None) -> None:
        with self._lock:
            if self.has_cpu_weight:
                for lane, weight in ((self.fast_lane, fast_weight), (self.heavy_parent, heavy_weight),
                                     (self.lc_lane, lc_weight)):
                    if weight is not None:
                        try:
                            (lane / "cpu.weight").write_text(f"{max(1, min(10000, int(weight)))}\n")
                        except (PermissionError, FileNotFoundError):
                            self.has_cpu_weight = False
                            raise

    def set_heavy_memory_high(self, limit_bytes: int | None) -> None:
        with self._lock:
            try:
                limit = "max" if limit_bytes is None else str(int(limit_bytes))
                (self.heavy_parent / "memory.high").write_text(f"{limit}\n")
            except OSError:
                pass

    def set_heavy_cpus(self, cpus: list[int]) -> dict[str, list[int]]:
        """Atomically resize `heavy` parent and redistribute disjoint CPU slices across `heavy_slots`."""
        target = sorted(cpus)
        if not target or not set(target).issubset(set(self.total_cpus)):
            raise ValueError(f"Invalid heavy CPU set {target} vs root {self.total_cpus}")

        slot_names = sorted(self.heavy_slots.keys())
        k = len(slot_names)
        # Partition `target` into `k` balanced slices (each slice >= 1 core; overlaps only if len(target) < k)
        slices: dict[str, list[int]] = {}
        if len(target) >= k:
            base, rem = divmod(len(target), k)
            pos = 0
            for idx, sn in enumerate(slot_names):
                w = base + (1 if idx < rem else 0)
                slices[sn] = target[pos : pos + w]
                pos += w
        else:
            for idx, sn in enumerate(slot_names):
                slices[sn] = [target[idx % len(target)]]

        with self._lock:
            # First expand parent if needed, then update children, then narrow parent if shrinking
            cur_parent = parse_cpu_range((self.heavy_parent / "cpuset.cpus.effective").read_text(encoding="utf-8"))
            union_parent = sorted(set(cur_parent) | set(target))
            (self.heavy_parent / "cpuset.cpus").write_text(format_cpu_list(union_parent) + "\n", encoding="utf-8")
            (self.heavy_shared / "cpuset.cpus").write_text(format_cpu_list(target) + "\n", encoding="utf-8")
            for sn, scpus in slices.items():
                (self.heavy_slots[sn] / "cpuset.cpus").write_text(format_cpu_list(scpus) + "\n", encoding="utf-8")
            (self.heavy_parent / "cpuset.cpus").write_text(format_cpu_list(target) + "\n", encoding="utf-8")
        return slices

    def verify_no_escapes(self) -> list[dict[str, Any]]:
        allowed = set(self.total_cpus)
        escapes: list[dict[str, Any]] = []
        groups = [self.qa_lane, self.fast_lane, self.heavy_shared, *self.heavy_slots.values()]
        for g in groups:
            if not (g / "cgroup.procs").exists():
                continue
            for tok in (g / "cgroup.procs").read_text(encoding="utf-8").split():
                try:
                    pid = int(tok)
                    aff = os.sched_getaffinity(pid)
                    if not aff.issubset(allowed):
                        escapes.append({"cgroup": g.name, "pid": pid, "actual": sorted(aff)})
                except (ValueError, ProcessLookupError):
                    pass
        return escapes

    def close(self) -> None:
        def _remove(g: Path) -> None:
            if not g.exists():
                return
            for _ in range(40):
                kill_cgroup_procs(g)
                try:
                    g.rmdir()
                    return
                except FileNotFoundError:
                    return
                except OSError:
                    time.sleep(0.05)
            g.rmdir()

        for g in list(self.heavy_slots.values()):
            _remove(g)
        for g in (self.heavy_shared, self.heavy_parent, self.fast_lane, self.qa_lane):
            _remove(g)
        _remove(self.root)


class TelemetryCollector:
    """50 ms 5-dimensional runtime telemetry monitor (CPU, Memory, PIDs, Disk I/O, QA Queue)."""

    def __init__(self, domain: RuntimeCgroupDomain, interval_s: float = 0.05) -> None:
        self.domain = domain
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._before_root: dict[str, Any] = {}
        self._before_disk: dict[str, int] = {}
        self._start_s = 0.0
        self._sample_lock = threading.Lock()
        self.current_mem_mib = 0.0
        self.current_working_mem_mib: float = 0.0
        self.live_mem_psi_ratio: float = 0.0
        self._heavy_mem_high_bytes: int | None = None
        self._can_set_heavy_high = (
            getattr(domain, "enable_memory_high", True)
            and hasattr(domain, "set_heavy_memory_high")
            and hasattr(domain, "heavy_parent")
        )
        self.peak_mem_mib = 0.0
        self.peak_pids = 0
        self.peak_active_cores_250ms = 0.0
        self.live_active_cores: float = 0.0
        self.live_cpu_psi_ratio: float = 0.0
        self.affinity_escapes: list[dict[str, Any]] = []
        self._mem_max_mib = max(1.0, float(domain.memory_max_gib) * 1024.0)

    def live_cpu_pressure(self) -> tuple[float, float]:
        return self.live_active_cores, self.live_cpu_psi_ratio

    @property
    def mem_max_mib(self) -> float:
        return self._mem_max_mib

    def live_mem_psi(self) -> float:
        return self.live_mem_psi_ratio

    def _read_inactive_file(self) -> int:
        try:
            return read_kv_int(self.domain.root / "memory.stat").get("inactive_file", 0)
        except (OSError, ValueError):
            return 0

    def _sample_memory(self, inactive_file_bytes: int) -> None:
        try:
            cur_bytes = int((self.domain.root / "memory.current").read_text())
        except (OSError, ValueError):
            return
        self.current_mem_mib = cur_bytes / _MIB
        self.peak_mem_mib = max(self.peak_mem_mib, self.current_mem_mib)
        self.current_working_mem_mib = max(0, cur_bytes - inactive_file_bytes) / _MIB

    def live_mem_ratio(self, fresh: bool = False) -> float:
        """Working-set fraction of the root limit, excluding inactive file cache."""
        if fresh:
            with self._sample_lock:
                self._sample_memory(self._read_inactive_file())
        working_mib = self.current_working_mem_mib or self.current_mem_mib
        return max(0.0, min(1.0, working_mib / self._mem_max_mib))

    def _update_heavy_memory_high(self) -> None:
        if not self._can_set_heavy_high:
            return
        working_ratio = self.current_working_mem_mib / self._mem_max_mib
        if working_ratio >= 0.70 or self.live_mem_psi_ratio >= 0.03:
            try:
                heavy_bytes = int((self.domain.heavy_parent / "memory.current").read_text())
            except (OSError, ValueError):
                return
            non_heavy_bytes = max(0, int(self.current_working_mem_mib * _MIB) - heavy_bytes)
            root_bytes = int(self._mem_max_mib * _MIB)
            target = max(256 * _MIB, min(root_bytes, int(0.92 * root_bytes) - non_heavy_bytes))
            if self._heavy_mem_high_bytes is None or abs(target - self._heavy_mem_high_bytes) >= 64 * _MIB:
                self.domain.set_heavy_memory_high(target)
                self._heavy_mem_high_bytes = target
        elif working_ratio < 0.65 and self.live_mem_psi_ratio < 0.01 and self._heavy_mem_high_bytes is not None:
            self.domain.set_heavy_memory_high(None)
            self._heavy_mem_high_bytes = None

    def start(self) -> None:
        self.reset_baseline()
        self._thread.start()

    def reset_baseline(self) -> None:
        """Reset telemetry baseline & peaks cleanly right before a timed benchmark window starts."""
        with self._sample_lock:
            self._start_s = time.monotonic()
            self._before_root = snapshot_group(self.domain.root)
            self._before_disk = read_host_diskstats()
            self.current_mem_mib = self._before_root["memory_current"] / _MIB
            inactive_file = self._before_root.get("memory_stat", {}).get("inactive_file", 0)
            self.current_working_mem_mib = max(0.0, self.current_mem_mib - inactive_file / _MIB)
            self.live_mem_psi_ratio = 0.0
            if self._heavy_mem_high_bytes is not None:
                self.domain.set_heavy_memory_high(None)
                self._heavy_mem_high_bytes = None
            self.peak_mem_mib = self.current_mem_mib
            self.peak_pids = self._before_root["pids_current"]
            self.peak_active_cores_250ms = 0.0
            self.live_active_cores = 0.0
            self.live_cpu_psi_ratio = 0.0
            self.affinity_escapes = []

    def _run(self) -> None:
        tick = 0
        next_due = time.monotonic()
        pids_fp = self.domain.root / "pids.current"
        cstat_fp = self.domain.root / "cpu.stat"
        cpu_psi_fp = self.domain.root / "cpu.pressure"
        mem_psi_fp = self.domain.root / "memory.pressure"
        baseline = None
        while not self._stop.is_set():
            with self._sample_lock:
                if baseline is not self._before_root:
                    baseline = self._before_root
                    prev_usec = baseline.get("cpu_stat", {}).get("usage_usec")
                    prev_t = self._start_s
                    first_cores = True
                    cpu_psi = _PressureWindow(
                        baseline.get("cpu_pressure", {}).get("some", {}).get("total_usec"), prev_t)
                    mem_psi = _PressureWindow(
                        baseline.get("memory_pressure", {}).get("some", {}).get("total_usec"), prev_t)
                    inactive_file_bytes = baseline.get("memory_stat", {}).get("inactive_file", 0)
                if tick % 5 == 0:
                    inactive_file_bytes = self._read_inactive_file()
                self._sample_memory(inactive_file_bytes)
                try:
                    self.peak_pids = max(self.peak_pids, int(pids_fp.read_text()))
                except (OSError, ValueError):
                    pass
                if tick % 5 == 0:
                    now_t = time.monotonic()
                    try:
                        cur_usec = read_kv_int(cstat_fp)["usage_usec"]
                        if prev_usec is not None:
                            dt = max(1e-3, now_t - prev_t)
                            cores = max(0.0, (cur_usec - prev_usec) / 1e6 / dt)
                            self.peak_active_cores_250ms = max(self.peak_active_cores_250ms, cores)
                            self.live_active_cores = cores if first_cores else 0.5 * (self.live_active_cores + cores)
                            first_cores = False
                        prev_usec = cur_usec
                        prev_t = now_t
                    except (OSError, KeyError):
                        pass
                    self.live_cpu_psi_ratio = cpu_psi.sample(cpu_psi_fp, now_t)
                    self.live_mem_psi_ratio = mem_psi.sample(mem_psi_fp, now_t)
                    self._update_heavy_memory_high()
            if tick % 10 == 0:
                esc = self.domain.verify_no_escapes()
                if esc:
                    self.affinity_escapes.extend(esc)
            tick += 1
            next_due += self.interval_s
            self._stop.wait(max(0.0, next_due - time.monotonic()))

    def summary(self) -> dict[str, Any]:
        after_root = snapshot_group(self.domain.root)
        after_disk = read_host_diskstats()
        wall_s = max(1e-6, time.monotonic() - self._start_s)
        cpu_s = (after_root["cpu_stat"]["usage_usec"] - self._before_root["cpu_stat"]["usage_usec"]) / 1e6
        c_psi = (after_root["cpu_pressure"]["some"]["total_usec"] - self._before_root["cpu_pressure"]["some"]["total_usec"]) / 1e6
        m_psi = (
            (after_root["memory_pressure"]["some"]["total_usec"] - self._before_root["memory_pressure"]["some"]["total_usec"]) / 1e6
            if "memory_pressure" in after_root and "memory_pressure" in self._before_root
            else 0.0
        )
        io_psi = (
            (after_root["io_pressure"]["some"]["total_usec"] - self._before_root["io_pressure"]["some"]["total_usec"]) / 1e6
            if "io_pressure" in after_root and "io_pressure" in self._before_root
            else 0.0
        )
        oom = after_root["memory_events"].get("oom_kill", 0) - self._before_root["memory_events"].get("oom_kill", 0)
        return {
            "wall_s": round(wall_s, 3),
            "cpu_s": round(cpu_s, 3),
            "mean_cores": round(cpu_s / wall_s, 2),
            "peak_active_cores_250ms": round(self.peak_active_cores_250ms, 2),
            "cpu_psi_some_pct": round(c_psi / wall_s * 100.0, 2),
            "mem_psi_some_pct": round(m_psi / wall_s * 100.0, 2),
            "io_psi_some_pct": round(io_psi / wall_s * 100.0, 2),
            "peak_mem_mib": round(self.peak_mem_mib, 1),
            "peak_pids": self.peak_pids,
            "oom_kills": oom,
            "affinity_escapes": len(self.affinity_escapes),
            "disk_read_mib": round(max(0, after_disk["read_sectors"] - self._before_disk["read_sectors"]) * 512.0 / (1024 * 1024), 2),
            "disk_write_mib": round(max(0, after_disk["write_sectors"] - self._before_disk["write_sectors"]) * 512.0 / (1024 * 1024), 2),
        }

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        return self.summary()
