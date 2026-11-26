"""Delegated cgroup v2 two-tier domain manager with real process-group migration & 5-dim resource auditor."""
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


def read_host_diskstats() -> dict[str, int]:
    """Sum read/write IOs and 512-byte sectors across whole block devices from /proc/diskstats."""
    reads = writes = r_sec = w_sec = 0
    ds = Path("/proc/diskstats")
    if not ds.exists():
        return {"reads": 0, "writes": 0, "read_sectors": 0, "write_sectors": 0}
    for line in ds.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        dev = parts[2]
        if WHOLE_DISK_RE.match(dev):
            reads += int(parts[3])
            r_sec += int(parts[5])
            writes += int(parts[7])
            w_sec += int(parts[9])
    return {"reads": reads, "writes": writes, "read_sectors": r_sec, "write_sectors": w_sec}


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
        fp = group / fname
        if fp.exists():
            out[key] = read_psi(fp)
    mstat_fp = group / "memory.stat"
    if mstat_fp.exists():
        ms = read_kv_int(mstat_fp)
        out["memory_stat"] = {
            "anon": ms.get("anon", 0),
            "file": ms.get("file", 0),
            "pgmajfault": ms.get("pgmajfault", 0),
            "workingset_refault_file": ms.get("workingset_refault_file", 0),
        }
    return out


def read_host_cpu_ticks(watch_cpus: list[int]) -> dict[str, list[int]]:
    wanted = {f"cpu{c}" for c in watch_cpus}
    out: dict[str, list[int]] = {}
    for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and parts[0] in wanted:
            out[parts[0]] = [int(v) for v in parts[1:9]]
    return out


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
    """Recursively migrate all live PIDs belonging to process group `pgid` into `target_cgroup`."""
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


@dataclass
class TwoTierCgroupDomain:
    """Delegated cgroup v2 root with overlapping-capable `qa`, `fast`, and `heavy` lanes."""
    root: Path
    lanes: dict[str, Path]
    total_cpus: list[int]
    numa_node: int
    memory_max_gib: int

    @classmethod
    def create(
        cls,
        total_cpus: list[int],
        numa_node: int = 1,
        memory_max_gib: int = 32,
        pids_max: int = 32768,
        prefix: str = "agentos_exp4",
    ) -> "TwoTierCgroupDomain":
        uid = os.getuid()
        self_cg = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        if f"user@{uid}.service/" not in self_cg:
            raise RuntimeError(
                "Must run under systemd-run --user --scope --quiet --collect "
                "for delegated cgroup v2 cpuset migration."
            )
        delegated = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")
        controllers = (delegated / "cgroup.controllers").read_text(encoding="utf-8").split()
        for needed in ("cpuset", "memory", "pids"):
            if needed not in controllers:
                raise RuntimeError(f"Missing delegated controller: {needed}")

        ordered = sorted(total_cpus)
        root = delegated / f"{prefix}_{uuid.uuid4().hex[:10]}"
        root.mkdir(exist_ok=False)
        lanes: dict[str, Path] = {}
        try:
            (root / "cpuset.mems").write_text(f"{numa_node}\n", encoding="utf-8")
            (root / "cpuset.cpus").write_text(format_cpu_list(ordered) + "\n", encoding="utf-8")
            (root / "memory.max").write_text(f"{memory_max_gib * 2**30}\n", encoding="utf-8")
            (root / "memory.swap.max").write_text("0\n", encoding="utf-8")
            (root / "pids.max").write_text(f"{pids_max}\n", encoding="utf-8")
            (root / "cgroup.subtree_control").write_text("+cpuset +memory +pids\n", encoding="utf-8")

            for name in ("qa", "fast", "heavy"):
                g = root / name
                g.mkdir()
                (g / "cpuset.mems").write_text(f"{numa_node}\n", encoding="utf-8")
                (g / "cpuset.cpus").write_text(format_cpu_list(ordered) + "\n", encoding="utf-8")
                lanes[name] = g

            return cls(
                root=root,
                lanes=lanes,
                total_cpus=ordered,
                numa_node=numa_node,
                memory_max_gib=memory_max_gib,
            )
        except BaseException:
            for g in lanes.values():
                if g.exists():
                    kill_cgroup_procs(g)
                    g.rmdir()
            if root.exists():
                kill_cgroup_procs(root)
                root.rmdir()
            raise

    def configure_lanes(self, mapping: dict[str, list[int]]) -> None:
        full_s = format_cpu_list(self.total_cpus) + "\n"
        for name in self.lanes:
            (self.lanes[name] / "cpuset.cpus").write_text(full_s, encoding="utf-8")
        for name, cpus in mapping.items():
            target = sorted(cpus)
            if not set(target).issubset(set(self.total_cpus)):
                raise ValueError(f"Lane {name} CPUs {target} exceed root {self.total_cpus}")
            (self.lanes[name] / "cpuset.cpus").write_text(format_cpu_list(target) + "\n", encoding="utf-8")
            eff = parse_cpu_range((self.lanes[name] / "cpuset.cpus.effective").read_text(encoding="utf-8"))
            if eff != target:
                raise RuntimeError(f"Lane {name} cpuset mismatch: expected {target}, effective {eff}")

    def verify_affinities(self, mapping: dict[str, list[int]]) -> list[dict[str, Any]]:
        escapes: list[dict[str, Any]] = []
        root_allowed = set(self.total_cpus)
        for name in mapping:
            for pid_str in (self.lanes[name] / "cgroup.procs").read_text(encoding="utf-8").split():
                try:
                    actual = os.sched_getaffinity(int(pid_str))
                    if not actual.issubset(root_allowed):
                        escapes.append({"lane": name, "pid": int(pid_str), "actual": sorted(actual), "allowed": self.total_cpus})
                except ProcessLookupError:
                    pass
        return escapes

    def snapshot_all(self) -> dict[str, Any]:
        return {
            "root": snapshot_group(self.root),
            "lanes": {n: snapshot_group(g) for n, g in self.lanes.items()},
        }

    def close(self) -> None:
        for g in list(self.lanes.values()):
            if g.exists():
                kill_cgroup_procs(g)
                g.rmdir()
        if self.root.exists():
            kill_cgroup_procs(self.root)
            self.root.rmdir()


class TrialAuditor:
    """50 ms 5-dimensional cgroup + disk + SMT-sibling background auditor."""

    def __init__(self, domain: TwoTierCgroupDomain, mapping: dict[str, list[int]], interval_s: float = 0.05) -> None:
        self.domain = domain
        self.mapping = mapping
        self.interval_s = interval_s
        self.watch_cpus = sorted(set(domain.total_cpus + [c + 64 for c in domain.total_cpus if c + 64 < 128]))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.before: dict[str, Any] = {}
        self.after: dict[str, Any] = {}
        self.host_before: dict[str, list[int]] = {}
        self.host_after: dict[str, list[int]] = {}
        self.disk_before: dict[str, int] = {}
        self.disk_after: dict[str, int] = {}
        self.affinity_escapes: list[dict[str, Any]] = []
        self.peak_mem_bytes = 0
        self.peak_anon_bytes = 0
        self.peak_file_bytes = 0
        self.peak_pids = 0
        self.peak_active_cores_250ms = 0.0
        self.mem_samples: list[int] = []
        self.pids_samples: list[int] = []
        self.start_s = 0.0
        self.end_s = 0.0

    def start(self) -> None:
        self.start_s = time.monotonic()
        self.before = self.domain.snapshot_all()
        self.host_before = read_host_cpu_ticks(self.watch_cpus)
        self.disk_before = read_host_diskstats()
        self._thread.start()

    def _run(self) -> None:
        tick = 0
        next_due = time.monotonic()
        mem_fp = self.domain.root / "memory.current"
        pids_fp = self.domain.root / "pids.current"
        mstat_fp = self.domain.root / "memory.stat"
        cstat_fp = self.domain.root / "cpu.stat"
        prev_cpu_usec = self.before["root"]["cpu_stat"]["usage_usec"]
        prev_cpu_t = self.start_s
        while not self._stop.is_set():
            try:
                mc = int(mem_fp.read_text(encoding="utf-8").strip())
                pc = int(pids_fp.read_text(encoding="utf-8").strip())
                self.mem_samples.append(mc)
                self.pids_samples.append(pc)
                if mc > self.peak_mem_bytes:
                    self.peak_mem_bytes = mc
                if pc > self.peak_pids:
                    self.peak_pids = pc
            except OSError:
                pass
            if tick % 5 == 0:
                try:
                    ms = read_kv_int(mstat_fp)
                    an = ms.get("anon", 0)
                    fl = ms.get("file", 0)
                    if an > self.peak_anon_bytes:
                        self.peak_anon_bytes = an
                    if fl > self.peak_file_bytes:
                        self.peak_file_bytes = fl
                    now_t = time.monotonic()
                    cur_usec = read_kv_int(cstat_fp)["usage_usec"]
                    dt = max(1e-3, now_t - prev_cpu_t)
                    cores_now = max(0.0, (cur_usec - prev_cpu_usec) / 1e6 / dt)
                    if cores_now > self.peak_active_cores_250ms:
                        self.peak_active_cores_250ms = cores_now
                    prev_cpu_usec = cur_usec
                    prev_cpu_t = now_t
                except OSError:
                    pass
            if tick % 10 == 0:
                esc = self.domain.verify_affinities(self.mapping)
                if esc:
                    self.affinity_escapes.extend(esc)
            tick += 1
            next_due += self.interval_s
            self._stop.wait(max(0.0, next_due - time.monotonic()))

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        self.end_s = time.monotonic()
        self.after = self.domain.snapshot_all()
        self.host_after = read_host_cpu_ticks(self.watch_cpus)
        self.disk_after = read_host_diskstats()
        wall_s = max(1e-6, self.end_s - self.start_s)

        def _delta(b: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
            cpu_s = (a["cpu_stat"]["usage_usec"] - b["cpu_stat"]["usage_usec"]) / 1e6
            psi_s = (a["cpu_pressure"]["some"]["total_usec"] - b["cpu_pressure"]["some"]["total_usec"]) / 1e6
            psi_f = (a["cpu_pressure"]["full"]["total_usec"] - b["cpu_pressure"]["full"]["total_usec"]) / 1e6
            mem_psi_s = (
                (a["memory_pressure"]["some"]["total_usec"] - b["memory_pressure"]["some"]["total_usec"]) / 1e6
                if "memory_pressure" in a and "memory_pressure" in b
                else 0.0
            )
            io_psi_s = (
                (a["io_pressure"]["some"]["total_usec"] - b["io_pressure"]["some"]["total_usec"]) / 1e6
                if "io_pressure" in a and "io_pressure" in b
                else 0.0
            )
            pgmaj = (
                a["memory_stat"].get("pgmajfault", 0) - b["memory_stat"].get("pgmajfault", 0)
                if "memory_stat" in a and "memory_stat" in b
                else 0
            )
            refault = (
                a["memory_stat"].get("workingset_refault_file", 0) - b["memory_stat"].get("workingset_refault_file", 0)
                if "memory_stat" in a and "memory_stat" in b
                else 0
            )
            oom = a["memory_events"].get("oom_kill", 0) - b["memory_events"].get("oom_kill", 0)
            return {
                "cpu_s": cpu_s,
                "mean_cores": cpu_s / wall_s,
                "cpu_psi_some_s": psi_s,
                "cpu_psi_some_frac": psi_s / wall_s,
                "cpu_psi_full_s": psi_f,
                "cpu_psi_full_frac": psi_f / wall_s,
                "mem_psi_some_frac": mem_psi_s / wall_s,
                "io_psi_some_frac": io_psi_s / wall_s,
                "pgmajfault_delta": pgmaj,
                "refault_file_delta": refault,
                "oom_kills": oom,
                "cpuset_effective": a["cpuset_effective"],
            }

        smt_busy: dict[str, float] = {}
        for c in self.domain.total_cpus:
            sib = c + 64
            k = f"cpu{sib}"
            if k in self.host_before and k in self.host_after:
                diff = [y - x for x, y in zip(self.host_before[k], self.host_after[k])]
                tot = sum(diff)
                idle = diff[3] + diff[4]
                smt_busy[str(sib)] = (tot - idle) / tot if tot > 0 else 0.0

        root_d = _delta(self.before["root"], self.after["root"])
        root_d["peak_mem_mib"] = self.peak_mem_bytes / (1024.0 * 1024.0)
        root_d["mean_mem_mib"] = (sum(self.mem_samples) / len(self.mem_samples) / (1024.0 * 1024.0)) if self.mem_samples else 0.0
        root_d["peak_anon_mib"] = self.peak_anon_bytes / (1024.0 * 1024.0)
        root_d["peak_file_mib"] = self.peak_file_bytes / (1024.0 * 1024.0)
        root_d["peak_pids"] = self.peak_pids
        root_d["mean_pids"] = (sum(self.pids_samples) / len(self.pids_samples)) if self.pids_samples else 0.0
        root_d["peak_active_cores_250ms"] = self.peak_active_cores_250ms

        host_disk = {
            "read_mib": max(0, self.disk_after["read_sectors"] - self.disk_before["read_sectors"]) * 512.0 / (1024.0 * 1024.0),
            "write_mib": max(0, self.disk_after["write_sectors"] - self.disk_before["write_sectors"]) * 512.0 / (1024.0 * 1024.0),
            "read_iops": max(0, self.disk_after["reads"] - self.disk_before["reads"]) / wall_s,
            "write_iops": max(0, self.disk_after["writes"] - self.disk_before["writes"]) / wall_s,
        }

        return {
            "wall_s": wall_s,
            "affinity_escapes": self.affinity_escapes,
            "root": root_d,
            "lanes": {n: _delta(self.before["lanes"][n], self.after["lanes"][n]) for n in self.domain.lanes},
            "host_disk": host_disk,
            "smt_sibling_busy_mean": (sum(smt_busy.values()) / len(smt_busy)) if smt_busy else None,
            "smt_sibling_busy_max": max(smt_busy.values()) if smt_busy else None,
        }
