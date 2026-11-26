"""Delegated cgroup v2 cpuset/memory/pids domain manager and 50 ms telemetry sampler."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import threading
import time
import uuid
from typing import Any


FAMILIES = ("qa", "bcb", "swe")


def format_cpu_list(cpus: list[int]) -> str:
    if not cpus:
        raise ValueError("CPU list cannot be empty")
    return ",".join(str(c) for c in sorted(cpus))


def parse_cpu_range(spec: str) -> list[int]:
    out: list[int] = []
    spec = spec.strip()
    if not spec:
        return out
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(out)


def compute_group_cpus(
    total_cpus: list[int],
    allocation: dict[str, int] | None,
) -> dict[str, list[int]]:
    """Compute per-family CPU sets.

    When allocation is None (shared mode), every family shares all total_cpus under Linux CFS.
    When allocation is a dict {'qa': n1, 'bcb': n2, 'swe': n3}, partitions total_cpus disjointly.
    """
    ordered = sorted(total_cpus)
    if allocation is None:
        return {fam: list(ordered) for fam in FAMILIES}
    if sum(allocation[f] for f in FAMILIES) != len(ordered):
        raise ValueError(f"Allocation {allocation} does not sum to {len(ordered)} CPUs")
    if any(allocation[f] < 1 for f in FAMILIES):
        raise ValueError(f"Every family must receive >= 1 CPU: {allocation}")
    result: dict[str, list[int]] = {}
    cursor = 0
    for fam in FAMILIES:
        cnt = allocation[fam]
        result[fam] = ordered[cursor : cursor + cnt]
        cursor += cnt
    return result


def read_kv_int(path: Path) -> dict[str, int]:
    return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}


def read_psi(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        level = parts[0]
        fields = dict(tok.split("=", 1) for tok in parts[1:])
        out[level] = {
            "avg10": float(fields["avg10"]),
            "total_usec": int(fields["total"]),
        }
    return out


def snapshot_group(group: Path) -> dict[str, Any]:
    return {
        "cpu_stat": read_kv_int(group / "cpu.stat"),
        "cpu_pressure": read_psi(group / "cpu.pressure"),
        "memory_current": int((group / "memory.current").read_text().strip()),
        "memory_events": read_kv_int(group / "memory.events"),
        "pids_current": int((group / "pids.current").read_text().strip()),
        "cpuset_effective": (group / "cpuset.cpus.effective").read_text().strip(),
    }


def read_host_cpu_ticks(watch_cpus: list[int]) -> dict[str, list[int]]:
    wanted = {f"cpu{c}" for c in watch_cpus}
    out: dict[str, list[int]] = {}
    for line in Path("/proc/stat").read_text().splitlines():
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
        pids = [int(p) for p in procs_file.read_text().split()]
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.02)
    remaining = (group / "cgroup.procs").read_text().split()
    if remaining:
        raise RuntimeError(f"Failed to drain cgroup {group}: remaining pids {remaining}")


@dataclass
class CgroupDomain:
    root: Path
    groups: dict[str, Path]
    total_cpus: list[int]
    numa_node: int
    memory_max_gib: int

    @classmethod
    def create(
        cls,
        total_cpus: list[int],
        numa_node: int = 1,
        memory_max_gib: int = 64,
        pids_max: int = 16384,
        prefix: str = "agentos_exp2",
    ) -> "CgroupDomain":
        uid = os.getuid()
        self_cg = Path("/proc/self/cgroup").read_text()
        if f"user@{uid}.service/" not in self_cg:
            raise RuntimeError(
                "Controller must run under systemd-run --user --scope --quiet --collect "
                "so delegated user@UID.service cgroup migration is permitted."
            )
        delegated = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")
        controllers = (delegated / "cgroup.controllers").read_text().split()
        for needed in ("cpuset", "memory", "pids"):
            if needed not in controllers:
                raise RuntimeError(f"Missing delegated cgroup controller: {needed}")

        root = delegated / f"{prefix}_{uuid.uuid4().hex[:10]}"
        root.mkdir(exist_ok=False)
        try:
            (root / "cpuset.mems").write_text(f"{numa_node}\n")
            (root / "cpuset.cpus").write_text(format_cpu_list(total_cpus) + "\n")
            (root / "memory.max").write_text(f"{memory_max_gib * 2**30}\n")
            (root / "memory.swap.max").write_text("0\n")
            (root / "pids.max").write_text(f"{pids_max}\n")
            (root / "cgroup.subtree_control").write_text("+cpuset +memory +pids\n")

            groups: dict[str, Path] = {}
            for fam in FAMILIES:
                g = root / fam
                g.mkdir()
                (g / "cpuset.mems").write_text(f"{numa_node}\n")
                (g / "cpuset.cpus").write_text(format_cpu_list(total_cpus) + "\n")
                groups[fam] = g
            return cls(
                root=root,
                groups=groups,
                total_cpus=sorted(total_cpus),
                numa_node=numa_node,
                memory_max_gib=memory_max_gib,
            )
        except BaseException:
            for child in list(root.iterdir()):
                if child.is_dir():
                    kill_cgroup_procs(child)
                    child.rmdir()
            root.rmdir()
            raise

    def apply_allocation(self, allocation: dict[str, int] | None) -> dict[str, list[int]]:
        """Repartition cpuset.cpus across qa/bcb/swe and verify effective CPUs."""
        mapping = compute_group_cpus(self.total_cpus, allocation)
        # First expand all children to total_cpus to avoid transient empty/disjoint conflicts
        full_str = format_cpu_list(self.total_cpus) + "\n"
        for fam in FAMILIES:
            (self.groups[fam] / "cpuset.cpus").write_text(full_str)
        for fam in FAMILIES:
            target = mapping[fam]
            (self.groups[fam] / "cpuset.cpus").write_text(format_cpu_list(target) + "\n")
            eff = parse_cpu_range((self.groups[fam] / "cpuset.cpus.effective").read_text())
            if eff != sorted(target):
                raise RuntimeError(f"cpuset mismatch for {fam}: expected {target}, effective {eff}")
        return mapping

    def verify_affinities(self, mapping: dict[str, list[int]]) -> list[dict[str, Any]]:
        """Check that all live processes in each family cgroup stay within assigned CPUs."""
        escapes: list[dict[str, Any]] = []
        for fam, allowed in mapping.items():
            allowed_set = set(allowed)
            for pid_str in (self.groups[fam] / "cgroup.procs").read_text().split():
                try:
                    actual = os.sched_getaffinity(int(pid_str))
                    if not actual.issubset(allowed_set):
                        escapes.append({"family": fam, "pid": int(pid_str), "actual": sorted(actual), "allowed": allowed})
                except ProcessLookupError:
                    pass
        return escapes

    def snapshot_all(self) -> dict[str, Any]:
        return {
            "root": snapshot_group(self.root),
            "groups": {fam: snapshot_group(self.groups[fam]) for fam in FAMILIES},
        }

    def close(self) -> None:
        for fam in FAMILIES:
            g = self.groups.get(fam)
            if g and g.exists():
                kill_cgroup_procs(g)
                g.rmdir()
        if self.root.exists():
            kill_cgroup_procs(self.root)
            self.root.rmdir()


class TrialTelemetry:
    """50 ms cgroup + host background CPU sampler running outside the experiment cpuset."""

    def __init__(
        self,
        domain: CgroupDomain,
        mapping: dict[str, list[int]],
        out_jsonl: Path,
        interval_s: float = 0.05,
        smt_offset: int = 64,
    ) -> None:
        self.domain = domain
        self.mapping = mapping
        self.out_jsonl = out_jsonl
        self.interval_s = interval_s
        self.watch_cpus = sorted(set(domain.total_cpus + [c + smt_offset for c in domain.total_cpus if c + smt_offset < 128]))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.before: dict[str, Any] = {}
        self.after: dict[str, Any] = {}
        self.host_before: dict[str, list[int]] = {}
        self.host_after: dict[str, list[int]] = {}
        self.sample_times: list[float] = []
        self.errors: list[str] = []
        self.affinity_escapes: list[dict[str, Any]] = []
        self.start_s = 0.0
        self.end_s = 0.0

    def start(self) -> None:
        self.start_s = time.monotonic()
        self.before = self.domain.snapshot_all()
        self.host_before = read_host_cpu_ticks(self.watch_cpus)
        self._thread.start()

    def _run(self) -> None:
        check_every = 10  # verify affinity every 500 ms
        tick = 0
        with self.out_jsonl.open("w", encoding="utf-8", buffering=1) as f:
            next_due = time.monotonic()
            while not self._stop.is_set():
                now = time.monotonic()
                try:
                    snap = self.domain.snapshot_all()
                    row = {"monotonic_s": now, "t_rel_s": now - self.start_s, **snap}
                    f.write(json.dumps(row) + "\n")
                    self.sample_times.append(now)
                    if tick % check_every == 0:
                        esc = self.domain.verify_affinities(self.mapping)
                        if esc:
                            self.affinity_escapes.extend(esc)
                    tick += 1
                except Exception as exc:
                    self.errors.append(repr(exc))
                next_due += self.interval_s
                rem = next_due - time.monotonic()
                if rem < 0:
                    next_due = time.monotonic()
                    rem = 0.0
                self._stop.wait(rem)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=10.0)
        self.end_s = time.monotonic()
        self.after = self.domain.snapshot_all()
        self.host_after = read_host_cpu_ticks(self.watch_cpus)
        wall_s = max(1e-6, self.end_s - self.start_s)

        gaps = [b - a for a, b in zip(self.sample_times, self.sample_times[1:])]
        gap_max = max(gaps) if gaps else 0.0

        def _delta_group(b: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
            cpu_s = (a["cpu_stat"]["usage_usec"] - b["cpu_stat"]["usage_usec"]) / 1e6
            psi_some_s = (a["cpu_pressure"]["some"]["total_usec"] - b["cpu_pressure"]["some"]["total_usec"]) / 1e6
            psi_full_s = (a["cpu_pressure"]["full"]["total_usec"] - b["cpu_pressure"]["full"]["total_usec"]) / 1e6
            oom_kills = a["memory_events"].get("oom_kill", 0) - b["memory_events"].get("oom_kill", 0)
            return {
                "cpu_s": cpu_s,
                "mean_cores": cpu_s / wall_s,
                "cpu_psi_some_s": psi_some_s,
                "cpu_psi_some_frac": psi_some_s / wall_s,
                "cpu_psi_full_s": psi_full_s,
                "cpu_psi_full_frac": psi_full_s / wall_s,
                "oom_kills": oom_kills,
                "cpuset_effective": a["cpuset_effective"],
            }

        # Compute SMT sibling background busy fraction for shared-host audit
        smt_busy: dict[str, float] = {}
        for c in self.domain.total_cpus:
            sib = c + 64
            k = f"cpu{sib}"
            if k in self.host_before and k in self.host_after:
                diff = [y - x for x, y in zip(self.host_before[k], self.host_after[k])]
                tot = sum(diff)
                idle = diff[3] + diff[4]
                smt_busy[str(sib)] = (tot - idle) / tot if tot > 0 else 0.0

        return {
            "wall_s": wall_s,
            "sample_count": len(self.sample_times),
            "sample_gap_max_s": gap_max,
            "errors": self.errors,
            "affinity_escapes": self.affinity_escapes,
            "root": _delta_group(self.before["root"], self.after["root"]),
            "groups": {
                fam: _delta_group(self.before["groups"][fam], self.after["groups"][fam])
                for fam in FAMILIES
            },
            "smt_sibling_busy_mean": (sum(smt_busy.values()) / len(smt_busy)) if smt_busy else None,
            "smt_sibling_busy_max": max(smt_busy.values()) if smt_busy else None,
        }
