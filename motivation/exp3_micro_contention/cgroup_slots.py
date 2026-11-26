"""Delegated cgroup v2 multi-slot cpuset domain and 50 ms telemetry sampler for Experiment 3."""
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
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(out)


def partition_cpus(cpus: list[int], n_slots: int) -> list[list[int]]:
    """Split a list of CPUs into n_slots equal disjoint contiguous slices."""
    ordered = sorted(cpus)
    if n_slots < 1 or len(ordered) % n_slots != 0:
        raise ValueError(f"Cannot partition {len(ordered)} CPUs evenly into {n_slots} slots")
    width = len(ordered) // n_slots
    return [ordered[i * width : (i + 1) * width] for i in range(n_slots)]


def read_kv_int(path: Path) -> dict[str, int]:
    return {k: int(v) for k, v in (line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def read_psi(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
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


def snapshot_cgroup(group: Path) -> dict[str, Any]:
    return {
        "cpu_stat": read_kv_int(group / "cpu.stat"),
        "cpu_pressure": read_psi(group / "cpu.pressure"),
        "memory_current": int((group / "memory.current").read_text(encoding="utf-8").strip()),
        "memory_events": read_kv_int(group / "memory.events"),
        "pids_current": int((group / "pids.current").read_text(encoding="utf-8").strip()),
        "cpuset_effective": (group / "cpuset.cpus.effective").read_text(encoding="utf-8").strip(),
    }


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
        raise RuntimeError(f"Failed to drain cgroup {group}: remaining pids {remaining}")


@dataclass
class MultiSlotCgroupDomain:
    """Delegated cgroup v2 root containing dynamically configurable child slots."""
    root: Path
    slots: dict[str, Path]
    total_cpus: list[int]
    numa_node: int
    memory_max_gib: int

    @classmethod
    def create(
        cls,
        total_cpus: list[int],
        slot_names: list[str],
        numa_node: int = 1,
        memory_max_gib: int = 32,
        pids_max: int = 16384,
        prefix: str = "agentos_exp3",
    ) -> "MultiSlotCgroupDomain":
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
        slots: dict[str, Path] = {}
        try:
            (root / "cpuset.mems").write_text(f"{numa_node}\n", encoding="utf-8")
            (root / "cpuset.cpus").write_text(format_cpu_list(ordered) + "\n", encoding="utf-8")
            (root / "memory.max").write_text(f"{memory_max_gib * 2**30}\n", encoding="utf-8")
            (root / "memory.swap.max").write_text("0\n", encoding="utf-8")
            (root / "pids.max").write_text(f"{pids_max}\n", encoding="utf-8")
            (root / "cgroup.subtree_control").write_text("+cpuset +memory +pids\n", encoding="utf-8")

            for name in slot_names:
                g = root / name
                g.mkdir()
                (g / "cpuset.mems").write_text(f"{numa_node}\n", encoding="utf-8")
                (g / "cpuset.cpus").write_text(format_cpu_list(ordered) + "\n", encoding="utf-8")
                slots[name] = g

            return cls(
                root=root,
                slots=slots,
                total_cpus=ordered,
                numa_node=numa_node,
                memory_max_gib=memory_max_gib,
            )
        except BaseException:
            for g in slots.values():
                if g.exists():
                    kill_cgroup_procs(g)
                    g.rmdir()
            if root.exists():
                kill_cgroup_procs(root)
                root.rmdir()
            raise

    def set_slot_cpus(self, mapping: dict[str, list[int]]) -> None:
        full_s = format_cpu_list(self.total_cpus) + "\n"
        for name in mapping:
            (self.slots[name] / "cpuset.cpus").write_text(full_s, encoding="utf-8")
        for name, cpus in mapping.items():
            target = sorted(cpus)
            if not set(target).issubset(set(self.total_cpus)):
                raise ValueError(f"Slot {name} CPUs {target} exceed root {self.total_cpus}")
            (self.slots[name] / "cpuset.cpus").write_text(format_cpu_list(target) + "\n", encoding="utf-8")
            eff = parse_cpu_range((self.slots[name] / "cpuset.cpus.effective").read_text(encoding="utf-8"))
            if eff != target:
                raise RuntimeError(f"cpuset mismatch for {name}: expected {target}, got {eff}")

    def verify_affinities(self, mapping: dict[str, list[int]]) -> list[dict[str, Any]]:
        escapes: list[dict[str, Any]] = []
        for name, allowed in mapping.items():
            allowed_set = set(allowed)
            g = self.slots[name]
            for pid_str in (g / "cgroup.procs").read_text(encoding="utf-8").split():
                try:
                    actual = os.sched_getaffinity(int(pid_str))
                    if not actual.issubset(allowed_set):
                        escapes.append({"slot": name, "pid": int(pid_str), "actual": sorted(actual), "allowed": allowed})
                except ProcessLookupError:
                    pass
        return escapes

    def snapshot_all(self, slot_names: list[str] | None = None) -> dict[str, Any]:
        names = slot_names if slot_names is not None else list(self.slots.keys())
        return {
            "root": snapshot_cgroup(self.root),
            "slots": {n: snapshot_cgroup(self.slots[n]) for n in names},
        }

    def close(self) -> None:
        for g in list(self.slots.values()):
            if g.exists():
                kill_cgroup_procs(g)
                g.rmdir()
        if self.root.exists():
            kill_cgroup_procs(self.root)
            self.root.rmdir()


class DomainTelemetry:
    """50 ms cgroup + SMT-sibling host background auditor."""

    def __init__(
        self,
        domain: MultiSlotCgroupDomain,
        active_mapping: dict[str, list[int]],
        interval_s: float = 0.05,
        smt_offset: int = 64,
    ) -> None:
        self.domain = domain
        self.mapping = active_mapping
        self.interval_s = interval_s
        self.watch_cpus = sorted(set(domain.total_cpus + [c + smt_offset for c in domain.total_cpus if c + smt_offset < 128]))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.before: dict[str, Any] = {}
        self.after: dict[str, Any] = {}
        self.host_before: dict[str, list[int]] = {}
        self.host_after: dict[str, list[int]] = {}
        self.affinity_escapes: list[dict[str, Any]] = []
        self.sample_count = 0
        self.start_s = 0.0
        self.end_s = 0.0

    def start(self) -> None:
        self.start_s = time.monotonic()
        self.before = self.domain.snapshot_all(list(self.mapping.keys()))
        self.host_before = read_host_cpu_ticks(self.watch_cpus)
        self._thread.start()

    def _run(self) -> None:
        tick = 0
        next_due = time.monotonic()
        while not self._stop.is_set():
            self.sample_count += 1
            if tick % 10 == 0:
                esc = self.domain.verify_affinities(self.mapping)
                if esc:
                    self.affinity_escapes.extend(esc)
            tick += 1
            next_due += self.interval_s
            rem = max(0.0, next_due - time.monotonic())
            self._stop.wait(rem)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        self.end_s = time.monotonic()
        self.after = self.domain.snapshot_all(list(self.mapping.keys()))
        self.host_after = read_host_cpu_ticks(self.watch_cpus)
        wall_s = max(1e-6, self.end_s - self.start_s)

        def _delta(b: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
            cpu_s = (a["cpu_stat"]["usage_usec"] - b["cpu_stat"]["usage_usec"]) / 1e6
            psi_some_s = (a["cpu_pressure"]["some"]["total_usec"] - b["cpu_pressure"]["some"]["total_usec"]) / 1e6
            psi_full_s = (a["cpu_pressure"]["full"]["total_usec"] - b["cpu_pressure"]["full"]["total_usec"]) / 1e6
            oom = a["memory_events"].get("oom_kill", 0) - b["memory_events"].get("oom_kill", 0)
            return {
                "cpu_s": cpu_s,
                "mean_cores": cpu_s / wall_s,
                "cpu_psi_some_s": psi_some_s,
                "cpu_psi_some_frac": psi_some_s / wall_s,
                "cpu_psi_full_s": psi_full_s,
                "cpu_psi_full_frac": psi_full_s / wall_s,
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

        return {
            "wall_s": wall_s,
            "sample_count": self.sample_count,
            "affinity_escapes": self.affinity_escapes,
            "root": _delta(self.before["root"], self.after["root"]),
            "slots": {n: _delta(self.before["slots"][n], self.after["slots"][n]) for n in self.mapping},
            "smt_sibling_busy_mean": (sum(smt_busy.values()) / len(smt_busy)) if smt_busy else None,
            "smt_sibling_busy_max": max(smt_busy.values()) if smt_busy else None,
        }
