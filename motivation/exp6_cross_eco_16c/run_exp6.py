#!/usr/bin/env python3
"""Runner for Experiment 6: 16-Physical-Core Cross-Ecosystem Scaling & Multi-Agent Oversubscription.

Must run inside a delegated user systemd scope:
  systemd-run --user --scope --quiet --collect python3 run_exp6.py ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from typing import Any

HERE = Path(__file__).resolve().parent
EXP3_DIR = HERE.parent / "exp3_micro_contention"
if str(EXP3_DIR) not in sys.path:
    sys.path.append(str(EXP3_DIR))

import cgroup_slots  # noqa: E402
import workloads as exp3_wl  # noqa: E402
import eco_workloads as ew  # noqa: E402


class RichDomainTelemetry:
    """50 ms multi-dimensional cgroup v2 + SMT-sibling auditor (CPU, Memory peak/PSI, PIDs peak, I/O PSI)."""

    def __init__(
        self,
        domain: cgroup_slots.MultiSlotCgroupDomain,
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
        self.peak_mem_bytes = 0
        self.peak_pids = 0
        self.mem_samples: list[int] = []
        self.pids_samples: list[int] = []
        self.start_s = 0.0
        self.end_s = 0.0

    def _snap(self, g: Path) -> dict[str, Any]:
        out = cgroup_slots.snapshot_cgroup(g)
        for pname in ("memory.pressure", "io.pressure"):
            fp = g / pname
            if fp.exists():
                out[pname.replace(".", "_")] = cgroup_slots.read_psi(fp)
        return out

    def start(self) -> None:
        self.start_s = time.monotonic()
        self.before = {
            "root": self._snap(self.domain.root),
            "slots": {n: self._snap(self.domain.slots[n]) for n in self.mapping},
        }
        self.host_before = cgroup_slots.read_host_cpu_ticks(self.watch_cpus)
        self._thread.start()

    def _run(self) -> None:
        tick = 0
        next_due = time.monotonic()
        mem_fp = self.domain.root / "memory.current"
        pids_fp = self.domain.root / "pids.current"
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
        self.after = {
            "root": self._snap(self.domain.root),
            "slots": {n: self._snap(self.domain.slots[n]) for n in self.mapping},
        }
        self.host_after = cgroup_slots.read_host_cpu_ticks(self.watch_cpus)
        wall_s = max(1e-6, self.end_s - self.start_s)

        def _delta(b: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
            cpu_s = (a["cpu_stat"]["usage_usec"] - b["cpu_stat"]["usage_usec"]) / 1e6
            psi_s = (a["cpu_pressure"]["some"]["total_usec"] - b["cpu_pressure"]["some"]["total_usec"]) / 1e6
            psi_f = (a["cpu_pressure"]["full"]["total_usec"] - b["cpu_pressure"]["full"]["total_usec"]) / 1e6
            m_psi = (
                (a["memory_pressure"]["some"]["total_usec"] - b["memory_pressure"]["some"]["total_usec"]) / 1e6
                if "memory_pressure" in a and "memory_pressure" in b
                else 0.0
            )
            io_psi = (
                (a["io_pressure"]["some"]["total_usec"] - b["io_pressure"]["some"]["total_usec"]) / 1e6
                if "io_pressure" in a and "io_pressure" in b
                else 0.0
            )
            oom = a["memory_events"].get("oom_kill", 0) - b["memory_events"].get("oom_kill", 0)
            return {
                "cpu_s": cpu_s,
                "mean_cores": cpu_s / wall_s,
                "cpu_psi_some_frac": psi_s / wall_s,
                "cpu_psi_full_frac": psi_f / wall_s,
                "mem_psi_some_frac": m_psi / wall_s,
                "io_psi_some_frac": io_psi / wall_s,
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
        root_d["peak_pids"] = self.peak_pids
        root_d["mean_pids"] = (sum(self.pids_samples) / len(self.pids_samples)) if self.pids_samples else 0.0
        return {
            "wall_s": wall_s,
            "affinity_escapes": self.affinity_escapes,
            "root": root_d,
            "slots": {n: _delta(self.before["slots"][n], self.after["slots"][n]) for n in self.mapping},
            "smt_sibling_busy_mean": (sum(smt_busy.values()) / len(smt_busy)) if smt_busy else None,
            "smt_sibling_busy_max": max(smt_busy.values()) if smt_busy else None,
        }


def run_suite_6a_scaling(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    corpus_index: dict[str, dict[str, Any]],
    cpus16: list[int],
    repeats: int,
    smoke: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Part 6a: 1 -> 2 -> 4 -> 8 -> 16 physical core scaling + 16c_p1 across 6 distinct tool ecosystems."""
    configs = (
        [
            {"name": "1c", "cpus": cpus16[:1], "parallelism": None},
            {"name": "4c", "cpus": cpus16[:4], "parallelism": None},
            {"name": "16c", "cpus": cpus16[:16], "parallelism": None},
            {"name": "16c_p1", "cpus": cpus16[:16], "parallelism": 1},
        ]
        if smoke
        else [
            {"name": "1c", "cpus": cpus16[:1], "parallelism": None},
            {"name": "2c", "cpus": cpus16[:2], "parallelism": None},
            {"name": "4c", "cpus": cpus16[:4], "parallelism": None},
            {"name": "8c", "cpus": cpus16[:8], "parallelism": None},
            {"name": "16c", "cpus": cpus16[:16], "parallelism": None},
            {"name": "16c_p1", "cpus": cpus16[:16], "parallelism": 1},
        ]
    )

    records: list[dict[str, Any]] = []
    t0 = time.monotonic()
    slot_cg = domain.slots["s0"]

    with tempfile.TemporaryDirectory(prefix="exp6a_") as td:
        td_path = Path(td)
        domain.set_slot_cpus({"s0": cpus16})
        wls: list[ew.EcoWorkload] = [
            ew.stage_python_real("py_bcb726", "real_bcb_726", "Python 实测: BCB/726", corpus_index, td_path / "py_bcb726", slot_cg),
            ew.stage_python_real("py_swe_zarr", "real_swe_zarr", "Python 实测: SWE/zarr", corpus_index, td_path / "py_swe_zarr", slot_cg),
            ew.stage_node_test_suite(td_path / "node_test", n_files=16 if smoke else 24, rounds=10000 if smoke else 45000),
            ew.stage_go_test_module(td_path / "go_test", n_pkgs=8 if smoke else 16, iters=90000 if smoke else 450000),
            ew.stage_cpp_ninja_build(td_path / "cpp_ninja", n_units=12 if smoke else 24),
            ew.stage_rust_cargo_build(td_path / "rust_cargo", n_crates=8 if smoke else 16),
            ew.stage_zstd_compress(td_path / "util_zstd", size_mib=12 if smoke else 36),
        ]

        for wl in wls:
            # 1 untimed warm-up on 8 cores to stabilize caches / Go stdlib build cache
            domain.set_slot_cpus({"s0": cpus16[:8]})
            warm = ew.exec_eco_workload(wl, slot_cg, parallelism=None, timeout_s=180.0)
            if not warm["ok"]:
                print(f"[6a WARN] warmup failed for {wl.wid}: rc={warm['returncode']} {warm['error']}", flush=True)

            for rep in range(repeats):
                order = list(configs)
                if rep % 2 == 1:
                    order.reverse()
                elif rep > 0:
                    order = order[2:] + order[:2]

                for cfg in order:
                    domain.set_slot_cpus({"s0": cfg["cpus"]})
                    tel = RichDomainTelemetry(domain, {"s0": cfg["cpus"]})
                    tel.start()
                    res = ew.exec_eco_workload(wl, slot_cg, parallelism=cfg["parallelism"], timeout_s=180.0)
                    tsum = tel.stop()
                    records.append(
                        {
                            "wid": wl.wid,
                            "ecosystem": wl.ecosystem,
                            "label": wl.label,
                            "scaling_class": wl.scaling_class,
                            "repeat": rep,
                            "config": cfg["name"],
                            "n_cpus": len(cfg["cpus"]),
                            "parallelism": cfg["parallelism"],
                            "wall_s": res["wall_s"],
                            "cpu_s": tsum["root"]["cpu_s"],
                            "mean_cores": tsum["root"]["mean_cores"],
                            "peak_mem_mib": tsum["root"]["peak_mem_mib"],
                            "peak_pids": tsum["root"]["peak_pids"],
                            "cpu_psi_some_frac": tsum["root"]["cpu_psi_some_frac"],
                            "ok": res["ok"] and len(tsum["affinity_escapes"]) == 0 and tsum["root"]["oom_kills"] == 0,
                            "returncode": res["returncode"],
                            "error": res["error"],
                            "smt_sibling_busy_mean": tsum["smt_sibling_busy_mean"],
                        }
                    )

            sub = [r for r in records if r["wid"] == wl.wid]
            parts = []
            for cfg in configs:
                rs = [r for r in sub if r["config"] == cfg["name"]]
                if rs:
                    mw = sum(r["wall_s"] for r in rs) / len(rs)
                    mc = sum(r["cpu_s"] for r in rs) / len(rs)
                    mp = max(r["peak_pids"] for r in rs)
                    parts.append(f"{cfg['name']}={mw:.2f}s/{mc:.1f}c/{mp}p")
            print(f"[6a] {wl.wid:12s} | " + " | ".join(parts), flush=True)

    out = {"suite": "6a_cross_eco_scaling_16c", "cpus": cpus16, "repeats": repeats, "elapsed_s": time.monotonic() - t0, "records": records}
    (out_dir / "exp6_6a.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _run_batch(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    wls: list[ew.EcoWorkload],
    policy_name: str,
    slot_map: dict[str, list[int]],
    parallelism: int | None,
) -> dict[str, Any]:
    domain.set_slot_cpus(slot_map)
    slot_names = list(slot_map.keys())
    slot_q: queue.Queue[str] | None = None
    if len(slot_names) > 1:
        slot_q = queue.Queue()
        for sn in slot_names:
            slot_q.put(sn)

    # Pre-clean all build workspaces BEFORE starting timed clock so deletion overhead isn't billed
    for wl in wls:
        wl.pre_run_clean()

    tel = RichDomainTelemetry(domain, slot_map)
    call_results: list[dict[str, Any]] = [{} for _ in wls]
    t0 = 0.0

    def worker(idx: int, wl: ew.EcoWorkload) -> None:
        t_arr = time.monotonic() - t0
        chosen = slot_q.get() if slot_q is not None else slot_names[0]
        t_adm = time.monotonic() - t0
        try:
            # Avoid double-clean inside timed exec since we cleaned upfront cleanly
            cmd, env = wl.build_cmd(parallelism)
            t_ex0 = time.monotonic()
            import subprocess
            proc = subprocess.run(
                [sys.executable, str(ew.ENTER_CGROUP), str(domain.slots[chosen]), str(wl.ws), *cmd],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=240.0,
            )
            wall_s = time.monotonic() - t_ex0
            err = None if proc.returncode == 0 else proc.stderr.decode("utf-8", errors="replace")[-220:]
            res = {"wall_s": wall_s, "ok": proc.returncode == 0, "returncode": proc.returncode, "error": err}
        except Exception as exc:
            res = {"wall_s": 0.0, "ok": False, "returncode": -1, "error": repr(exc)}
        finally:
            if slot_q is not None:
                slot_q.put(chosen)
        t_end = time.monotonic() - t0
        call_results[idx] = {
            "idx": idx,
            "wid": wl.wid,
            "slot": chosen,
            "wait_s": max(0.0, t_adm - t_arr),
            "exec_s": res["wall_s"],
            "total_s": max(0.0, t_end - t_arr),
            "ok": res["ok"],
            "returncode": res["returncode"],
            "error": res["error"],
        }

    tel.start()
    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i, w)) for i, w in enumerate(wls)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    makespan_s = time.monotonic() - t0
    tsum = tel.stop()
    all_ok = all(r["ok"] for r in call_results) and len(tsum["affinity_escapes"]) == 0 and tsum["root"]["oom_kills"] == 0
    return {
        "policy": policy_name,
        "makespan_s": makespan_s,
        "all_ok": all_ok,
        "telemetry": tsum,
        "calls": call_results,
    }


def run_suite_6b_concurrent(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    corpus_index: dict[str, dict[str, Any]],
    cpus16: list[int],
    repeats: int,
    smoke: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Part 6b: 8 concurrent agents sharing 16 physical cores across 5 ecosystems (blind vs tcap=1 vs aligned)."""
    n_agents = 4 if smoke else 8
    t0 = time.monotonic()
    parts4 = cgroup_slots.partition_cpus(cpus16, 4)
    parts8 = cgroup_slots.partition_cpus(cpus16, 8)

    batches: dict[str, Any] = {}
    eco_specs = [
        ("python_real_heavy", "Python 实测重调用 (8并发)", "low_parallel_oversub"),
        ("node_test", "Node.js `node --test` (8并发)", "true_parallel"),
        ("go_test", "Go `go test ./...` (8并发)", "true_parallel"),
        ("cpp_ninja", "C++ `ninja + g++` (8并发)", "true_parallel"),
        ("util_zstd", "通用 `zstd -T0` (8并发)", "true_parallel"),
    ]

    py_ids = [
        "real_bcb_99", "real_bcb_726", "real_bcb_623", "real_bcb_880",
        "real_bcb_926", "real_bcb_57", "real_swe_zarr", "real_swe_dask",
    ]

    for bid, blabel, sclass in eco_specs:
        with tempfile.TemporaryDirectory(prefix=f"exp6b_{bid}_") as td:
            td_path = Path(td)
            domain.set_slot_cpus({"s0": cpus16})
            wls: list[ew.EcoWorkload] = []
            for i in range(n_agents):
                sub = td_path / f"agent_{i:02d}"
                if bid == "python_real_heavy":
                    rid = py_ids[i % len(py_ids)]
                    wls.append(ew.stage_python_real(f"py_{i}", rid, rid, corpus_index, sub, domain.slots["s0"]))
                elif bid == "node_test":
                    wls.append(ew.stage_node_test_suite(sub, n_files=12 if smoke else 24, rounds=9000 if smoke else 40000))
                elif bid == "go_test":
                    wls.append(ew.stage_go_test_module(sub, n_pkgs=8 if smoke else 16, iters=80000 if smoke else 400000))
                elif bid == "cpp_ninja":
                    wls.append(ew.stage_cpp_ninja_build(sub, n_units=8 if smoke else 16))
                elif bid == "util_zstd":
                    wls.append(ew.stage_zstd_compress(sub, size_mib=12 if smoke else 28))

            # Warm up each staged workspace once (populates Go stdlib cache, page cache, etc.)
            for w in wls:
                ew.exec_eco_workload(w, domain.slots["s0"], parallelism=2, timeout_s=180.0)

            # Policy matrix: compare blind sharing, naive p=1, and aligned 4x4c & 8x2c slots
            # For Python low-parallelism oversubscription, aligned parallelism is p=1 (since >1 wastes CPU);
            # for true-parallel ecosystems, aligned parallelism matches slot width (p=4 on 4c, p=2 on 2c).
            p_k4 = 1 if sclass == "low_parallel_oversub" else 4
            p_k8 = 1 if sclass == "low_parallel_oversub" else 2
            policies = [
                ("os_shared_blind", {"s0": cpus16}, None),
                ("shared_p1", {"s0": cpus16}, 1),
                ("slot_k4_c4_aligned", {f"s{i}": parts4[i] for i in range(4)}, p_k4),
                ("slot_k8_c2_aligned", {f"s{i}": parts8[i] for i in range(8)}, p_k8),
            ]
            if smoke:
                policies = [policies[0], policies[1], policies[2]]

            trials: list[dict[str, Any]] = []
            for rep in range(repeats):
                order = list(policies)
                if rep % 2 == 1:
                    order.reverse()
                for pname, smap, par in order:
                    tr = _run_batch(domain, wls, pname, smap, par)
                    tr["repeat"] = rep
                    tr["aligned_p"] = par
                    trials.append(tr)
                    rt = tr["telemetry"]["root"]
                    mean_lat = sum(c["total_s"] for c in tr["calls"]) / len(tr["calls"])
                    print(
                        f"[6b {bid:17s} r={rep}] {pname:19s} mk={tr['makespan_s']:5.2f}s mean={mean_lat:5.2f}s "
                        f"cpu={rt['cpu_s']:5.1f}s psi={rt['cpu_psi_some_frac']*100:4.1f}% "
                        f"mem={rt['peak_mem_mib']:6.0f}MiB pids={rt['peak_pids']:3d} ok={tr['all_ok']}",
                        flush=True,
                    )

            batches[bid] = {
                "label": blabel,
                "scaling_class": sclass,
                "n_agents": n_agents,
                "trials": trials,
            }

    out = {"suite": "6b_concurrent_16c", "cpus": cpus16, "n_agents": n_agents, "repeats": repeats, "elapsed_s": time.monotonic() - t0, "batches": batches}
    (out_dir / "exp6_6b.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpus", type=str, default="34-45,54,57,58,60", help="16 clean physical CPUs on NUMA 1")
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    cpus16 = cgroup_slots.parse_cpu_range(args.cpus)
    if len(cpus16) != 16:
        raise ValueError(f"Expected 16 physical CPUs, got {len(cpus16)}: {cpus16}")
    args.out.mkdir(parents=True, exist_ok=True)

    corpus_index = exp3_wl.load_corpus_index()
    slot_names = [f"s{i}" for i in range(8)]
    domain = cgroup_slots.MultiSlotCgroupDomain.create(
        cpus16, slot_names=slot_names, numa_node=args.numa_node, memory_max_gib=48, pids_max=32768, prefix="agentos_exp6"
    )
    root_path = str(domain.root)
    t_all0 = time.monotonic()
    try:
        # Diagnostic 6c: CPU visibility inside 16-core cpuset
        domain.set_slot_cpus({"s0": cpus16})
        with tempfile.TemporaryDirectory(prefix="exp6_probe_") as td:
            vis = ew.probe_cpu_visibility(domain.slots["s0"], Path(td))
        print(f"[6c visibility inside 16c cpuset] {vis}", flush=True)
        (args.out / "exp6_visibility.json").write_text(json.dumps(vis, indent=2) + "\n", encoding="utf-8")

        run_suite_6a_scaling(domain, corpus_index, cpus16, args.repeats, args.smoke, args.out)
        run_suite_6b_concurrent(domain, corpus_index, cpus16, args.repeats, args.smoke, args.out)
    finally:
        domain.close()

    leftover = Path(root_path).exists()
    meta = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpus": cpus16,
        "numa_node": args.numa_node,
        "repeats": args.repeats,
        "smoke": args.smoke,
        "total_elapsed_s": time.monotonic() - t_all0,
        "cgroup_root": root_path,
        "cgroup_leftover": leftover,
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if leftover:
        raise RuntimeError(f"Leftover cgroup: {root_path}")
    print(f"Experiment 6 finished cleanly in {meta['total_elapsed_s']:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
