#!/usr/bin/env python3
"""Runner for Experiment 3: Micro-level intra-pool contention (3a, 3b) and core-scaling differentiation (3c).

Must be executed inside a user systemd scope (`systemd-run --user --scope --quiet --collect`)
so delegated Linux cgroup v2 cpuset/memory/pids isolation works cleanly without sudo.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time
from typing import Any

import cgroup_slots
import workloads


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_suite_3c(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    corpus_index: dict[str, dict[str, Any]],
    total_cpus: list[int],
    repeats: int,
    smoke: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Sub-experiment 3c: 1/2/4/8 core scaling + 8c_tcap1 on real 537-trace high-CPU calls & controlled refs."""
    real_specs = workloads.REAL_3C_CALLS[:4] if smoke else workloads.REAL_3C_CALLS
    ctrl_specs = workloads.CONTROLLED_3C_CALLS[:2] if smoke else workloads.CONTROLLED_3C_CALLS

    configs = [
        {"name": "1c", "cpus": total_cpus[:1], "max_threads": None},
        {"name": "2c", "cpus": total_cpus[:2], "max_threads": None},
        {"name": "4c", "cpus": total_cpus[:4], "max_threads": None},
        {"name": "8c", "cpus": total_cpus[:8], "max_threads": None},
        {"name": "8c_t1", "cpus": total_cpus[:8], "max_threads": 1},
    ]

    slot_cg = domain.slots["s0"]
    records: list[dict[str, Any]] = []
    t_suite0 = time.monotonic()

    all_items = [("real", x) for x in real_specs] + [("controlled", x) for x in ctrl_specs]
    for kind, item in all_items:
        with tempfile.TemporaryDirectory(prefix=f"exp3c_{item['id']}_") as td:
            domain.set_slot_cpus({"s0": total_cpus[:8]})
            if kind == "real":
                pcall = workloads.prepare_real_call(item, corpus_index, Path(td), slot_cg)
            else:
                pcall = workloads.prepare_controlled_call(item, Path(td))

            # 1 untimed warm-up run on 4 cores to eliminate cold page-cache / font-cache artifacts
            domain.set_slot_cpus({"s0": total_cpus[:4]})
            warm = workloads.exec_prepared_call(pcall, slot_cg, max_threads=None, timeout_s=90.0)
            if not warm["ok"]:
                print(f"[3c WARN] warmup failed for {pcall.call_id}: rc={warm['returncode']} {warm['error']}")

            for rep in range(repeats):
                # Rotate/reverse config order across repeats to cancel any slow host drift
                order = list(configs)
                if rep % 2 == 1:
                    order.reverse()
                elif rep > 0:
                    shift = rep % len(order)
                    order = order[shift:] + order[:shift]

                for cfg in order:
                    domain.set_slot_cpus({"s0": cfg["cpus"]})
                    tel = cgroup_slots.DomainTelemetry(domain, {"s0": cfg["cpus"]})
                    tel.start()
                    res = workloads.exec_prepared_call(pcall, slot_cg, max_threads=cfg["max_threads"], timeout_s=90.0)
                    tsum = tel.stop()
                    rec = {
                        "call_id": pcall.call_id,
                        "family": pcall.family,
                        "kind": pcall.kind,
                        "label": pcall.label,
                        "repeat": rep,
                        "config": cfg["name"],
                        "n_cpus": len(cfg["cpus"]),
                        "max_threads": cfg["max_threads"],
                        "wall_s": res["wall_s"],
                        "cpu_s": tsum["slots"]["s0"]["cpu_s"],
                        "mean_cores": tsum["slots"]["s0"]["mean_cores"],
                        "ok": res["ok"],
                        "returncode": res["returncode"],
                        "error": res["error"],
                        "affinity_escapes": len(tsum["affinity_escapes"]),
                        "oom_kills": tsum["root"]["oom_kills"],
                        "smt_sibling_busy_mean": tsum["smt_sibling_busy_mean"],
                    }
                    records.append(rec)
        # Compact live progress line per workload
        sub = [r for r in records if r["call_id"] == item["id"]]
        by_cfg = {c["name"]: [r for r in sub if r["config"] == c["name"]] for c in configs}
        msg = " | ".join(
            f"{cn}={sum(r['wall_s'] for r in rs)/len(rs):.2f}s({sum(r['cpu_s'] for r in rs)/len(rs):.1f}c)"
            for cn, rs in by_cfg.items() if rs
        )
        print(f"[3c] {item['id']:20s} | {msg}", flush=True)

    out = {
        "suite": "3c_core_scaling",
        "total_cpus": total_cpus[:8],
        "repeats": repeats,
        "smoke": smoke,
        "elapsed_s": time.monotonic() - t_suite0,
        "records": records,
    }
    (out_dir / "exp3_3c.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _run_concurrent_batch_trial(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    calls: list[workloads.PreparedCall],
    policy_name: str,
    slot_cpu_map: dict[str, list[int]],
    max_threads: int | None,
    concurrency_cap: int | None,
) -> dict[str, Any]:
    """Execute a simultaneous batch of N calls under the specified intra-pool policy."""
    domain.set_slot_cpus(slot_cpu_map)
    slot_names = list(slot_cpu_map.keys())

    # If multiple disjoint slots exist, assign each executing call an exclusive slot via queue
    slot_q: queue.Queue[str] | None = None
    sem: threading.Semaphore | None = None
    if len(slot_names) > 1:
        slot_q = queue.Queue()
        for sn in slot_names:
            slot_q.put(sn)
    elif concurrency_cap is not None:
        sem = threading.Semaphore(concurrency_cap)

    tel = cgroup_slots.DomainTelemetry(domain, slot_cpu_map)
    call_results: list[dict[str, Any]] = [{} for _ in calls]
    t_trial0 = 0.0

    def worker(idx: int, pcall: workloads.PreparedCall) -> None:
        t_arrive = time.monotonic() - t_trial0
        chosen_slot = slot_names[0]
        if slot_q is not None:
            chosen_slot = slot_q.get()
        elif sem is not None:
            sem.acquire()
        t_admit = time.monotonic() - t_trial0
        try:
            res = workloads.exec_prepared_call(pcall, domain.slots[chosen_slot], max_threads=max_threads, timeout_s=120.0)
        finally:
            if slot_q is not None:
                slot_q.put(chosen_slot)
            elif sem is not None:
                sem.release()
        t_end = time.monotonic() - t_trial0
        call_results[idx] = {
            "idx": idx,
            "call_id": pcall.call_id,
            "family": pcall.family,
            "slot": chosen_slot,
            "arrive_s": t_arrive,
            "admit_s": t_admit,
            "end_s": t_end,
            "wait_s": max(0.0, t_admit - t_arrive),
            "exec_s": res["wall_s"],
            "total_s": max(0.0, t_end - t_arrive),
            "ok": res["ok"],
            "returncode": res["returncode"],
            "error": res["error"],
        }

    tel.start()
    t_trial0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i, c)) for i, c in enumerate(calls)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    makespan_s = time.monotonic() - t_trial0
    tsum = tel.stop()

    all_ok = all(r["ok"] for r in call_results) and (len(tsum["affinity_escapes"]) == 0) and (tsum["root"]["oom_kills"] == 0)
    return {
        "policy": policy_name,
        "makespan_s": makespan_s,
        "all_ok": all_ok,
        "telemetry": tsum,
        "calls": call_results,
    }


def run_suite_3a(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    corpus_index: dict[str, dict[str, Any]],
    total_cpus: list[int],
    repeats: int,
    smoke: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Sub-experiment 3a: Fixed 8-core intra-pool contention on (A) real heavy batch & (B) true-parallel batch."""
    cpus8 = total_cpus[:8]
    t_suite0 = time.monotonic()
    batches_out: dict[str, Any] = {}

    # --- Batch A: 8 real recorded heavy calls ---
    real_batch_ids = [
        "real_bcb_99", "real_bcb_726", "real_bcb_623", "real_bcb_880",
        "real_bcb_926", "real_bcb_57", "real_swe_zarr", "real_swe_dask",
    ]
    if smoke:
        real_batch_ids = real_batch_ids[:4]
    spec_map = {x["id"]: x for x in workloads.REAL_3C_CALLS}

    with tempfile.TemporaryDirectory(prefix="exp3a_real_") as td:
        domain.set_slot_cpus({"s0": cpus8})
        real_calls = [
            workloads.prepare_real_call(spec_map[cid], corpus_index, Path(td) / f"item_{i}", domain.slots["s0"])
            for i, cid in enumerate(real_batch_ids)
        ]
        # Warm up each workspace once before timing
        for c in real_calls:
            workloads.exec_prepared_call(c, domain.slots["s0"], max_threads=1, timeout_s=60.0)

        parts4 = cgroup_slots.partition_cpus(cpus8, 4)
        real_policies = [
            ("os_shared_uncapped", {"s0": cpus8}, None, None),
            ("shared_tcap1", {"s0": cpus8}, 1, None),
            ("cap_k2_uncapped", {"s0": cpus8}, None, 2),
            ("slot_k4_iso_tcap1", {f"s{i}": parts4[i] for i in range(4)}, 1, None),
        ]
        real_trials: list[dict[str, Any]] = []
        for rep in range(repeats):
            order = list(real_policies)
            if rep % 2 == 1:
                order.reverse()
            for pname, smap, mthr, kcap in order:
                tr = _run_concurrent_batch_trial(domain, real_calls, pname, smap, mthr, kcap)
                tr["repeat"] = rep
                real_trials.append(tr)
                print(
                    f"[3a real rep={rep}] {pname:20s} makespan={tr['makespan_s']:.2f}s "
                    f"cpu={tr['telemetry']['root']['cpu_s']:.1f}s psi_some={tr['telemetry']['root']['cpu_psi_some_frac']*100:.1f}% ok={tr['all_ok']}",
                    flush=True,
                )
        batches_out["real_heavy_batch"] = {"n_calls": len(real_calls), "call_ids": real_batch_ids, "trials": real_trials}

    # --- Batch B: 8 concurrent true-parallel BLAS calls (8x ctrl_numpy_gemm, identical work for zero straggler bias) ---
    ctrl_map = {x["id"]: x for x in workloads.CONTROLLED_3C_CALLS}
    par_ids = (["ctrl_numpy_gemm"] * 4) if smoke else (["ctrl_numpy_gemm"] * 8)

    with tempfile.TemporaryDirectory(prefix="exp3a_par_") as td:
        domain.set_slot_cpus({"s0": cpus8})
        par_calls = [
            workloads.prepare_controlled_call(ctrl_map[cid], Path(td) / f"item_{i}")
            for i, cid in enumerate(par_ids)
        ]
        # Warm up once
        workloads.exec_prepared_call(par_calls[0], domain.slots["s0"], max_threads=4, timeout_s=60.0)

        parts2 = cgroup_slots.partition_cpus(cpus8, 2)
        parts4 = cgroup_slots.partition_cpus(cpus8, 4)
        par_policies = [
            ("os_shared_uncapped", {"s0": cpus8}, None, None),
            ("shared_tcap1", {"s0": cpus8}, 1, None),
            ("slot_k2_c4_t4", {f"s{i}": parts2[i] for i in range(2)}, 4, None),
            ("slot_k4_c2_t2", {f"s{i}": parts4[i] for i in range(4)}, 2, None),
        ]
        par_trials: list[dict[str, Any]] = []
        for rep in range(repeats):
            order = list(par_policies)
            if rep % 2 == 1:
                order.reverse()
            for pname, smap, mthr, kcap in order:
                tr = _run_concurrent_batch_trial(domain, par_calls, pname, smap, mthr, kcap)
                tr["repeat"] = rep
                par_trials.append(tr)
                print(
                    f"[3a par  rep={rep}] {pname:20s} makespan={tr['makespan_s']:.2f}s "
                    f"cpu={tr['telemetry']['root']['cpu_s']:.1f}s psi_some={tr['telemetry']['root']['cpu_psi_some_frac']*100:.1f}% ok={tr['all_ok']}",
                    flush=True,
                )
        batches_out["ctrl_parallel_batch"] = {"n_calls": len(par_calls), "call_ids": par_ids, "trials": par_trials}

    out = {
        "suite": "3a_concurrent_contention",
        "total_cpus": cpus8,
        "repeats": repeats,
        "smoke": smoke,
        "elapsed_s": time.monotonic() - t_suite0,
        "batches": batches_out,
    }
    (out_dir / "exp3_3a.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _run_3b_mixed_trial(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    schedule: list[dict[str, Any]],
    light_calls: list[workloads.PreparedCall],
    heavy_calls: list[workloads.PreparedCall],
    policy_name: str,
    cpus4: list[int],
) -> dict[str, Any]:
    """Replay exact mixed real-tool arrival schedule on fixed 4 physical cores under one policy."""
    if policy_name in ("os_shared", "fifo_cap_k2", "split_cap_shared"):
        smap = {"s0": cpus4}
    elif policy_name == "split_iso_tcap":
        # Dedicated 1-core fast-lane for pre-exec predicted light calls, 3 cores for heavy queue
        smap = {"light": cpus4[:1], "heavy": cpus4[1:4]}
    else:
        raise ValueError(policy_name)

    domain.set_slot_cpus(smap)

    # Strict FIFO queue concurrency gate (guaranteed FIFO ordering, unlike Semaphore wakeups)
    class FifoGate:
        def __init__(self, cap: int) -> None:
            self._cap = cap
            self._in_use = 0
            self._waiters: deque[threading.Event] = deque()
            self._lock = threading.Lock()

        def acquire(self) -> None:
            ev: threading.Event | None = None
            with self._lock:
                if self._in_use < self._cap and not self._waiters:
                    self._in_use += 1
                    return
                ev = threading.Event()
                self._waiters.append(ev)
            ev.wait()

        def release(self) -> None:
            with self._lock:
                if self._waiters:
                    nxt = self._waiters.popleft()
                    nxt.set()
                else:
                    self._in_use -= 1

    global_gate = FifoGate(2) if policy_name == "fifo_cap_k2" else None
    heavy_gate = FifoGate(2) if policy_name in ("split_cap_shared", "split_iso_tcap") else None

    tel = cgroup_slots.DomainTelemetry(domain, smap)
    results: list[dict[str, Any]] = [{} for _ in schedule]
    t0 = 0.0

    def handle_event(ev: dict[str, Any]) -> None:
        seq = ev["seq"]
        pcall = light_calls[ev["pool_idx"]] if ev["true_class"] == "light" else heavy_calls[ev["pool_idx"]]
        pred_heavy = pcall.predicted_heavy

        # Wait until exact deterministic arrival timestamp
        sleep_s = (t0 + ev["arrival_s"]) - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)
        t_arrive = time.monotonic() - t0

        gate_used: FifoGate | None = None
        if policy_name == "fifo_cap_k2":
            gate_used = global_gate
        elif policy_name in ("split_cap_shared", "split_iso_tcap") and pred_heavy:
            gate_used = heavy_gate

        if gate_used is not None:
            gate_used.acquire()
        t_admit = time.monotonic() - t0

        if policy_name == "split_iso_tcap":
            target_cg = domain.slots["heavy"] if pred_heavy else domain.slots["light"]
            mthr = 1 if pred_heavy else None
        else:
            target_cg = domain.slots["s0"]
            mthr = None

        try:
            res = workloads.exec_prepared_call(pcall, target_cg, max_threads=mthr, timeout_s=120.0)
        finally:
            if gate_used is not None:
                gate_used.release()
        t_end = time.monotonic() - t0

        results[seq] = {
            "seq": seq,
            "call_id": pcall.call_id,
            "true_class": ev["true_class"],
            "predicted_heavy": pred_heavy,
            "scheduled_arrival_s": ev["arrival_s"],
            "actual_arrival_s": t_arrive,
            "admit_s": t_admit,
            "end_s": t_end,
            "wait_s": max(0.0, t_admit - t_arrive),
            "exec_s": res["wall_s"],
            "total_s": max(0.0, t_end - t_arrive),
            "ok": res["ok"],
            "returncode": res["returncode"],
            "error": res["error"],
        }

    tel.start()
    t0 = time.monotonic()
    threads = [threading.Thread(target=handle_event, args=(ev,)) for ev in schedule]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    makespan_s = time.monotonic() - t0
    tsum = tel.stop()

    all_ok = all(r["ok"] for r in results) and (len(tsum["affinity_escapes"]) == 0) and (tsum["root"]["oom_kills"] == 0)
    return {
        "policy": policy_name,
        "makespan_s": makespan_s,
        "all_ok": all_ok,
        "telemetry": tsum,
        "calls": results,
    }


def run_suite_3b(
    domain: cgroup_slots.MultiSlotCgroupDomain,
    corpus_index: dict[str, dict[str, Any]],
    total_cpus: list[int],
    repeats: int,
    smoke: bool,
    out_dir: Path,
) -> dict[str, Any]:
    """Sub-experiment 3b: Fixed 4-core HOL blocking under naive FIFO cap vs pre-exec light/heavy split."""
    cpus4 = total_cpus[:4]
    t_suite0 = time.monotonic()

    n_light = 16 if smoke else 40
    n_heavy = 4 if smoke else 10
    window_s = 5.0 if smoke else 12.0
    schedule = workloads.generate_3b_arrival_schedule(n_light=n_light, n_heavy=n_heavy, window_s=window_s, seed=20261123)

    # 10 distinct real heavy calls (6 BCB + 4 SWE) & 10 distinct real light calls cycled cleanly into per-event workspaces
    heavy_order_ids = [
        "real_bcb_99", "real_swe_pint", "real_bcb_726", "real_bcb_623", "real_swe_nx",
        "real_bcb_880", "real_bcb_926", "real_swe_dask", "real_bcb_57", "real_swe_zarr",
    ]
    heavy_spec_map = {x["id"]: x for x in workloads.REAL_3C_CALLS}

    with tempfile.TemporaryDirectory(prefix="exp3b_mixed_") as td:
        domain.set_slot_cpus({"s0": cpus4})
        light_calls = [
            workloads.prepare_real_call(
                workloads.REAL_LIGHT_CALLS[i % len(workloads.REAL_LIGHT_CALLS)],
                corpus_index,
                Path(td) / f"light_{i}",
                domain.slots["s0"],
            )
            for i in range(n_light)
        ]
        heavy_calls = [
            workloads.prepare_real_call(
                heavy_spec_map[heavy_order_ids[i % len(heavy_order_ids)]],
                corpus_index,
                Path(td) / f"heavy_{i}",
                domain.slots["s0"],
            )
            for i in range(n_heavy)
        ]

        # Warm up unique tool workspaces once before trial timing
        for c in heavy_calls:
            workloads.exec_prepared_call(c, domain.slots["s0"], max_threads=1, timeout_s=60.0)
        for c in light_calls[: len(workloads.REAL_LIGHT_CALLS)]:
            workloads.exec_prepared_call(c, domain.slots["s0"], max_threads=None, timeout_s=30.0)

        # Verify Exp 5a pre-exec classifier accuracy on this exact mixed stream
        pred_light_correct = sum(1 for c in light_calls if not c.predicted_heavy)
        pred_heavy_correct = sum(1 for c in heavy_calls if c.predicted_heavy)

        policies = ["os_shared", "fifo_cap_k2", "split_cap_shared", "split_iso_tcap"]
        trials: list[dict[str, Any]] = []
        for rep in range(repeats):
            order = list(policies)
            if rep % 2 == 1:
                order.reverse()
            for pname in order:
                tr = _run_3b_mixed_trial(domain, schedule, light_calls, heavy_calls, pname, cpus4)
                tr["repeat"] = rep
                trials.append(tr)
                lt = [r["total_s"] for r in tr["calls"] if r["true_class"] == "light"]
                lw = [r["wait_s"] for r in tr["calls"] if r["true_class"] == "light"]
                lt_s = sorted(lt)
                p95 = lt_s[min(len(lt_s) - 1, int(0.95 * (len(lt_s) - 1)))]
                print(
                    f"[3b rep={rep}] {pname:18s} light_mean={sum(lt)/len(lt)*1000:6.1f}ms "
                    f"light_p95={p95*1000:7.1f}ms light_wait={sum(lw)/len(lw)*1000:6.1f}ms "
                    f"makespan={tr['makespan_s']:.2f}s ok={tr['all_ok']}",
                    flush=True,
                )

    out = {
        "suite": "3b_hol_blocking",
        "total_cpus": cpus4,
        "repeats": repeats,
        "smoke": smoke,
        "n_light": n_light,
        "n_heavy": n_heavy,
        "window_s": window_s,
        "preexec_classifier_audit": {
            "light_correctly_routed": pred_light_correct,
            "light_total": n_light,
            "heavy_correctly_routed": pred_heavy_correct,
            "heavy_total": n_heavy,
        },
        "elapsed_s": time.monotonic() - t_suite0,
        "trials": trials,
    }
    (out_dir / "exp3_3b.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=workloads.DEFAULT_CORPUS)
    p.add_argument("--cpus", type=str, default="44-51", help="8 physical CPUs on NUMA 1 (3b uses first 4)")
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--suite", choices=("all", "3c", "3a", "3b"), default="all")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    total_cpus = cgroup_slots.parse_cpu_range(args.cpus)
    if len(total_cpus) < 8:
        raise ValueError(f"Experiment 3 requires 8 physical CPUs, got {total_cpus}")
    args.out.mkdir(parents=True, exist_ok=True)

    corpus_index = workloads.load_corpus_index(args.corpus)
    t_all0 = time.monotonic()

    slot_names = ["s0", "s1", "s2", "s3", "light", "heavy"]
    domain = cgroup_slots.MultiSlotCgroupDomain.create(
        total_cpus=total_cpus[:8],
        slot_names=slot_names,
        numa_node=args.numa_node,
        memory_max_gib=32,
        prefix="agentos_exp3",
    )
    root_path = str(domain.root)
    try:
        if args.suite in ("all", "3c"):
            run_suite_3c(domain, corpus_index, total_cpus[:8], args.repeats, args.smoke, args.out)
        if args.suite in ("all", "3a"):
            run_suite_3a(domain, corpus_index, total_cpus[:8], args.repeats, args.smoke, args.out)
        if args.suite in ("all", "3b"):
            run_suite_3b(domain, corpus_index, total_cpus[:8], args.repeats, args.smoke, args.out)
    finally:
        domain.close()

    leftover = Path(root_path).exists()
    meta = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_path": str(args.corpus),
        "corpus_sha256": sha256_file(args.corpus),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "cpus": total_cpus[:8],
        "numa_node": args.numa_node,
        "suite": args.suite,
        "repeats": args.repeats,
        "smoke": args.smoke,
        "total_elapsed_s": time.monotonic() - t_all0,
        "cgroup_root": root_path,
        "cgroup_leftover": leftover,
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if leftover:
        raise RuntimeError(f"Leftover cgroup detected: {root_path}")
    print(f"Experiment 3 ({args.suite}) completed cleanly in {meta['total_elapsed_s']:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
