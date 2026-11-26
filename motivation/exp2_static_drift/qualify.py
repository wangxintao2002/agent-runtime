#!/usr/bin/env python3
"""Pre-sweep qualification & 12-core calibration for Experiment 2.

1. Deterministically draws candidate tasks (wall_s <= 120s, fixed seed) from the 537 corpus.
2. Qualifies EVERY candidate with real host tools (zero-delay qualification strictly kept
   separate from performance measurement, per AGENTS.md) and preserves any failed candidates.
3. Saves qualified-pool.json for frozen formal sweeps.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any

from cgroup_pool import CgroupDomain, FAMILIES
from retrieval_pool import ManagedRetrievalPool
from trace_runner import TaskSpec, execute_agent_task, extract_task_spec, stage_workspace


DEFAULT_QA_PYTHON = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/.venv/bin/python")
DEFAULT_QA_DATA = Path("/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/data/wiki100k-hotpot128-20261019-v1")
DEFAULT_CPUS = list(range(40, 52))  # 12 distinct physical cores on Socket 1, NUMA node 1


def select_candidates(
    corpus_path: Path,
    per_family: int,
    max_wall_s: float,
    seed: int,
) -> list[dict[str, Any]]:
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    entries = corpus["tasks"] if isinstance(corpus, dict) else corpus

    by_fam: dict[str, list[dict[str, Any]]] = {"qa": [], "bcb": [], "swe": []}
    for e in entries:
        src = Path(e["source"])
        summary = json.loads((src / "summary.json").read_text(encoding="utf-8"))
        wall_s = float(summary.get("wall_s", 9999.0))
        if wall_s > max_wall_s:
            continue
        iid = str(e.get("instance_id", ""))
        s_low = str(src).lower()
        if iid.startswith("BigCodeBench/") or "bigcodebench" in s_low:
            fam = "bcb"
        elif "hotpot" in s_low or (len(iid) == 24 and all(c in "0123456789abcdef" for c in iid)):
            fam = "qa"
        else:
            fam = "swe"
        by_fam[fam].append(e)

    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for fam in FAMILIES:
        pool = sorted(by_fam[fam], key=lambda x: str(x.get("instance_id", "")))
        rng.shuffle(pool)
        chosen.extend(pool[:per_family])
    return chosen


def qualify_one(
    spec: TaskSpec,
    ws_base: Path,
    domain: CgroupDomain,
    qa_url: str,
) -> dict[str, Any]:
    work_root = ws_base / f"{spec.family}-{spec.instance_id.replace('/', '_')}"
    if work_root.exists():
        shutil.rmtree(work_root)
    t0 = time.monotonic()
    try:
        ws, _, env = stage_workspace(spec, work_root, qa_url)
        # Qualification uses delay_scale=0 ONLY to verify real tool execution integrity
        # (never reported as performance, per AGENTS.md).
        res = execute_agent_task(
            spec=spec,
            ws=ws,
            env=env,
            cgroup_dir=domain.groups[spec.family],
            arrival_t=0.0,
            trial_t0=time.monotonic(),
            delay_scale=0.0,
            global_tool_sem=None,
            tool_timeout_s=90.0,
        )
        ok = bool(res["ok"] and res["timed_out_calls"] == 0 and res["tool_calls"] == sum(1 for s in spec.steps if s.kind == "tool"))
        out = {
            "instance_id": spec.instance_id,
            "family": spec.family,
            "source": str(spec.source_dir),
            "qualified": ok,
            "qualify_wall_s": time.monotonic() - t0,
            "qualify_tool_exec_s": res["tool_exec_s"],
            "tool_calls": res["tool_calls"],
            "recorded_wall_s": spec.recorded_wall_s,
            "recorded_tool_s": spec.recorded_tool_s,
            "recorded_cpu_s": spec.recorded_cpu_s,
            "unexpected_errors": res["unexpected_errors"],
        }
    except Exception as exc:
        out = {
            "instance_id": spec.instance_id,
            "family": spec.family,
            "source": str(spec.source_dir),
            "qualified": False,
            "qualify_wall_s": time.monotonic() - t0,
            "qualify_tool_exec_s": None,
            "tool_calls": 0,
            "recorded_wall_s": spec.recorded_wall_s,
            "recorded_tool_s": spec.recorded_tool_s,
            "recorded_cpu_s": spec.recorded_cpu_s,
            "unexpected_errors": [f"StageException: {type(exc).__name__}: {exc}"],
        }
    finally:
        if work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-family", type=int, default=26, help="Candidate tasks per family to qualify")
    p.add_argument("--max-wall-s", type=float, default=120.0, help="Pre-registered recording wall-time eligibility filter")
    p.add_argument("--seed", type=int, default=20261121)
    p.add_argument("--qa-python", type=Path, default=DEFAULT_QA_PYTHON)
    p.add_argument("--qa-data", type=Path, default=DEFAULT_QA_DATA)
    p.add_argument("--workers", type=int, default=4, help="Qualification concurrency")
    args = p.parse_args()

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    ws_base = args.out / "tmp-workspaces"
    ws_base.mkdir(exist_ok=True)

    candidates = select_candidates(args.corpus, args.per_family, args.max_wall_s, args.seed)
    specs = [extract_task_spec(e, str(args.qa_python)) for e in candidates]
    print(f"Selected {len(specs)} candidates ({args.per_family}/family, seed={args.seed}, wall<={args.max_wall_s}s)", flush=True)

    domain = CgroupDomain.create(total_cpus=DEFAULT_CPUS, numa_node=1, memory_max_gib=64, prefix="exp2_qual")
    pool: ManagedRetrievalPool | None = None
    try:
        domain.apply_allocation(None)  # shared 12 cores for qualification
        pool = ManagedRetrievalPool(
            qa_cgroup=domain.groups["qa"],
            qa_python=args.qa_python,
            qa_data=args.qa_data,
            out_dir=args.out / "retrieval-service",
            num_workers=4,
        )
        print("Starting 4-worker real BM25+FAISS retrieval service in QA cgroup...", flush=True)
        pool.start()
        print(f"Retrieval service ready at {pool.url}", flush=True)

        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(qualify_one, s, ws_base, domain, pool.url) for s in specs]
            for i, fut in enumerate(futs, 1):
                r = fut.result()
                results.append(r)
                status = "PASS" if r["qualified"] else f"FAIL ({r['unexpected_errors'][:1]})"
                print(
                    f"  [{i:02d}/{len(specs)}] {r['family']:3s} {r['instance_id']:36s} "
                    f"calls={r['tool_calls']:2d} tool={r['qualify_tool_exec_s'] or 0:5.2f}s -> {status}",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.stop()
        domain.close()
        shutil.rmtree(ws_base, ignore_errors=True)

    by_fam_ok: dict[str, list[dict[str, Any]]] = {"qa": [], "bcb": [], "swe": []}
    by_fam_fail: dict[str, list[dict[str, Any]]] = {"qa": [], "bcb": [], "swe": []}
    for r in results:
        (by_fam_ok if r["qualified"] else by_fam_fail)[r["family"]].append(r)

    summary = {
        "purpose": "Pre-sweep real-tool functional qualification (delay_scale=0; NOT a performance result)",
        "corpus": str(args.corpus),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "seed": args.seed,
        "max_wall_s": args.max_wall_s,
        "counts": {fam: {"qualified": len(by_fam_ok[fam]), "failed": len(by_fam_fail[fam])} for fam in FAMILIES},
        "qualified": by_fam_ok,
        "failed": by_fam_fail,
    }
    out_file = args.out / "qualified-pool.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nQualification summary: {summary['counts']} -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
