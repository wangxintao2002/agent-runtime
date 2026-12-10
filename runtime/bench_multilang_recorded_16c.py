#!/usr/bin/env python3
"""Replay recorded engineering tasks in real Claude Code processes on a fixed CPU and memory budget."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP2_DIR = ROOT / "motivation" / "exp2_static_drift"
EXP6_DIR = ROOT / "motivation" / "exp6_cross_eco_16c"
TRACE_COMMON = ROOT / "motivation" / "trace" / "common"
for p in (ROOT, EXP2_DIR, EXP6_DIR, TRACE_COMMON):
    if str(p) not in sys.path:
        sys.path.append(str(p))


from runtime.bench_phase_shift_ablation import PolicyGateway  # noqa: E402
from runtime.cgroup_manager import parse_cpu_range  # noqa: E402
from runtime.claude_e2e_bench import (  # noqa: E402
    DEFAULT_QA_PYTHON,
    DEFAULT_QUALIFIED,
    _launch_real_claude,
    _summarize_trial,
    _write_claude_settings,
    pct,
    select_corpus_tasks,
)
from runtime.claude_gateway import (  # noqa: E402
    AgentOSClaudeGateway,
    SessionSpec,
    build_recorded_token_counts,
    build_recorded_turns,
)
from runtime.scheduler import AgentOSRuntime  # noqa: E402


DEFAULT_RECORDING_DIR = ROOT / "motivation" / "trace" / "runs" / "multilang_devops" / "dsv41-flash-20261126"


def load_recorded_multilang_tasks(recording_dir: Path) -> list[dict[str, Any]]:
    recording_dir = recording_dir.resolve(strict=True)
    manifest = json.loads((recording_dir / "manifest.json").read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = []
    for entry in manifest["tasks"]:
        if not entry.get("trace_complete"):
            continue
        tdir = recording_dir / entry["task"]
        if not (tdir / "workspace_initial").is_dir() or not (tdir / "prompt.txt").is_file():
            continue
        tasks.append({
            "task_id": entry["task"],
            "family": entry["family"],
            "source_dir": tdir,
            "prompt": (tdir / "prompt.txt").read_text(encoding="utf-8"),
        })
    if not tasks:
        raise RuntimeError(f"No trace_complete tasks found in {recording_dir}")
    return tasks


def run_trial(
    *,
    mode: str,
    rep: int,
    cpus: list[int],
    numa_node: int,
    ml_tasks: list[dict[str, Any]],
    extra_corpus_raw: list[dict[str, Any]] | None = None,
    delay_scale: float,
    memory_max_gib: float,
    claude_bin: str,
    copies: int = 1,
    blind_auto: bool = False,
    live_slots: int | None = None,
    order_seed: int = 0,
    steady_end_rank: int | None = None,
    agent_timeout_s: float = 360.0,
) -> dict[str, Any]:
    if mode == "baseline_claude_unmanaged":
        policy_id = "os_shared"
        rt_kwargs = dict(
            enable_prediction=False,
            enable_alignment=False,
            enable_macro_reclaim=False,
            enable_reactive_fallback=False,
            enable_online_calibration=False,
            enable_memory_backpressure=False,
            prefix="agentos_ml_base",
        )
    elif mode == "rubik_style_reactive":
        policy_id = "rubik_style_reactive"
        rt_kwargs = dict(
            enable_prediction=False,
            enable_alignment=False,
            enable_macro_reclaim=True,
            enable_reactive_fallback=True,
            enable_online_calibration=False,
            enable_memory_backpressure=False,
            prefix="agentos_ml_rubik",
        )
    elif mode == "agentos_claude_managed":
        policy_id = "agentos_full"
        rt_kwargs = dict(
            enable_prediction=True,
            enable_alignment=True,
            enable_macro_reclaim=True,
            enable_reactive_fallback=True,
            enable_online_calibration=True,
            enable_memory_backpressure=True,
            prefix="agentos_ml_full",
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    extra_specs = []
    if extra_corpus_raw:
        import trace_runner as exp2_runner

        extra_specs = [exp2_runner.extract_task_spec(entry, str(DEFAULT_QA_PYTHON)) for entry in extra_corpus_raw]
        if any(spec.family not in ("bcb", "swe") for spec in extra_specs):
            raise ValueError("Optional corpus tasks must be engineering tasks")

    with tempfile.TemporaryDirectory(prefix=f"claude_ml_{mode}_r{rep}_") as td:
        tdp = Path(td)
        # Isolated per-trial Go build cache (fair across baseline/rubik/agentos; zero cross-trial leak)
        gocache_dir = tdp / "gocache"
        gocache_dir.mkdir(parents=True, exist_ok=True)

        rt = AgentOSRuntime(
            cpus=cpus,
            numa_node=numa_node,
            memory_max_gib=memory_max_gib,
            pids_max=65536,
            reactive_trigger_s=0.25,
            **rt_kwargs,
        )
        gw: AgentOSClaudeGateway | None = None
        try:
            gw = PolicyGateway(rt, policy_id=policy_id)
            staged: list[dict[str, Any]] = []

            # Stage real DS v4.1 Flash multi-language + DevOps tasks from pristine workspace_initial
            # Interleave across families so C++/Go/Rust/Node/DevOps collide simultaneously!
            by_fam: dict[str, list[dict[str, Any]]] = {}
            for t in ml_tasks:
                by_fam.setdefault(t["family"], []).append(t)
            interleaved_ml: list[tuple[int, dict[str, Any]]] = []
            max_f = max(len(v) for v in by_fam.values())
            fam_order = [f for f in ("cpp", "rust", "go", "node", "devops") if f in by_fam] + sorted(
                f for f in by_fam if f not in {"cpp", "rust", "go", "node", "devops"}
            )
            for copy_idx in range(copies):
                for j in range(max_f):
                    for fam in fam_order:
                        lst = by_fam.get(fam, [])
                        if j < len(lst):
                            interleaved_ml.append((copy_idx, lst[j]))

            for idx, (copy_idx, task) in enumerate(interleaved_ml):
                tid = task["task_id"]
                fam = task["family"]
                work_root = tdp / f"ml_{idx:02d}_{tid}_c{copy_idx}"
                ws = work_root / "workspace"
                tmp_d = work_root / "tmp"
                work_root.mkdir(parents=True, exist_ok=True)
                tmp_d.mkdir(parents=True, exist_ok=True)
                shutil.copytree(task["source_dir"] / "workspace_initial", ws, symlinks=True)

                sid = f"ml_{idx:02d}_{fam}"
                turns = build_recorded_turns(task["source_dir"], ws, delay_scale=delay_scale)
                tc_resps = build_recorded_token_counts(task["source_dir"], delay_scale=delay_scale)
                sess_spec = SessionSpec(
                    session_id=sid,
                    agent_id=f"{tid}_c{copy_idx}",
                    task_group=("auto" if blind_auto else fam),
                    turns=turns,
                    delay_scale=delay_scale,
                    token_count_responses=tc_resps,
                )
                sess_url = gw.register_session(sess_spec)
                settings_p = work_root / "settings.json"
                _write_claude_settings(settings_p, sess_url)
                total_agents = len(interleaved_ml) + len(extra_specs)
                arrival_win = 14.0 if total_agents >= 120 else (8.0 if total_agents >= 64 else (2.5 if copies == 1 else 4.0))
                arrival_s = (idx / max(1, len(interleaved_ml) - 1)) * arrival_win
                staged.append({
                    "sid": sid,
                    "instance_id": f"{tid}_c{copy_idx}",
                    "trace_id": tid, "epoch": copy_idx, "source": task["source_dir"],
                    "family": fam,
                    "ws": ws,
                    "profile": work_root / "profile",
                    "settings": settings_p,
                    "sess_url": sess_url,
                    "env": {
                        "TMPDIR": str(tmp_d),
                        "GOCACHE": str(gocache_dir),
                        "CARGO_NET_OFFLINE": "true",
                        **{
                            k: os.environ[k]
                            for k in (
                                "CARGO_HOME",
                                "RUSTUP_HOME",
                                "GOMODCACHE",
                                "GOPROXY",
                                "PYTHONNOUSERSITE",
                                "MPLBACKEND",
                                "NPM_CONFIG_UPDATE_NOTIFIER",
                                "NPM_CONFIG_OFFLINE",
                                "BABEL_DISABLE_CACHE",
                            )
                            if os.environ.get(k)
                        },
                    },
                    "prompt": task["prompt"],
                    "arrival_s": arrival_s,
                    "launch_cg": rt.domain.fast_lane,
                })

            # Stage optional extra real recorded corpus tasks (BigCodeBench / SWE-rebench) for 160+ agent tests
            for e_idx, sp in enumerate(extra_specs):
                work_root = tdp / f"ext_{e_idx:02d}_{sp.family}"
                ws, tmp_d, task_env = exp2_runner.stage_workspace(sp, work_root, None)
                sid = f"ext_{e_idx:02d}_{sp.family}"
                turns = build_recorded_turns(sp.source_dir, ws, delay_scale=delay_scale)
                tc_resps = build_recorded_token_counts(sp.source_dir, delay_scale=delay_scale)
                sess_spec = SessionSpec(
                    session_id=sid,
                    agent_id=f"{sp.family}_{e_idx:02d}",
                    task_group=sp.family,
                    turns=turns,
                    delay_scale=delay_scale,
                    token_count_responses=tc_resps,
                )
                sess_url = gw.register_session(sess_spec)
                settings_p = work_root / "settings.json"
                _write_claude_settings(settings_p, sess_url)
                ext_win = 14.0 if (len(interleaved_ml) + len(extra_specs)) >= 120 else 8.0
                arrival_s = (e_idx / max(1, len(extra_specs) - 1)) * ext_win
                staged.append({
                    "sid": sid,
                    "instance_id": sp.instance_id,
                    "trace_id": sp.instance_id, "epoch": 0, "source": sp.source_dir,
                    "family": sp.family,
                    "ws": ws,
                    "profile": work_root / "profile",
                    "settings": settings_p,
                    "sess_url": sess_url,
                    "env": task_env,
                    "prompt": (sp.source_dir / "prompt.txt").read_text(encoding="utf-8"),
                    "arrival_s": arrival_s,
                    "launch_cg": rt.domain.fast_lane,
                })

            if live_slots is not None:
                if len(staged) <= 3 * live_slots:
                    raise ValueError("Need more than three waves to measure the fixed middle interval")

            rt.telemetry.reset_baseline()
            t0 = time.monotonic()
            measurement_start_unix = time.time()

            def _run_one(item: dict[str, Any]) -> dict[str, Any]:
                if live_slots is None and item["arrival_s"] > 0:
                    time.sleep(item["arrival_s"])
                try:
                    launch_s = time.monotonic() - t0
                    res = _launch_real_claude(
                        claude_bin=claude_bin,
                        target_cg=item["launch_cg"],
                        workspace=item["ws"],
                        profile_dir=item["profile"],
                        settings_path=item["settings"],
                        session_url=item["sess_url"],
                        prompt=item["prompt"],
                        extra_env=item["env"],
                        timeout_s=agent_timeout_s,
                    )
                finally:
                    gw.cleanup_session(item["sid"])
                finished_s = time.monotonic() - t0
                details = {}
                if live_slots is not None:
                    sess = gw.get_session(item["sid"])
                    details.update(start_s=launch_s, end_s=finished_s,
                                   expected_turns=len(sess.turns), replayed_turns=sess.turn_idx,
                                   extra_requests=sess.extra_requests)
                    if item["family"] == "bcb":
                        evidence = Path(item["env"]["BCB_TOOL_EVIDENCE"])
                        sol = item["ws"] / "solution.py"
                        last = None
                        if evidence.exists() and sol.is_file():
                            final_hash = hashlib.sha256(sol.read_bytes()).hexdigest()
                            for line in evidence.read_text().splitlines():
                                row = json.loads(line)
                                if row.get("candidate_sha256") == final_hash:
                                    last = row["report"].get("success")
                        details["final_bcb_test_passed"] = last
                return {
                    **details, "instance_id": item["instance_id"],
                    "session_id": item["sid"],
                    "task_group": item["family"],
                    **res,
                }

            if live_slots is not None:
                from runtime.sustained import drive_closed_loop
                outcomes = drive_closed_loop(staged, _run_one, live_slots, order_seed, mode)
            else:
                with ThreadPoolExecutor(max_workers=len(staged)) as ex:
                    outcomes = list(ex.map(_run_one, staged))
            makespan_s = time.monotonic() - t0

            summary = _summarize_trial(
                suite=f"multilang_mem{int(memory_max_gib)}g",
                mode=mode,
                rep=rep,
                makespan_s=makespan_s,
                agent_outcomes=outcomes,
                gw=gw,
                rt=rt,
                ret_stats=None,
            )
            if live_slots is not None:
                from runtime.sustained import summarize_sustained
                original = {item["sid"]: item["source"] for item in staged}
                workspaces = {item["sid"]: item["ws"] for item in staged}
                expected_files = {}
                observed = defaultdict(Counter)
                failures = Counter()
                for record in gw.call_records:
                    observed[record.session_id][record.tool_name] += 1
                    failures[record.session_id] += int(record.failed)
                for row in outcomes:
                    source = original[row["session_id"]]
                    if source not in expected_files:
                        original_ws = source / "workspace"
                        if row["task_group"] == "devops":
                            files = [f.name for f in original_ws.glob("*.json")
                                     if not (source/"workspace_initial"/f.name).exists()]
                        elif (original_ws/".git").exists():
                            names = subprocess.check_output(
                                ["git", "--no-optional-locks", "-C", str(original_ws),
                                 "diff", "--name-only", "-z", "HEAD", "--"])
                            files = [os.fsdecode(f) for f in names.split(b"\0") if f]
                        else:
                            files = []
                        expected_files[source] = {f: ((original_ws/f).read_bytes()
                                                   if (original_ws/f).is_file() else None) for f in files}
                    workspace = workspaces[row["session_id"]]
                    target = expected_files[source]
                    row["recorded_output_match"] = (all(
                        ((workspace/f).read_bytes() if (workspace/f).is_file() else None) == contents
                        for f, contents in target.items()) if target else None)
                    expected = Counter()
                    with (source / "events.jsonl").open() as events:
                        for raw in events:
                            payload = json.loads(raw).get("payload") or {}
                            if payload.get("hook_event_name") == "PreToolUse":
                                expected[payload["tool_name"]] += 1
                    row["tool_counts_match"] = expected == observed[row["session_id"]]
                    row["failed_tool_calls"] = failures[row["session_id"]]
                summary["measurement_start_unix"] = measurement_start_unix
                summary["sustained"] = summarize_sustained(outcomes, live_slots, steady_end_rank)
                summary["outcomes"] = outcomes
            # Add extra detail: per-family bash stats, queue wait vs exec split & top slow calls
            bash_recs = [r for r in gw.call_records if r.tool_name == "Bash"]
            fam_bash: dict[str, list[Any]] = {}
            for r in bash_recs:
                fam_bash.setdefault(r.task_group, []).append(r)
            summary["bash_wall_by_group"] = {
                g: {
                    "n": len(rs),
                    "mean_s": round(statistics.mean(r.wall_s for r in rs), 3),
                    "p95_s": round(pct([r.wall_s for r in rs], 95), 3),
                    "exec_mean_s": round(statistics.mean(r.exec_s for r in rs), 3),
                    "qwait_mean_s": round(statistics.mean(r.queue_wait_ms / 1000.0 for r in rs), 3),
                    "qwait_max_s": round(max((r.queue_wait_ms / 1000.0 for r in rs), default=0.0), 3),
                    "aligned_p_vals": sorted({r.aligned_parallelism for r in rs if r.aligned_parallelism is not None}),
                }
                for g, rs in sorted(fam_bash.items())
            }
            summary["top_slow_bash"] = [
                {
                    "group": r.task_group,
                    "lane": r.lane,
                    "scale": r.scaling_class,
                    "p": r.aligned_parallelism,
                    "qwait_s": round(r.queue_wait_ms / 1000.0, 2),
                    "exec_s": round(r.exec_s, 2),
                    "wall_s": round(r.wall_s, 2),
                    "dem": r.demoted,
                    "cmd": r.command[:90],
                }
                for r in sorted(bash_recs, key=lambda x: x.wall_s, reverse=True)[:15]
            ]
            summary["backpressure_events"] = rt.parallel_gate.backpressure_events
            summary["memory_max_gib"] = memory_max_gib
            summary["online_calibrated_calls"] = sum(
                1 for r in bash_recs if r.prediction_source == "online_calibrated"
            )
            return summary
        finally:
            if gw is not None:
                gw.close()
            rt.close()


def aggregate_by_mode(trials: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        by_mode.setdefault(t["mode"], []).append(t)
    agg: dict[str, dict[str, Any]] = {}
    for m, lst in by_mode.items():
        def mean_k(k: str) -> float:
            return round(statistics.mean(float(x[k]) for x in lst), 3)


        groups = sorted({g for x in lst for g in x.get("agent_wall_by_group", {}).keys()})
        group_means = {
            g: round(statistics.mean(float(x["agent_wall_by_group"][g]["mean_s"]) for x in lst), 3)
            for g in groups
        }
        agg[m] = {
            "repeats": len(lst),
            "n_claude_agents": lst[0]["n_claude_agents"],
            "failed_claude_agents_total": sum(int(x["failed_claude_agents"]) for x in lst),
            "oom_kills_total": sum(int(x["oom_kills"]) for x in lst),
            "escapes_total": sum(int(x["escapes"]) for x in lst),
            "makespan_s": mean_k("makespan_s"),
            "agent_wall_mean_s": mean_k("agent_wall_mean_s"),
            "agent_wall_p95_s": mean_k("agent_wall_p95_s"),
            "agent_wall_by_group_mean_s": group_means,
            "light_bash_p95_ms": mean_k("light_bash_p95_ms"),
            "heavy_bash_mean_s": mean_k("heavy_bash_mean_s"),
            "heavy_bash_p95_s": mean_k("heavy_bash_p95_s"),
            "peak_memory_gib": mean_k("peak_memory_gib"),
            "peak_pids": round(statistics.mean(float(x["peak_pids"]) for x in lst), 1),
            "cpu_psi_some_pct": mean_k("cpu_psi_some_pct"),
            "mem_psi_some_pct": mean_k("mem_psi_some_pct"),
            "io_psi_some_pct": mean_k("io_psi_some_pct"),
            "total_cpu_s": mean_k("total_cpu_s"),
            "hook_overhead_p95_ms": mean_k("hook_overhead_p95_ms"),
            "predictor_p95_us": mean_k("predictor_p95_us"),
            "reactive_demotions_total": sum(int(x["reactive_demotions"]) for x in lst),
            "macro_reconfigs_total": sum(int(x["macro_reconfigs"]) for x in lst),
            "proactive_llm_reclaims_total": sum(int(x["proactive_llm_reclaims"]) for x in lst),
            "backpressure_events_total": sum(int(x["backpressure_events"]) for x in lst),
            "online_calibrated_calls_total": sum(int(x["online_calibrated_calls"]) for x in lst),
        }
    return agg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recording-dir", type=Path, default=DEFAULT_RECORDING_DIR)
    p.add_argument("--cpus", default="33,35-43,45-46,50-51,53,56")
    p.add_argument("--numa-node", type=int, default=1)
    p.add_argument("--modes", nargs="+", default=["baseline_claude_unmanaged", "rubik_style_reactive", "agentos_claude_managed"])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--n-bcb", type=int, default=0)
    p.add_argument("--n-swe", type=int, default=0)
    p.add_argument("--copies", type=int, default=1)
    p.add_argument("--delay-scale", type=float, default=0.05)
    p.add_argument("--memory-max-gib", type=float, default=48.0)
    p.add_argument("--agent-timeout-s", type=float, default=360.0)
    p.add_argument(
        "--family-counts",
        default=None,
        help="Optional skewed mix spec like 'mswe_go=24,mswe_rust=24,mswe_js=24,mswe_c_cpp=8,swe_py=8,bcb_py=8'",
    )
    p.add_argument("--blind-auto", action="store_true", help="Zero-label mode: every session uses task_group='auto' in fast_lane")
    p.add_argument("--out", type=Path, default=ROOT / "runtime" / "out" / "multilang_recorded_16c")
    args = p.parse_args()

    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("claude CLI not found in PATH")
    claude_ver = subprocess.check_output([claude_bin, "--version"], text=True).strip()
    cpus = parse_cpu_range(args.cpus)
    ml_tasks = load_recorded_multilang_tasks(args.recording_dir)
    if args.family_counts:
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for t in sorted(ml_tasks, key=lambda x: x["task_id"]):
            by_fam.setdefault(t["family"], []).append(t)
        selected: list[dict[str, Any]] = []
        for item in args.family_counts.split(","):
            item = item.strip()
            if not item:
                continue
            fam, raw_n = item.split("=", 1)
            fam = fam.strip()
            want = int(raw_n.strip())
            pool = by_fam.get(fam, [])
            if not pool:
                raise ValueError(f"Family '{fam}' not found in {args.recording_dir} (available: {sorted(by_fam)})")
            for k in range(want):
                base_t = pool[k % len(pool)]
                dup = k // len(pool)
                selected.append({
                    **base_t,
                    "task_id": base_t["task_id"] if dup == 0 else f"{base_t['task_id']}_d{dup}",
                })
        ml_tasks = selected
    bcb_raw = [t for t in select_corpus_tasks(DEFAULT_QUALIFIED, n_per_family=args.n_bcb) if t["family"] == "bcb"][:args.n_bcb] if args.n_bcb > 0 else []
    swe_raw = [t for t in select_corpus_tasks(DEFAULT_QUALIFIED, n_per_family=args.n_swe) if t["family"] == "swe"][:args.n_swe] if args.n_swe > 0 else []
    extra_raw = bcb_raw + swe_raw

    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"=== Zero-Shot Held-Out Real-LLM Multi-Language + DevOps Benchmark ===\n"
        f"  Claude CLI: {claude_ver} | CPUs: {len(cpus)} clean physical cores (NUMA {args.numa_node})\n"
        f"  Recorded DS v4.1 Flash tasks: {len(ml_tasks)} (copies={args.copies}) "
        f"+ BCB: {len(bcb_raw)} + SWE: {len(swe_raw)} => {len(ml_tasks) * args.copies + len(extra_raw)} concurrent real Claude Code sessions\n"
        f"  Delay scale: {args.delay_scale}x | Memory ceiling: {args.memory_max_gib:.1f} GiB (swap=0) | Modes: {args.modes} | Repeats: {args.repeats}",
        flush=True,
    )

    trials: list[dict[str, Any]] = []
    for rep in range(args.repeats):
        order = list(args.modes) if rep % 2 == 0 else list(reversed(args.modes))
        for mode in order:
            print(f"\n>>> Running mode={mode} rep={rep} ...", flush=True)
            res = run_trial(
                mode=mode,
                rep=rep,
                cpus=cpus,
                numa_node=args.numa_node,
                ml_tasks=ml_tasks,
                extra_corpus_raw=extra_raw,
                delay_scale=args.delay_scale,
                memory_max_gib=args.memory_max_gib,
                claude_bin=claude_bin,
                copies=args.copies,
                blind_auto=args.blind_auto,
                agent_timeout_s=args.agent_timeout_s,
            )
            trials.append(res)
            print(
                f"  DONE mode={mode:25s} rep={rep} fail={res['failed_claude_agents']} oom={res['oom_kills']} "
                f"esc={res['escapes']} make={res['makespan_s']:5.2f}s wall={res['agent_wall_mean_s']:5.2f}s "
                f"heavy={res['heavy_bash_mean_s']:4.2f}s(p95={res['heavy_bash_p95_s']:4.2f}s) "
                f"RAM={res['peak_memory_gib']:5.2f}G PIDs={res['peak_pids']:4d} "
                f"PSI={res['cpu_psi_some_pct']:4.1f}% dem={res['reactive_demotions']} BP={res['backpressure_events']} "
                f"hookP95={res['hook_overhead_p95_ms']:.3f}ms",
                flush=True,
            )

    agg = aggregate_by_mode(trials)
    payload = {
        "claude_bin": claude_bin,
        "claude_version": claude_ver,
        "recording_dir": str(args.recording_dir),
        "cpus": cpus,
        "numa_node": args.numa_node,
        "memory_max_gib": args.memory_max_gib,
        "n_ml_tasks": len(ml_tasks),
        "copies": args.copies,
        "repeats": args.repeats,
        "aggregate": agg,
        "trials": trials,
    }
    out_json = args.out / "summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json}", flush=True)
    for m in args.modes:
        if m in agg:
            a = agg[m]
            print(
                f"  [AGG] {m:25s} fail={a['failed_claude_agents_total']} oom={a['oom_kills_total']} "
                f"make={a['makespan_s']:5.2f}s wall={a['agent_wall_mean_s']:5.2f}s "
                f"heavy={a['heavy_bash_mean_s']:4.2f}s(p95={a['heavy_bash_p95_s']:4.2f}s) "
                f"RAM={a['peak_memory_gib']:5.2f}G "
                f"PIDs={a['peak_pids']:6.1f} PSI={a['cpu_psi_some_pct']:4.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
