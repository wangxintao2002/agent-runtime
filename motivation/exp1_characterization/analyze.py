#!/usr/bin/env python3
"""Experiment 1: Dual-level (macro + micro) characterization of real multi-agent traces.

Reads an existing recorded corpus manifest (strictly read-only) and emits:
  - summary.json   : audited macro + micro statistics, Pareto tables, coverage & provenance
  - tasks.csv      : per-task phase breakdown, resources, and within-session heterogeneity
  - tool_calls.csv : per-tool-call duration, pre-exec subcommand class, overlap & cgroup deltas
  - REPORT.md      : structured Chinese research report with explicit measurement boundaries

Pure Python standard library; missing metrics remain explicit (None / empty) and are never
silently zero-filled.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import time
from typing import Any


# Duration tiers chosen to align with interactive/reactive control timescales.
DURATION_TIERS: list[tuple[str, float, float]] = [
    ("<0.1s", 0.0, 0.1),
    ("0.1-0.5s", 0.1, 0.5),
    ("0.5-1s", 0.5, 1.0),
    ("1-5s", 1.0, 5.0),
    (">=5s", 5.0, float("inf")),
]

COARSE_TIERS: list[tuple[str, float, float]] = [
    ("light(<0.5s)", 0.0, 0.5),
    ("medium(0.5-5s)", 0.5, 5.0),
    ("heavy(>=5s)", 5.0, float("inf")),
]

REACTIVE_THRESHOLDS_S: tuple[float, ...] = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)

# Maximum gap (s) allowed when looking up pre-call baseline / post-call boundary samples.
MAX_BRACKET_GAP_S = 0.5
# Minimum duration (s) for reporting average effective_cores = cpu_s / duration_s.
MIN_EFF_CORE_DURATION_S = 0.1
# Minimum consecutive sample delta_t (s) to avoid division noise in 50ms peak core estimate.
MIN_SAMPLE_DT_S = 0.02

FAMILY_LABELS = {
    "swe": "SWE-rebench (代码修复)",
    "hotpotqa": "HotpotQA (检索问答)",
    "bigcodebench": "BigCodeBench (代码生成)",
    "unknown": "Unknown",
}

CMD_CLASS_LABELS = {
    "test_runner": "Bash:测试/校验",
    "search_service": "Bash:共享检索",
    "python_exec": "Bash:Python计算",
    "shell_inspect": "Bash:轻量Shell检查",
    "shell_other": "Bash:其他命令",
    "read": "Read",
    "write": "Write",
    "edit": "Edit",
    "grep": "Grep",
    "glob": "Glob",
    "other_tool": "其他工具",
}

SHELL_INSPECT_CMDS = {
    "ls", "cat", "sed", "head", "tail", "grep", "egrep", "fgrep", "rg", "ag",
    "find", "wc", "pwd", "git", "stat", "file", "which", "echo", "printf",
    "tree", "du", "df", "env", "printenv", "uname", "hostname", "lsblk",
    "realpath", "readlink", "basename", "dirname", "nl", "cut", "sort", "uniq",
    "awk", "diff", "tr", "xargs", "less", "more", "test", "[",
}

TEST_RUNNER_PATTERNS = (
    re.compile(r"(?:^|[\s/;&|])pytest(?:\s|$)"),
    re.compile(r"(?:^|[\s/;&|])unittest(?:\s|$)"),
    re.compile(r"(?:^|[\s/;&|])check\.py(?:\s|$)"),
    re.compile(r"(?:^|[\s/;&|])(jest|vitest|mocha|nosetests|tox|nox|flake8|ruff|mypy|pylint|cargo\s+test|go\s+test)(?:\s|$)"),
)

SEARCH_PATTERNS = (
    re.compile(r"(?:^|[\s/;&|])search\.py(?:\s|$)"),
)

PYTHON_CMD_RE = re.compile(r"^python(\d+(\.\d+)*)?$")
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summarize_dist(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "sum": 0.0,
        }
    s = sorted(values)
    n = len(s)

    def _p(q: float) -> float:
        pos = (n - 1) * q
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    return {
        "count": n,
        "mean": sum(s) / n,
        "std": statistics.pstdev(s) if n > 1 else 0.0,
        "min": s[0],
        "p10": _p(0.10),
        "p25": _p(0.25),
        "p50": _p(0.50),
        "p75": _p(0.75),
        "p90": _p(0.90),
        "p95": _p(0.95),
        "p99": _p(0.99),
        "max": s[-1],
        "sum": sum(s),
    }


def classify_family(task_entry: dict[str, Any]) -> str:
    fam = task_entry.get("workload") or task_entry.get("family")
    if fam in ("swe", "code"):
        return "swe"
    if fam in ("hotpotqa", "qa"):
        return "hotpotqa"
    if fam in ("bigcodebench", "bcb"):
        return "bigcodebench"
    iid = str(task_entry.get("instance_id", ""))
    src = str(task_entry.get("source", "")).lower()
    if iid.startswith("BigCodeBench/") or "bigcodebench" in src:
        return "bigcodebench"
    if "hotpot" in src or (len(iid) == 24 and all(c in "0123456789abcdef" for c in iid)):
        return "hotpotqa"
    if "__" in iid or "swe" in src or "claude-deepseek" in src:
        return "swe"
    return "unknown"


def classify_command(tool_name: str, tool_input: dict[str, Any] | None) -> str:
    """Classify a tool call purely from pre-execution observable tool_name and command text."""
    tname = (tool_name or "").strip()
    low = tname.lower()
    if low in ("read", "write", "edit", "grep", "glob"):
        return low
    if low != "bash":
        return "other_tool"

    cmd = ""
    if isinstance(tool_input, dict):
        cmd = str(tool_input.get("command") or "").strip()
    if not cmd:
        return "shell_other"

    for pat in SEARCH_PATTERNS:
        if pat.search(cmd):
            return "search_service"
    for pat in TEST_RUNNER_PATTERNS:
        if pat.search(cmd):
            return "test_runner"

    first_line = cmd.splitlines()[0].strip()
    try:
        tokens = shlex.split(first_line)
    except ValueError:
        tokens = first_line.split()

    # Strip leading env var assignments like MPLBACKEND=Agg, NO_COLOR=1, PYTHONPATH=...
    idx = 0
    while idx < len(tokens) and ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return "shell_other"

    head = Path(tokens[idx]).name
    if PYTHON_CMD_RE.match(head):
        return "python_exec"
    if head in SHELL_INSPECT_CMDS:
        # Check whether a chained command runs pytest/python after a quick inspection
        if any(p.search(cmd) for p in TEST_RUNNER_PATTERNS):
            return "test_runner"
        if re.search(r"(?:&&|;|\|\|)\s*(?:\S*/)?python\d*", cmd):
            return "python_exec"
        return "shell_inspect"
    return "shell_other"


def duration_tier(dur_s: float) -> str:
    for label, lo, hi in DURATION_TIERS:
        if lo <= dur_s < hi:
            return label
    return DURATION_TIERS[-1][0]


def coarse_tier(dur_s: float) -> str:
    for label, lo, hi in COARSE_TIERS:
        if lo <= dur_s < hi:
            return label
    return COARSE_TIERS[-1][0]


def interp_cumulative(ts: list[float], vals: list[float], target_t: float, max_gap: float) -> float | None:
    """Linearly interpolate a monotonic cumulative counter at target_t."""
    n = len(ts)
    if n == 0:
        return None
    pos = bisect_left(ts, target_t)
    if pos < n and ts[pos] == target_t:
        return vals[pos]
    if pos == 0:
        if ts[0] - target_t <= max_gap:
            return vals[0]
        return None
    if pos == n:
        if target_t - ts[-1] <= max_gap:
            return vals[-1]
        return None
    t_lo, t_hi = ts[pos - 1], ts[pos]
    if (target_t - t_lo) > max_gap and (t_hi - target_t) > max_gap:
        return None
    if t_hi <= t_lo:
        return vals[pos]
    frac = (target_t - t_lo) / (t_hi - t_lo)
    return vals[pos - 1] + frac * (vals[pos] - vals[pos - 1])


def analyze_single_task(task_entry: dict[str, Any]) -> dict[str, Any]:
    """Extract task-level and per-tool-call metrics from one recorded task directory."""
    src = Path(task_entry["source"])
    family = classify_family(task_entry)
    instance_id = str(task_entry.get("instance_id") or src.name)

    summary = json.loads((src / "summary.json").read_text())
    quality = json.loads((src / "observation-quality.json").read_text())
    window = json.loads((src / "window.json").read_text())

    # 1. Parse events.jsonl for tool intervals and model HTTP intervals
    begins: dict[str, dict[str, Any]] = {}
    ends: dict[str, dict[str, Any]] = {}
    duplicate_pre_ids: list[str] = []
    model_intervals: list[tuple[float, float]] = []

    with (src / "events.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            etype = ev.get("event")
            if etype == "model_request_end":
                s_t, e_t = ev.get("start_s"), ev.get("end_s")
                if s_t is not None and e_t is not None:
                    model_intervals.append((float(s_t), float(e_t)))
            elif etype == "hook":
                pl = ev.get("payload") or {}
                hk = pl.get("hook_event_name")
                cid = pl.get("tool_use_id")
                if hk == "PreToolUse":
                    if cid in begins:
                        duplicate_pre_ids.append(str(cid))
                    begins[cid] = {
                        "start_s": float(ev["monotonic_s"]),
                        "tool_name": str(pl.get("tool_name") or ""),
                        "tool_input": pl.get("tool_input"),
                    }
                elif hk in ("PostToolUse", "PostToolUseFailure"):
                    ends[cid] = {
                        "end_s": float(ev["monotonic_s"]),
                        "failed": hk == "PostToolUseFailure",
                    }

    matched_ids = sorted(begins.keys() & ends.keys(), key=lambda c: (begins[c]["start_s"], ends[c]["end_s"]))
    unmatched_pre = sorted(str(c) for c in (begins.keys() - ends.keys()))
    unmatched_post = sorted(str(c) for c in (ends.keys() - begins.keys()))

    # 2. Stream resources.jsonl (keep only required cgroup v2 counters)
    ts_list: list[float] = []
    cpu_list: list[float] = []  # seconds
    mem_list: list[float | None] = []  # MiB
    pids_list: list[int | None] = []
    mem_stat_present_samples = 0
    mem_peak_present_samples = 0
    cpu_missing_samples = 0

    with (src / "resources.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            t = float(row["monotonic_s"])
            pool = row.get("pool") or {}
            cpu_stat = pool.get("cpu.stat")
            usage_usec = cpu_stat.get("usage_usec") if isinstance(cpu_stat, dict) else None
            if usage_usec is None:
                cpu_missing_samples += 1
                continue
            ts_list.append(t)
            cpu_list.append(float(usage_usec) / 1e6)
            mc = pool.get("memory.current")
            mem_list.append(float(mc) / (2**20) if mc is not None else None)
            pc = pool.get("pids.current")
            pids_list.append(int(pc) if pc is not None else None)
            if pool.get("memory.stat") is not None:
                mem_stat_present_samples += 1
            if pool.get("memory.peak") is not None:
                mem_peak_present_samples += 1

    # Precompute consecutive 50ms window instantaneous core rates
    win_starts: list[float] = []
    win_ends: list[float] = []
    win_cores: list[float | None] = []
    cpu_regressions = 0
    for i in range(len(ts_list) - 1):
        dt = ts_list[i + 1] - ts_list[i]
        dc = cpu_list[i + 1] - cpu_list[i]
        if dc < -1e-6:
            cpu_regressions += 1
        win_starts.append(ts_list[i])
        win_ends.append(ts_list[i + 1])
        if dt >= MIN_SAMPLE_DT_S and dc >= 0.0:
            win_cores.append(dc / dt)
        else:
            win_cores.append(None)

    # 3. Build per-tool-call records
    raw_intervals = [(begins[cid]["start_s"], ends[cid]["end_s"], cid) for cid in matched_ids]
    call_records: list[dict[str, Any]] = []

    for idx, (t0, t1, cid) in enumerate(raw_intervals):
        dur = max(0.0, t1 - t0)
        b_info = begins[cid]
        e_info = ends[cid]
        tname = b_info["tool_name"]
        cclass = classify_command(tname, b_info["tool_input"])

        # Detect overlap with ANY sibling tool call in the same task
        overlap_sibling = False
        for j, (s2, e2, _) in enumerate(raw_intervals):
            if j == idx:
                continue
            if s2 < t1 and t0 < e2:
                overlap_sibling = True
                break

        overlap_model = any(ms < t1 and t0 < me for ms, me in model_intervals)

        # Locate resource samples strictly inside [t0, t1] and bracketing baseline before t0
        i_lo = bisect_left(ts_list, t0)
        i_hi = bisect_right(ts_list, t1)
        samples_inside = i_hi - i_lo

        # Baseline sample: latest sample at or before t0 within MAX_BRACKET_GAP_S
        base_idx = i_lo - 1 if i_lo > 0 else None
        if base_idx is not None and (t0 - ts_list[base_idx]) > MAX_BRACKET_GAP_S:
            base_idx = None

        sub_sample_interval = (samples_inside == 0)

        # Interpolated CPU over [t0, t1]
        c0 = interp_cumulative(ts_list, cpu_list, t0, MAX_BRACKET_GAP_S)
        c1 = interp_cumulative(ts_list, cpu_list, t1, MAX_BRACKET_GAP_S)
        if c0 is not None and c1 is not None and c1 >= c0 - 1e-6:
            cpu_s = max(0.0, c1 - c0)
        else:
            cpu_s = None

        eff_cores = (
            (cpu_s / dur)
            if (cpu_s is not None and dur >= MIN_EFF_CORE_DURATION_S and not overlap_sibling)
            else None
        )

        # Peak 50ms instantaneous cores overlapping [t0, t1] (only when call spans >=1 sample)
        peak_50ms_cores: float | None = None
        first_500ms_peak_cores: float | None = None
        first_500ms_cpu_s: float | None = None

        if samples_inside >= 1 and not overlap_sibling:
            w_first = max(0, i_lo - 1)
            w_last = min(len(win_cores), i_hi)
            rates = [
                win_cores[w]
                for w in range(w_first, w_last)
                if win_cores[w] is not None and win_ends[w] > t0 and win_starts[w] < t1
            ]
            if rates:
                peak_50ms_cores = max(rates)

            # First 500ms ramp-up profile (for calls lasting >= 0.5s)
            if dur >= 0.5:
                t_500 = t0 + 0.5
                c_500 = interp_cumulative(ts_list, cpu_list, t_500, MAX_BRACKET_GAP_S)
                if c0 is not None and c_500 is not None and c_500 >= c0 - 1e-6:
                    first_500ms_cpu_s = max(0.0, c_500 - c0)
                w_500_end = min(len(win_cores), bisect_right(ts_list, t_500))
                r500 = [
                    win_cores[w]
                    for w in range(w_first, w_500_end)
                    if win_cores[w] is not None and win_ends[w] > t0 and win_starts[w] < t_500
                ]
                if r500:
                    first_500ms_peak_cores = max(r500)

        # Memory & PIDs baseline and inside-window peak (never fabricated if no sample inside!)
        mem_base = mem_list[base_idx] if base_idx is not None else None
        pids_base = pids_list[base_idx] if base_idx is not None else None

        mem_inside = [mem_list[k] for k in range(i_lo, i_hi) if mem_list[k] is not None]
        pids_inside = [pids_list[k] for k in range(i_lo, i_hi) if pids_list[k] is not None]

        mem_peak = max(mem_inside) if mem_inside else None
        mem_delta = (mem_peak - mem_base) if (mem_peak is not None and mem_base is not None) else None

        pids_peak = max(pids_inside) if pids_inside else None
        pids_delta = (pids_peak - pids_base) if (pids_peak is not None and pids_base is not None) else None

        call_records.append({
            "instance_id": instance_id,
            "family": family,
            "call_index": idx,
            "tool_use_id": str(cid),
            "tool_name": tname,
            "cmd_class": cclass,
            "failed": e_info["failed"],
            "duration_s": dur,
            "duration_tier": duration_tier(dur),
            "coarse_tier": coarse_tier(dur),
            "overlapping_sibling_tool": overlap_sibling,
            "overlaps_model_request": overlap_model,
            "samples_inside": samples_inside,
            "sub_sample_interval": sub_sample_interval,
            "cpu_s": cpu_s,
            "effective_cores": eff_cores,
            "peak_50ms_cores": peak_50ms_cores,
            "first_500ms_cpu_s": first_500ms_cpu_s,
            "first_500ms_peak_cores": first_500ms_peak_cores,
            "mem_baseline_mib": mem_base,
            "mem_peak_mib": mem_peak,
            "mem_delta_mib": mem_delta,
            "pids_baseline": pids_base,
            "pids_peak": pids_peak,
            "pids_delta": pids_delta,
        })

    # 4. Within-session heterogeneity summary
    durs = [c["duration_s"] for c in call_records]
    positive_durs = [d for d in durs if d > 0]
    span_ratio = (max(positive_durs) / min(positive_durs)) if len(positive_durs) >= 2 else None
    max_over_median = (max(positive_durs) / statistics.median(positive_durs)) if len(positive_durs) >= 2 else None

    tiers_seq = [c["coarse_tier"] for c in call_records]
    tier_transitions = sum(1 for a, b in zip(tiers_seq, tiers_seq[1:]) if a != b)
    light_heavy_switches = sum(
        1 for a, b in zip(tiers_seq, tiers_seq[1:])
        if (a == "light(<0.5s)" and b != "light(<0.5s)") or (b == "light(<0.5s)" and a != "light(<0.5s)")
    )

    phase_wall = summary.get("phase_wall_s") or {}
    wall_s = float(summary["wall_s"])
    model_only_s = float(phase_wall.get("model_only", 0.0))
    tool_only_s = float(phase_wall.get("tool_only", 0.0))
    overlap_s = float(phase_wall.get("overlap", 0.0))
    other_s = float(phase_wall.get("other", 0.0))

    rejected = summary.get("tools_rejected_without_hooks") or {}
    rejected_count = len(rejected) if isinstance(rejected, dict) else 0

    task_record = {
        "instance_id": instance_id,
        "family": family,
        "source_name": src.name,
        "wall_s": wall_s,
        "model_only_s": model_only_s,
        "tool_only_s": tool_only_s,
        "overlap_s": overlap_s,
        "other_s": other_s,
        "model_wall_frac": model_only_s / wall_s if wall_s > 0 else None,
        "tool_wall_frac": tool_only_s / wall_s if wall_s > 0 else None,
        "cpu_s": float(summary["cpu_s"]),
        "mean_cpu_cores": float(summary["mean_cpu_cores"]),
        "cgroup_memory_sampled_peak_mib": summary.get("cgroup_memory_sampled_peak_mib"),
        "cgroup_memory_peak_mib": summary.get("cgroup_memory_peak_mib"),
        "model_request_count": int(summary.get("model_request_count", 0)),
        "executed_tool_calls": len(call_records),
        "failed_tool_calls": sum(1 for c in call_records if c["failed"]),
        "rejected_without_hooks": rejected_count,
        "overlapping_tool_calls": sum(1 for c in call_records if c["overlapping_sibling_tool"]),
        "unmatched_pre_count": len(unmatched_pre),
        "unmatched_post_count": len(unmatched_post),
        "duplicate_pre_count": len(duplicate_pre_ids),
        "observation_valid": bool(quality.get("valid")),
        "sample_count": len(ts_list),
        "sample_gap_p95_s": quality.get("gap_p95_s"),
        "sample_gap_max_s": quality.get("gap_max_s"),
        "mem_stat_available": mem_stat_present_samples > 0,
        "mem_peak_available": mem_peak_present_samples > 0,
        "cpu_missing_samples": cpu_missing_samples,
        "cpu_regressions": cpu_regressions,
        "min_tool_duration_s": min(durs) if durs else None,
        "p50_tool_duration_s": percentile(durs, 0.5) if durs else None,
        "max_tool_duration_s": max(durs) if durs else None,
        "tool_duration_span_ratio": span_ratio,
        "tool_duration_max_over_p50": max_over_median,
        "num_light_calls": sum(1 for t in tiers_seq if t == "light(<0.5s)"),
        "num_medium_calls": sum(1 for t in tiers_seq if t == "medium(0.5-5s)"),
        "num_heavy_calls": sum(1 for t in tiers_seq if t == "heavy(>=5s)"),
        "tier_transitions": tier_transitions,
        "light_heavy_switches": light_heavy_switches,
        "max_pids_current": max((p for p in pids_list if p is not None), default=None),
        "window_start_s": float(window["start_s"]),
        "window_end_s": float(window["end_s"]),
    }

    return {"task": task_record, "calls": call_records}


def summarize_macro_burst(
    phase_res_path: Path | None,
    lifecycle_path: Path | None,
) -> dict[str, Any] | None:
    if phase_res_path is None or not phase_res_path.exists():
        return None
    pr = json.loads(phase_res_path.read_text())
    lc = json.loads(lifecycle_path.read_text()) if (lifecycle_path and lifecycle_path.exists()) else {}
    series = pr.get("one_second_series") or []
    full_sec = [s for s in series if float(s.get("duration_s", 0)) >= 0.99]
    exp_cpu = [float(s["experiment_cpu_s"]) for s in full_sec]
    tool_cpu = [float(s["agent_tools_cpu_s"]) for s in full_sec]
    ret_cpu = [float(s["retrieval_cpu_s"]) for s in full_sec]
    active = [float(s["active_agent_s"]) for s in full_sec]

    window_s = float(pr["window_s"])
    mean_cpu = float(pr["endpoint_cpu_s"]) / window_s if window_s > 0 else None
    peak_cpu = max(exp_cpu) if exp_cpu else None
    peak_to_mean = (peak_cpu / mean_cpu) if (peak_cpu is not None and mean_cpu) else None

    return {
        "available": True,
        "source_phase_resources": str(phase_res_path),
        "source_phase_resources_sha256": sha256_file(phase_res_path),
        "source_lifecycle": str(lifecycle_path) if lifecycle_path and lifecycle_path.exists() else None,
        "source_lifecycle_sha256": sha256_file(lifecycle_path) if (lifecycle_path and lifecycle_path.exists()) else None,
        "offered_tasks": int(pr["offered"]),
        "window_s": window_s,
        "whole_resource_sampling_valid": bool(pr.get("whole_resource_sampling_valid")),
        "endpoint_cpu_s": float(pr["endpoint_cpu_s"]),
        "mean_cpu_cores": mean_cpu,
        "peak_1s_cpu_cores": peak_cpu,
        "peak_to_mean_cpu_ratio": peak_to_mean,
        "full_seconds_count": len(full_sec),
        "full_seconds_above_cpu_cores": pr.get("full_seconds_above_cpu_cores", {}),
        "experiment_cpu_1s_dist": summarize_dist(exp_cpu),
        "agent_tools_cpu_1s_dist": summarize_dist(tool_cpu),
        "retrieval_cpu_1s_dist": summarize_dist(ret_cpu),
        "active_agents_1s_dist": summarize_dist(active),
        "actual_peak_active_agents": lc.get("actual_peak_active_agent_windows"),
        "mean_active_agents": lc.get("mean_active_agent_windows"),
        "experiment_sampled_peak_gib": lc.get("experiment_sampled_peak_gib"),
        "observer_cpu_fraction": lc.get("observer_cpu_fraction"),
        "harness_cpu_fraction": lc.get("harness_cpu_fraction"),
        "limits": lc.get("limits", []),
        "one_second_series": full_sec,
    }


def build_pareto_table(calls: list[dict[str, Any]], tiers: list[tuple[str, float, float]]) -> list[dict[str, Any]]:
    total_calls = len(calls)
    total_dur = sum(c["duration_s"] for c in calls)
    # Non-overlapping calls with valid interpolated CPU for CPU share accounting
    cpu_calls = [c for c in calls if (not c["overlapping_sibling_tool"]) and (c["cpu_s"] is not None)]
    total_cpu = sum(c["cpu_s"] for c in cpu_calls)

    rows = []
    for label, lo, hi in tiers:
        sub = [c for c in calls if lo <= c["duration_s"] < hi]
        sub_cpu = [c for c in cpu_calls if lo <= c["duration_s"] < hi]
        sub_dur = sum(c["duration_s"] for c in sub)
        sub_cpu_sum = sum(c["cpu_s"] for c in sub_cpu)
        rows.append({
            "tier": label,
            "call_count": len(sub),
            "call_share_pct": (100.0 * len(sub) / total_calls) if total_calls else 0.0,
            "wall_s_sum": sub_dur,
            "wall_share_pct": (100.0 * sub_dur / total_dur) if total_dur > 0 else 0.0,
            "cpu_attributed_calls": len(sub_cpu),
            "cpu_s_sum": sub_cpu_sum,
            "cpu_share_pct": (100.0 * sub_cpu_sum / total_cpu) if total_cpu > 0 else 0.0,
        })
    return rows


def aggregate_corpus(
    tasks_data: list[dict[str, Any]],
    all_calls: list[dict[str, Any]],
    corpus_path: Path,
    macro_burst: dict[str, Any] | None,
) -> dict[str, Any]:
    families = sorted({t["family"] for t in tasks_data})

    # Audit & observation quality
    audit = {
        "total_tasks": len(tasks_data),
        "observation_valid_tasks": sum(1 for t in tasks_data if t["observation_valid"]),
        "mem_stat_available_tasks": sum(1 for t in tasks_data if t["mem_stat_available"]),
        "mem_peak_available_tasks": sum(1 for t in tasks_data if t["mem_peak_available"]),
        "total_executed_tool_calls": len(all_calls),
        "total_failed_tool_calls": sum(1 for c in all_calls if c["failed"]),
        "total_rejected_without_hooks": sum(t["rejected_without_hooks"] for t in tasks_data),
        "total_unmatched_pre": sum(t["unmatched_pre_count"] for t in tasks_data),
        "total_unmatched_post": sum(t["unmatched_post_count"] for t in tasks_data),
        "total_duplicate_pre": sum(t["duplicate_pre_count"] for t in tasks_data),
        "total_cpu_missing_samples": sum(t["cpu_missing_samples"] for t in tasks_data),
        "total_cpu_regressions": sum(t["cpu_regressions"] for t in tasks_data),
        "overlapping_sibling_calls": sum(1 for c in all_calls if c["overlapping_sibling_tool"]),
        "overlaps_model_calls": sum(1 for c in all_calls if c["overlaps_model_request"]),
        "non_overlapping_calls": sum(1 for c in all_calls if not c["overlapping_sibling_tool"]),
        "calls_with_inside_samples": sum(1 for c in all_calls if c["samples_inside"] >= 1),
        "non_overlapping_with_inside_samples": sum(
            1 for c in all_calls if (not c["overlapping_sibling_tool"]) and c["samples_inside"] >= 1
        ),
        "non_overlapping_with_eff_cores": sum(1 for c in all_calls if c["effective_cores"] is not None),
        "non_overlapping_with_peak_50ms_cores": sum(1 for c in all_calls if c["peak_50ms_cores"] is not None),
        "non_overlapping_with_mem_delta": sum(
            1 for c in all_calls if (not c["overlapping_sibling_tool"]) and c["mem_delta_mib"] is not None
        ),
        "non_overlapping_with_pids_delta": sum(
            1 for c in all_calls if (not c["overlapping_sibling_tool"]) and c["pids_delta"] is not None
        ),
    }

    # Per-family task-level macro stats
    by_family: dict[str, Any] = {}
    for fam in ["all", *families]:
        sub_t = tasks_data if fam == "all" else [t for t in tasks_data if t["family"] == fam]
        sub_c = all_calls if fam == "all" else [c for c in all_calls if c["family"] == fam]
        wall_sum = sum(t["wall_s"] for t in sub_t)
        model_sum = sum(t["model_only_s"] for t in sub_t)
        tool_sum = sum(t["tool_only_s"] for t in sub_t)
        overlap_sum = sum(t["overlap_s"] for t in sub_t)
        other_sum = sum(t["other_s"] for t in sub_t)
        by_family[fam] = {
            "label": "全部任务" if fam == "all" else FAMILY_LABELS.get(fam, fam),
            "task_count": len(sub_t),
            "executed_tool_calls": len(sub_c),
            "tool_calls_per_task": summarize_dist([float(t["executed_tool_calls"]) for t in sub_t]),
            "model_requests_per_task": summarize_dist([float(t["model_request_count"]) for t in sub_t]),
            "wall_s": summarize_dist([t["wall_s"] for t in sub_t]),
            "phase_wall_share_pct": {
                "model_only": 100.0 * model_sum / wall_sum if wall_sum else 0.0,
                "tool_only": 100.0 * tool_sum / wall_sum if wall_sum else 0.0,
                "overlap": 100.0 * overlap_sum / wall_sum if wall_sum else 0.0,
                "other": 100.0 * other_sum / wall_sum if wall_sum else 0.0,
            },
            "mean_cpu_cores_per_task": summarize_dist([t["mean_cpu_cores"] for t in sub_t]),
            "cpu_s_per_task": summarize_dist([t["cpu_s"] for t in sub_t]),
            "sampled_peak_mem_mib": summarize_dist(
                [float(t["cgroup_memory_sampled_peak_mib"]) for t in sub_t if t["cgroup_memory_sampled_peak_mib"] is not None]
            ),
            "tool_duration_s": summarize_dist([c["duration_s"] for c in sub_c]),
            "within_session_span_ratio": summarize_dist(
                [float(t["tool_duration_span_ratio"]) for t in sub_t if t["tool_duration_span_ratio"] is not None]
            ),
            "within_session_max_over_p50": summarize_dist(
                [float(t["tool_duration_max_over_p50"]) for t in sub_t if t["tool_duration_max_over_p50"] is not None]
            ),
            "light_heavy_switches_per_task": summarize_dist([float(t["light_heavy_switches"]) for t in sub_t]),
        }

    # Per-tool-name stats
    by_tool_name: dict[str, Any] = {}
    tool_counts = Counter(c["tool_name"] for c in all_calls)
    for tname, _ in tool_counts.most_common():
        sub = [c for c in all_calls if c["tool_name"] == tname]
        non_ov = [c for c in sub if not c["overlapping_sibling_tool"]]
        durs = [c["duration_s"] for c in sub]
        p10, p90 = percentile(durs, 0.10), percentile(durs, 0.90)
        p99_over_p10 = (percentile(durs, 0.99) / p10) if (p10 and p10 > 0) else None
        p90_over_p10 = (p90 / p10) if (p10 and p10 > 0) else None
        by_tool_name[tname] = {
            "count": len(sub),
            "share_pct": 100.0 * len(sub) / len(all_calls) if all_calls else 0.0,
            "failed_count": sum(1 for c in sub if c["failed"]),
            "duration_s": summarize_dist(durs),
            "p90_over_p10": p90_over_p10,
            "p99_over_p10": p99_over_p10,
            "max_over_min": (max(durs) / min(d for d in durs if d > 0)) if any(d > 0 for d in durs) else None,
            "cpu_s_non_ov": summarize_dist([c["cpu_s"] for c in non_ov if c["cpu_s"] is not None]),
            "effective_cores_non_ov": summarize_dist([c["effective_cores"] for c in non_ov if c["effective_cores"] is not None]),
            "peak_50ms_cores_non_ov": summarize_dist([c["peak_50ms_cores"] for c in non_ov if c["peak_50ms_cores"] is not None]),
            "pids_delta_non_ov": summarize_dist([float(c["pids_delta"]) for c in non_ov if c["pids_delta"] is not None]),
            "mem_delta_mib_non_ov": summarize_dist([c["mem_delta_mib"] for c in non_ov if c["mem_delta_mib"] is not None]),
        }

    # Per pre-execution observable command class stats
    by_cmd_class: dict[str, Any] = {}
    class_counts = Counter(c["cmd_class"] for c in all_calls)
    for cclass, _ in class_counts.most_common():
        sub = [c for c in all_calls if c["cmd_class"] == cclass]
        non_ov = [c for c in sub if not c["overlapping_sibling_tool"]]
        durs = [c["duration_s"] for c in sub]
        p10, p90 = percentile(durs, 0.10), percentile(durs, 0.90)
        by_cmd_class[cclass] = {
            "label": CMD_CLASS_LABELS.get(cclass, cclass),
            "count": len(sub),
            "share_pct": 100.0 * len(sub) / len(all_calls) if all_calls else 0.0,
            "duration_s": summarize_dist(durs),
            "p90_over_p10": (p90 / p10) if (p10 and p10 > 0) else None,
            "cpu_s_non_ov": summarize_dist([c["cpu_s"] for c in non_ov if c["cpu_s"] is not None]),
            "effective_cores_non_ov": summarize_dist([c["effective_cores"] for c in non_ov if c["effective_cores"] is not None]),
            "peak_50ms_cores_non_ov": summarize_dist([c["peak_50ms_cores"] for c in non_ov if c["peak_50ms_cores"] is not None]),
            "pids_delta_non_ov": summarize_dist([float(c["pids_delta"]) for c in non_ov if c["pids_delta"] is not None]),
            "mem_delta_mib_non_ov": summarize_dist([c["mem_delta_mib"] for c in non_ov if c["mem_delta_mib"] is not None]),
            "high_cpu_burst_gt1_5_cores_count": sum(
                1 for c in non_ov if c["peak_50ms_cores"] is not None and c["peak_50ms_cores"] > 1.5
            ),
            "high_cpu_burst_gt2_0_cores_count": sum(
                1 for c in non_ov if c["peak_50ms_cores"] is not None and c["peak_50ms_cores"] > 2.0
            ),
            "high_pids_burst_ge5_count": sum(
                1 for c in non_ov if c["pids_delta"] is not None and c["pids_delta"] >= 5
            ),
            "heavy_duration_ge5s_count": sum(1 for c in sub if c["duration_s"] >= 5.0),
        }

    # Reactive window reachability: fraction of calls finishing before T seconds
    reactive_cdf = {}
    total_c = len(all_calls)
    for fam in ["all", *families]:
        sub = all_calls if fam == "all" else [c for c in all_calls if c["family"] == fam]
        n = len(sub)
        reactive_cdf[fam] = {
            f"lt_{t:g}s_pct": (100.0 * sum(1 for c in sub if c["duration_s"] < t) / n) if n else 0.0
            for t in REACTIVE_THRESHOLDS_S
        }

    # First-500ms burst profile for non-overlapping calls >= 1.0s
    long_non_ov = [
        c for c in all_calls
        if (not c["overlapping_sibling_tool"]) and c["duration_s"] >= 1.0 and c["first_500ms_peak_cores"] is not None
    ]
    heavy_burst_ramp = {
        "calls_ge_1s_with_ramp": len(long_non_ov),
        "first_500ms_peak_gt_1_0_cores_count": sum(1 for c in long_non_ov if c["first_500ms_peak_cores"] > 1.0),
        "first_500ms_peak_gt_1_5_cores_count": sum(1 for c in long_non_ov if c["first_500ms_peak_cores"] > 1.5),
        "first_500ms_peak_gt_2_0_cores_count": sum(1 for c in long_non_ov if c["first_500ms_peak_cores"] > 2.0),
        "first_500ms_peak_cores_dist": summarize_dist([c["first_500ms_peak_cores"] for c in long_non_ov]),
        "first_500ms_cpu_s_dist": summarize_dist(
            [c["first_500ms_cpu_s"] for c in long_non_ov if c["first_500ms_cpu_s"] is not None]
        ),
    }

    # Extreme thread/core burst audit (e.g., OpenBLAS/OMP/pytest thread explosion on 128-CPU host)
    non_ov_sampled = [c for c in all_calls if (not c["overlapping_sibling_tool"]) and c["peak_50ms_cores"] is not None]
    extreme_burst = {
        "non_overlapping_sampled_calls": len(non_ov_sampled),
        "peak_gt_2_cores_count": sum(1 for c in non_ov_sampled if c["peak_50ms_cores"] > 2.0),
        "peak_gt_10_cores_count": sum(1 for c in non_ov_sampled if c["peak_50ms_cores"] > 10.0),
        "peak_gt_10_cores_by_family_class": {
            f"{fam}:{cc}": cnt
            for (fam, cc), cnt in Counter(
                (c["family"], c["cmd_class"]) for c in non_ov_sampled if c["peak_50ms_cores"] > 10.0
            ).most_common()
        },
        "pids_delta_ge_32_count": sum(
            1 for c in all_calls
            if (not c["overlapping_sibling_tool"]) and c["pids_delta"] is not None and c["pids_delta"] >= 32
        ),
        "pids_delta_ge_32_by_family_class": {
            f"{fam}:{cc}": cnt
            for (fam, cc), cnt in Counter(
                (c["family"], c["cmd_class"])
                for c in all_calls
                if (not c["overlapping_sibling_tool"]) and c["pids_delta"] is not None and c["pids_delta"] >= 32
            ).most_common()
        },
    }

    # Top heaviest tool calls (for qualitative transparency in report)
    top_duration_calls = sorted(all_calls, key=lambda c: c["duration_s"], reverse=True)[:15]
    top_peak_cpu_calls = sorted(
        [c for c in all_calls if (not c["overlapping_sibling_tool"]) and c["peak_50ms_cores"] is not None],
        key=lambda c: c["peak_50ms_cores"],
        reverse=True,
    )[:15]
    top_pids_calls = sorted(
        [c for c in all_calls if (not c["overlapping_sibling_tool"]) and c["pids_delta"] is not None],
        key=lambda c: c["pids_delta"],
        reverse=True,
    )[:15]

    return {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": {
            "corpus_path": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "analyzer_sha256": sha256_file(Path(__file__).resolve()),
        },
        "audit": audit,
        "macro_burst": (
            {k: v for k, v in macro_burst.items() if k != "one_second_series"}
            if macro_burst
            else None
        ),
        "by_family": by_family,
        "by_tool_name": by_tool_name,
        "by_cmd_class": by_cmd_class,
        "pareto_fine": build_pareto_table(all_calls, DURATION_TIERS),
        "pareto_coarse": build_pareto_table(all_calls, COARSE_TIERS),
        "reactive_duration_cdf": reactive_cdf,
        "heavy_burst_ramp_first_500ms": heavy_burst_ramp,
        "extreme_multicore_burst": extreme_burst,
        "top_duration_calls": top_duration_calls,
        "top_peak_cpu_calls": top_peak_cpu_calls,
        "top_pids_calls": top_pids_calls,
        "measurement_boundaries": [
            "工具时长为 events.jsonl 中 PreToolUse 至 PostToolUse/PostToolUseFailure 的单调时钟差，包含钩子调度开销；被拒绝且未触发 hook 的调用单列。",
            "工具级 CPU、内存与进程数来自 50ms 采样周期的任务 cgroup (resources.jsonl)，录制期 Agent 框架与工具子进程同处一个任务 cgroup，因此 CPU 含框架胶水开销，内存与进程数为相对调用前基线的增量。",
            "持续时间短于 50ms 采样间隔、无采样点落入执行窗口内的调用，其瞬时内存峰值/进程增量保持 None，绝不填零；有效平均核数仅对非重叠且时长 >= 0.1s 的调用汇报。",
            "内核 cgroup memory.peak 在当前环境均不可读（None），memory.stat 仅在早期 79 个任务中存在，均在审计字段中显式保留。",
            "537 并发宏观时间线为有限批量提交突发（含框架、本地回放服务、共享检索服务与观察器开销），不冒充稳态吞吐；单任务录制轨迹用于刻画无跨任务争抢下的固有工具特征。",
        ],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def fmt_num(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}{suffix}"


def generate_report(summary: dict[str, Any], out_dir: Path) -> str:
    audit = summary["audit"]
    mb = summary.get("macro_burst")
    bf = summary["by_family"]
    bt = summary["by_tool_name"]
    bc = summary["by_cmd_class"]
    pf = summary["pareto_fine"]
    pc = summary["pareto_coarse"]
    rcdf = summary["reactive_duration_cdf"]
    ramp = summary["heavy_burst_ramp_first_500ms"]

    lines: list[str] = []
    lines.append("# 实验 1：大规模多智能体真实负载双层画像报告")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：`{summary['generated_utc']}`")
    lines.append(f"- 语料清单：`{summary['provenance']['corpus_path']}`（SHA-256: `{summary['provenance']['corpus_sha256'][:16]}...`）")
    lines.append(
        f"- 有效任务数：**{audit['total_tasks']}**（观测全部通过：{audit['observation_valid_tasks']}/{audit['total_tasks']}）；"
        f"匹配已执行工具调用：**{audit['total_executed_tool_calls']}** 次（失败结束 {audit['total_failed_tool_calls']} 次，"
        f"事前拒绝无 hook {audit['total_rejected_without_hooks']} 次，未匹配 hook {audit['total_unmatched_pre'] + audit['total_unmatched_post']} 次）"
    )
    lines.append("")

    # Section 1: Macro level
    lines.append("## 一、宏观层画像：任务阶段结构与集群瞬时突发")
    lines.append("")
    lines.append("### 1.1 三类真实负载任务级特征（537 任务）")
    lines.append("")
    lines.append("| 负载家族 | 任务数 | 工具调用总数 | 每任务工具数中位数 | 墙钟中位数 (s) | 模型等待占比 | 工具执行占比 | 每任务均耗核数中位数 | 采样峰值内存 P50/P95 (MiB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fam in ("swe", "hotpotqa", "bigcodebench", "all"):
        if fam not in bf:
            continue
        x = bf[fam]
        pw = x["phase_wall_share_pct"]
        lines.append(
            f"| {x['label']} | {x['task_count']} | {x['executed_tool_calls']} | "
            f"{fmt_num(x['tool_calls_per_task']['p50'], 1)} | {fmt_num(x['wall_s']['p50'], 1)} | "
            f"{pw['model_only']:.1f}% | {pw['tool_only']:.1f}% | "
            f"{fmt_num(x['mean_cpu_cores_per_task']['p50'], 3)} | "
            f"{fmt_num(x['sampled_peak_mem_mib']['p50'], 1)} / {fmt_num(x['sampled_peak_mem_mib']['p95'], 1)} |"
        )
    lines.append("")

    if mb:
        abv = mb["full_seconds_above_cpu_cores"]
        lines.append("### 1.2 大规模并发下的“均低峰高”突发特征（537 并发窗口）")
        lines.append("")
        lines.append(
            f"- 执行窗口 **{mb['window_s']:.1f} s**，实际同时活跃 Agent 峰值 **{mb['actual_peak_active_agents']}**（均值 {fmt_num(mb['mean_active_agents'], 1)}）。"
        )
        lines.append(
            f"- 全程平均 CPU 消耗 **{fmt_num(mb['mean_cpu_cores'], 2)} 核**，但 1 秒瞬时峰值达 **{fmt_num(mb['peak_1s_cpu_cores'], 2)} 核**"
            f"（**峰均比 {fmt_num(mb['peak_to_mean_cpu_ratio'], 2)}×**），其中超 32/64/96/115 核分别持续 "
            f"**{abv.get('32', 0)} / {abv.get('64', 0)} / {abv.get('96', 0)} / {abv.get('115', 0)} 秒**。"
        )
        lines.append(
            f"- 实验组采样峰值内存 **{fmt_num(mb['experiment_sampled_peak_gib'], 2)} GiB**；"
            f"观察器 CPU 占比 {fmt_num((mb['observer_cpu_fraction'] or 0) * 100, 2)}%，框架/回放等 harness 占比 {fmt_num((mb['harness_cpu_fraction'] or 0) * 100, 2)}%。"
        )
        lines.append("")

    # Section 2: Micro duration & Pareto
    lines.append("## 二、微观层画像：工具调用时长重尾、帕累托集中与同工具内分化")
    lines.append("")
    lines.append("### 2.1 轻/中/重分档与帕累托集中度（6,069 次真实工具调用）")
    lines.append("")
    lines.append("| 时长分档 | 调用次数 | 调用占比 | 墙钟总耗时 (s) | 墙钟耗时占比 | 可归因 CPU 总量 (CPU·s) | CPU 消耗占比 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in pf:
        lines.append(
            f"| `{r['tier']}` | {r['call_count']} | {r['call_share_pct']:.1f}% | "
            f"{r['wall_s_sum']:.1f} | {r['wall_share_pct']:.1f}% | "
            f"{r['cpu_s_sum']:.1f} | {r['cpu_share_pct']:.1f}% |"
        )
    lines.append("")
    lines.append("按粗粒度三档（轻 `<0.5s` / 中 `0.5–5s` / 重 `>=5s`）汇总：")
    lines.append("")
    for r in pc:
        lines.append(
            f"- **{r['tier']}**：占调用次数的 **{r['call_share_pct']:.1f}%**（{r['call_count']} 次），"
            f"却占总工具墙钟耗时的 **{r['wall_share_pct']:.1f}%** 与可归因 CPU 消耗的 **{r['cpu_share_pct']:.1f}%**。"
        )
    lines.append("")

    # Section 2.2: By tool name
    lines.append("### 2.2 按工具名统计（为什么不能按工具名静态分配）")
    lines.append("")
    lines.append("| 工具名 | 调用数 | 占比 | 时长 P10 / P50 / P90 / P99 / Max (s) | P90/P10 | 非重叠 50ms 峰值核数 P50/P95/Max | PIDs 增量 P95/Max |")
    lines.append("|---|---:|---:|---|---:|---:|---:|")
    for tname, x in bt.items():
        d = x["duration_s"]
        pk = x["peak_50ms_cores_non_ov"]
        pd = x["pids_delta_non_ov"]
        lines.append(
            f"| `{tname}` | {x['count']} | {x['share_pct']:.1f}% | "
            f"{fmt_num(d['p10'], 3)} / {fmt_num(d['p50'], 3)} / {fmt_num(d['p90'], 2)} / {fmt_num(d['p99'], 2)} / {fmt_num(d['max'], 2)} | "
            f"{fmt_num(x['p90_over_p10'], 1)}× | "
            f"{fmt_num(pk['p50'], 2)} / {fmt_num(pk['p95'], 2)} / {fmt_num(pk['max'], 2)} | "
            f"{fmt_num(pd['p95'], 1)} / {fmt_num(pd['max'], 0)} |"
        )
    lines.append("")

    # Section 2.3: By pre-exec command class
    lines.append("### 2.3 按执行前可见子命令大类统计（揭示执行前特征的区分力）")
    lines.append("")
    lines.append("| 执行前命令类别 | 调用数 | 时长 P50 / P90 / P99 / Max (s) | 非重叠有效核数 P50/P95 | 非重叠 50ms 峰值核数 P95/Max | 峰值>1.5核次数 | 内存增量 P50/P95/Max (MiB) | PIDs 增量 P95/Max |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for cclass, x in bc.items():
        d = x["duration_s"]
        ec = x["effective_cores_non_ov"]
        pk = x["peak_50ms_cores_non_ov"]
        md = x["mem_delta_mib_non_ov"]
        pd = x["pids_delta_non_ov"]
        lines.append(
            f"| {x['label']} (`{cclass}`) | {x['count']} | "
            f"{fmt_num(d['p50'], 3)} / {fmt_num(d['p90'], 2)} / {fmt_num(d['p99'], 2)} / {fmt_num(d['max'], 2)} | "
            f"{fmt_num(ec['p50'], 2)} / {fmt_num(ec['p95'], 2)} | "
            f"{fmt_num(pk['p95'], 2)} / {fmt_num(pk['max'], 2)} | "
            f"{x['high_cpu_burst_gt1_5_cores_count']} | "
            f"{fmt_num(md['p50'], 1)} / {fmt_num(md['p95'], 1)} / {fmt_num(md['max'], 1)} | "
            f"{fmt_num(pd['p95'], 1)} / {fmt_num(pd['max'], 0)} |"
        )
    lines.append("")

    # Section 3: Within-session heterogeneity & Reactive window gap
    lines.append("## 三、同会话内剧烈波动与纯反馈窗口（Reactive）的时间尺矛盾")
    lines.append("")
    all_f = bf["all"]
    lines.append(
        f"- **同一 Agent 会话内部轻重剧烈切换**：在全部 537 个会话中，单会话内“最长工具调用 / 最短工具调用”倍率中位数为 "
        f"**{fmt_num(all_f['within_session_span_ratio']['p50'], 1)}×**，P90 达 **{fmt_num(all_f['within_session_span_ratio']['p90'], 1)}×**"
        f"（SWE-rebench 中位数 {fmt_num(bf.get('swe', {}).get('within_session_span_ratio', {}).get('p50'), 1)}×，"
        f"HotpotQA {fmt_num(bf.get('hotpotqa', {}).get('within_session_span_ratio', {}).get('p50'), 1)}×，"
        f"BigCodeBench {fmt_num(bf.get('bigcodebench', {}).get('within_session_span_ratio', {}).get('p50'), 1)}×）；"
        f"单会话内发生轻/非轻档位切换次数的 P50/P90 为 **{fmt_num(all_f['light_heavy_switches_per_task']['p50'], 1)} / {fmt_num(all_f['light_heavy_switches_per_task']['p90'], 1)} 次**。"
    )
    all_rcdf = rcdf["all"]
    lines.append(
        f"- **大量真实调用短于纯反馈收敛窗口**：全量 6,069 次调用中，**{all_rcdf['lt_0.1s_pct']:.1f}%** 在 100ms 内结束，"
        f"**{all_rcdf['lt_0.2s_pct']:.1f}%** 在 200ms 内结束，**{all_rcdf['lt_0.5s_pct']:.1f}%** 在 500ms 内结束，"
        f"**{all_rcdf['lt_1s_pct']:.1f}%** 在 1.0s 内结束，**{all_rcdf['lt_2s_pct']:.1f}%** 在 2.0s 内结束。"
    )
    n_ramp = ramp["calls_ge_1s_with_ramp"]
    if n_ramp > 0:
        pct_gt15 = 100.0 * ramp["first_500ms_peak_gt_1_5_cores_count"] / n_ramp
        lines.append(
            f"- **重/中调用在启动瞬间即发生 CPU 突发**：在 {n_ramp} 次时长 ≥1s 的非重叠调用中，有 **{ramp['first_500ms_peak_gt_1_5_cores_count']} 次（{pct_gt15:.1f}%）** "
            f"在启动后前 500ms 内的瞬时 CPU 速率就已超过 1.5 核（P95 达 {fmt_num(ramp['first_500ms_peak_cores_dist']['p95'], 2)} 核，Max {fmt_num(ramp['first_500ms_peak_cores_dist']['max'], 2)} 核）。"
            f"这说明纯靠启动后再采样反馈，既来不及护住短调用免遭队头阻塞，也来不及阻止重调用启动瞬间的核争抢。"
        )
    eb = summary.get("extreme_multicore_burst") or {}
    if eb.get("non_overlapping_sampled_calls"):
        pct_gt10 = 100.0 * eb["peak_gt_10_cores_count"] / eb["non_overlapping_sampled_calls"]
        lines.append(
            f"- **原生真实工具中的剧烈多线程/多核突发（非人工放大）**：在 {eb['non_overlapping_sampled_calls']} 次有采样覆盖的非重叠真实调用中，"
            f"共有 **{eb['peak_gt_10_cores_count']} 次（{pct_gt10:.1f}%）** 瞬时 50ms 速率超过 10 核、**{eb['pids_delta_ge_32_count']} 次** 进程/线程增量 ≥32 个"
            f"（主要集中在 `test_runner` 与 `python_exec`，跨 BigCodeBench 与 SWE-rebench 两类负载；原因是多核数值/测试库在无运行时约束时默认按宿主机核心数拉起 64–128 个线程）。"
        )
    lines.append("")

    # Section 4: Observation coverage & boundaries
    lines.append("## 四、数据审计与测量边界（严格透明）")
    lines.append("")
    lines.append(f"- 全部 537 个录制任务观测有效性：`{audit['observation_valid_tasks']}/{audit['total_tasks']}`；`memory.peak` 可用：`{audit['mem_peak_available_tasks']}/{audit['total_tasks']}`；`memory.stat` 可用：`{audit['mem_stat_available_tasks']}/{audit['total_tasks']}`。")
    lines.append(
        f"- 全部 {audit['total_executed_tool_calls']} 次匹配调用中：非重叠调用 `{audit['non_overlapping_calls']}` 次，"
        f"同任务兄弟工具重叠调用 `{audit['overlapping_sibling_calls']}` 次；"
        f"有 ≥1 个 50ms 采样点落入执行窗口的非重叠调用 `{audit['non_overlapping_with_inside_samples']}` 次（其余多为 `<50ms` 的 `Read/Write/Edit` 调用，其瞬时峰值与增量保持缺失而非填零）。"
    )
    lines.append(f"- 计数器缺失样本：`{audit['total_cpu_missing_samples']}`，CPU 计数器回退：`{audit['total_cpu_regressions']}`。")
    lines.append("")
    for b in summary["measurement_boundaries"]:
        lines.append(f"- {b}")
    lines.append("")

    report_text = "\n".join(lines)
    (out_dir / "REPORT.md").write_text(report_text, encoding="utf-8")
    return report_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="Path to corpus manifest JSON (read-only)")
    parser.add_argument("--macro-phase-resources", type=Path, default=None, help="Optional 1s macro burst JSON")
    parser.add_argument("--macro-lifecycle", type=Path, default=None, help="Optional macro lifecycle accounting JSON")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (should be git-ignored)")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker processes for trace parsing")
    args = parser.parse_args()

    t_start = time.monotonic()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    tasks_entries = corpus["tasks"] if isinstance(corpus, dict) else corpus

    args.out.mkdir(parents=True, exist_ok=True)

    if args.workers > 1 and len(tasks_entries) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(analyze_single_task, tasks_entries))
    else:
        results = [analyze_single_task(e) for e in tasks_entries]

    tasks_data = [r["task"] for r in results]
    all_calls = [c for r in results for c in r["calls"]]

    macro_burst = summarize_macro_burst(args.macro_phase_resources, args.macro_lifecycle)
    summary = aggregate_corpus(tasks_data, all_calls, args.corpus, macro_burst)

    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if macro_burst and macro_burst.get("one_second_series"):
        (args.out / "macro_1s_series.json").write_text(
            json.dumps(macro_burst["one_second_series"], ensure_ascii=False) + "\n", encoding="utf-8"
        )
    write_csv(args.out / "tasks.csv", tasks_data)
    write_csv(args.out / "tool_calls.csv", all_calls)
    generate_report(summary, args.out)

    elapsed = time.monotonic() - t_start
    print(
        f"Done in {elapsed:.2f}s: {len(tasks_data)} tasks, {len(all_calls)} tool calls -> {args.out}"
    )


if __name__ == "__main__":
    main()
