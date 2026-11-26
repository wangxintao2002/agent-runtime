"""Trace-driven real-tool Agent replay executor (faithful LLM think waits + real host tools).

Extracts the exact causal sequence of (model_wait, tool_call) steps from recorded real traces
and executes EVERY local tool on the host inside the assigned cgroup v2 cpuset:
  - HotpotQA     : real search.py HTTP calls against the shared BM25+FAISS retrieval pool + real file ops
  - BigCodeBench : real solution.py writes + real check.py / python -c execution in .venv-bigcode-full
  - SWE-rebench  : clean git checkout at base_commit + real git/grep/python/pytest in task venv

Never caches or substitutes tool outputs; preserves every timeout or unexpected failure visibly.
"""
from __future__ import annotations

from dataclasses import dataclass
import glob as pyglob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any


HERE = Path(__file__).resolve().parent
ENTER_CGROUP = HERE / "enter_cgroup.py"
AGENTOS_TRACE_ROOT = HERE.parent / "trace"
SEARCH_CLIENT = AGENTOS_TRACE_ROOT / "workloads" / "hotpotqa" / "search_client.py"
BCB_CLIENT = AGENTOS_TRACE_ROOT / "workloads" / "bigcodebench" / "bigcodebench_client.py"
BCB_CHECK = AGENTOS_TRACE_ROOT / "workloads" / "bigcodebench" / "bigcodebench_check.py"


@dataclass
class Step:
    kind: str  # "model_wait" or "tool"
    duration_s: float = 0.0
    tool_name: str = ""
    tool_input: dict[str, Any] | None = None
    expected_failed: bool = False
    tool_use_id: str = ""


@dataclass
class TaskSpec:
    instance_id: str
    family: str  # "qa", "bcb", "swe"
    source_dir: Path
    original_workspace: str
    steps: list[Step]
    recorded_wall_s: float
    recorded_tool_s: float
    recorded_cpu_s: float
    python_bin: str
    data_dir: str | None = None
    base_commit: str | None = None
    prepared_files: dict[str, str] | None = None
    prepared_source_root: str | None = None


def normalize_family(entry: dict[str, Any]) -> str:
    iid = str(entry.get("instance_id", ""))
    src = str(entry.get("source", "")).lower()
    if iid.startswith("BigCodeBench/") or "bigcodebench" in src:
        return "bcb"
    if "hotpot" in src or (len(iid) == 24 and all(c in "0123456789abcdef" for c in iid)):
        return "qa"
    return "swe"


def remap_paths(value: Any, old_ws: str, new_ws: str) -> Any:
    if isinstance(value, str):
        return value.replace(old_ws, new_ws)
    if isinstance(value, list):
        return [remap_paths(x, old_ws, new_ws) for x in value]
    if isinstance(value, dict):
        return {k: remap_paths(v, old_ws, new_ws) for k, v in value.items()}
    return value


def extract_task_spec(entry: dict[str, Any], qa_python: str) -> TaskSpec:
    src = Path(entry["source"])
    fam = normalize_family(entry)
    iid = str(entry.get("instance_id") or src.name)
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((src / "summary.json").read_text(encoding="utf-8"))

    # Parse causal ordered sequence of model_wait and PreToolUse -> PostToolUse events
    model_events: list[tuple[float, Step]] = []
    pre_hooks: dict[str, tuple[float, dict[str, Any]]] = {}
    post_failed: dict[str, bool] = {}

    with (src / "events.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            et = ev.get("event")
            if et == "model_request_end":
                s_t, e_t = ev.get("start_s"), ev.get("end_s")
                if s_t is not None and e_t is not None:
                    dur = max(0.0, float(e_t) - float(s_t))
                    model_events.append((float(s_t), Step(kind="model_wait", duration_s=dur)))
            elif et == "hook":
                pl = ev.get("payload") or {}
                hk = pl.get("hook_event_name")
                cid = str(pl.get("tool_use_id") or "")
                if hk == "PreToolUse":
                    pre_hooks[cid] = (float(ev["monotonic_s"]), pl)
                elif hk in ("PostToolUse", "PostToolUseFailure"):
                    post_failed[cid] = (hk == "PostToolUseFailure")

    timeline: list[tuple[float, int, Step]] = []
    for ts, step in model_events:
        timeline.append((ts, 0, step))
    for cid, (ts, pl) in pre_hooks.items():
        if cid not in post_failed:
            continue
        timeline.append((
            ts,
            1,
            Step(
                kind="tool",
                tool_name=str(pl.get("tool_name") or ""),
                tool_input=pl.get("tool_input") if isinstance(pl.get("tool_input"), dict) else {},
                expected_failed=post_failed[cid],
                tool_use_id=cid,
            ),
        ))
    timeline.sort(key=lambda x: (x[0], x[1]))
    steps = [x[2] for x in timeline]

    orig_ws = str(src / "workspace")
    py_bin = qa_python
    data_dir = meta.get("data")
    base_commit = meta.get("base_commit")
    prepared_files = None
    prepared_source_root = None

    if fam == "bcb":
        py_bin = str((meta.get("environment") or {}).get("executable") or "")
    elif fam == "swe":
        py_bin = str(meta.get("python") or "")
        spec_file = src / "task-spec.json"
        if spec_file.exists():
            tspec = json.loads(spec_file.read_text(encoding="utf-8"))
            prepared_files = tspec.get("prepared_files")
            prepared_source_root = tspec.get("source")

    phase_wall = summary.get("phase_wall_s") or {}
    return TaskSpec(
        instance_id=iid,
        family=fam,
        source_dir=src,
        original_workspace=orig_ws,
        steps=steps,
        recorded_wall_s=float(summary.get("wall_s", 0.0)),
        recorded_tool_s=float(phase_wall.get("tool_only", 0.0)),
        recorded_cpu_s=float(summary.get("cpu_s", 0.0)),
        python_bin=py_bin,
        data_dir=data_dir,
        base_commit=base_commit,
        prepared_files=prepared_files,
        prepared_source_root=prepared_source_root,
    )


def stage_workspace(spec: TaskSpec, work_root: Path, qa_service_url: str | None) -> tuple[Path, Path, dict[str, str]]:
    """Create a fresh isolated workspace + tmp dir + execution env BEFORE the trial clock starts."""
    ws = work_root / "workspace"
    tmp = work_root / "tmp"
    home = tmp / "home"
    ws.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)

    py_dir = str(Path(spec.python_bin).parent)
    env = {
        "PATH": f"{py_dir}:/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(tmp / "matplotlib"),
        "NO_COLOR": "1",
    }

    if spec.family == "qa":
        shutil.copyfile(spec.source_dir / "workspace" / "question.txt", ws / "question.txt")
        shutil.copyfile(SEARCH_CLIENT, ws / "search.py")
        (ws / "connection.json").write_text(
            json.dumps({"url": qa_service_url or "", "task_id": spec.instance_id}, indent=2) + "\n",
            encoding="utf-8",
        )
        env["QA_RUN_ID"] = work_root.name

    elif spec.family == "bcb":
        shutil.copyfile(spec.source_dir / "workspace" / "task.txt", ws / "task.txt")
        shutil.copyfile(BCB_CLIENT, ws / "check.py")
        ref_path = Path(spec.data_dir or "") / "controller-only" / "reference.json"
        env.update({
            "BCB_CHECK_PROGRAM": str(BCB_CHECK),
            "BCB_REFERENCE": str(ref_path),
            "BCB_TASK_ID": spec.instance_id,
            "BCB_TOOL_EVIDENCE": str(tmp / "bcb-evidence.jsonl"),
        })

    elif spec.family == "swe":
        # Fast shared clone (zero object duplication, read-only on historical workspace) + clean base_commit checkout
        shutil.rmtree(ws)
        subprocess.run(
            ["git", "clone", "--shared", "-q", str(spec.source_dir / "workspace"), str(ws)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            ["git", "-C", str(ws), "checkout", "-q", "-f", str(spec.base_commit)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            ["git", "-C", str(ws), "clean", "-q", "-fdx"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if spec.prepared_files and spec.prepared_source_root:
            src_root = Path(spec.prepared_source_root)
            for rel in spec.prepared_files:
                src_file = src_root / rel
                dst_file = ws / rel
                if src_file.exists() and not dst_file.exists():
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_file, dst_file)
        env["PYTHONPATH"] = str(ws)
        env["PYTEST_ADDOPTS"] = "-p no:cacheprovider"

    return ws, tmp, env


def _safe_local_path(raw: str, ws: Path) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = ws / p
    resolved = p.resolve()
    ws_resolved = ws.resolve()
    if not resolved.is_relative_to(ws_resolved):
        raise ValueError(f"Path escapes isolated workspace: {resolved}")
    return resolved


def run_tool_step(
    step: Step,
    ws: Path,
    env: dict[str, str],
    cgroup_dir: Path,
    old_ws: str,
    tool_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute one real tool call inside the isolated workspace / target cgroup."""
    args = remap_paths(step.tool_input or {}, old_ws, str(ws))
    tname = step.tool_name
    t0 = time.monotonic()
    rc = 0
    timed_out = False
    err: str | None = None

    try:
        if tname == "Bash":
            command = str(args.get("command") or "")
            proc = subprocess.run(
                [sys.executable, str(ENTER_CGROUP), str(cgroup_dir), str(ws), "/bin/bash", "--noprofile", "--norc", "-c", command],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=tool_timeout_s,
            )
            rc = proc.returncode
            if rc != 0 and not step.expected_failed:
                err = proc.stderr.decode("utf-8", errors="replace")[-300:]

        elif tname == "Grep":
            pattern = str(args.get("pattern") or "")
            raw_path = args.get("path")
            target = str(_safe_local_path(raw_path, ws)) if raw_path else str(ws)
            rg_bin = shutil.which("rg") or "grep"
            cmd = [rg_bin, "--no-heading", "--color", "never", "-n", "--", pattern, target] if rg_bin.endswith("rg") else ["grep", "-rn", "--", pattern, target]
            proc = subprocess.run(
                [sys.executable, str(ENTER_CGROUP), str(cgroup_dir), str(ws), *cmd],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30.0,
            )
            rc = 0 if proc.returncode in (0, 1) else proc.returncode

        elif tname == "Read":
            fp = _safe_local_path(str(args.get("file_path") or ""), ws)
            _ = fp.read_bytes()

        elif tname == "Write":
            fp = _safe_local_path(str(args.get("file_path") or ""), ws)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(str(args.get("content") or ""), encoding="utf-8")

        elif tname == "Edit":
            fp = _safe_local_path(str(args.get("file_path") or ""), ws)
            old_s = str(args.get("old_string") or "")
            new_s = str(args.get("new_string") or "")
            replace_all = bool(args.get("replace_all", False))
            text = fp.read_text(encoding="utf-8")
            if old_s and old_s in text:
                updated = text.replace(old_s, new_s) if replace_all else text.replace(old_s, new_s, 1)
                fp.write_text(updated, encoding="utf-8")
            elif not step.expected_failed:
                rc = 1
                err = "Edit old_string not found"

        elif tname == "Glob":
            pat = str(args.get("pattern") or "*")
            base = _safe_local_path(str(args.get("path")), ws) if args.get("path") else ws
            _ = pyglob.glob(str(base / pat), recursive=True)

        else:
            rc = 1
            err = f"Unsupported tool: {tname}"

    except subprocess.TimeoutExpired:
        timed_out = True
        rc = 124
        err = f"Timeout after {tool_timeout_s}s"
    except Exception as exc:
        if not step.expected_failed:
            rc = 1
            err = f"{type(exc).__name__}: {exc}"

    t1 = time.monotonic()
    return {
        "tool_use_id": step.tool_use_id,
        "tool_name": tname,
        "exec_s": t1 - t0,
        "returncode": rc,
        "expected_failed": step.expected_failed,
        "timed_out": timed_out,
        "unexpected_error": err if (not step.expected_failed and (timed_out or rc != 0 or err is not None)) else None,
    }


def execute_agent_task(
    spec: TaskSpec,
    ws: Path,
    env: dict[str, str],
    cgroup_dir: Path,
    arrival_t: float,
    trial_t0: float,
    delay_scale: float = 1.0,
    global_tool_sem: threading.Semaphore | None = None,
    tool_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run one Agent task starting at trial_t0 + arrival_t."""
    target_start = trial_t0 + arrival_t
    sleep_before = target_start - time.monotonic()
    if sleep_before > 0:
        time.sleep(sleep_before)

    actual_start = time.monotonic()
    model_wait_s = 0.0
    tool_queue_s = 0.0
    tool_exec_s = 0.0
    call_logs: list[dict[str, Any]] = []
    unexpected_errors: list[str] = []

    for step in spec.steps:
        if step.kind == "model_wait":
            w = step.duration_s * delay_scale
            if w > 0:
                t_m0 = time.monotonic()
                time.sleep(w)
                model_wait_s += time.monotonic() - t_m0
        elif step.kind == "tool":
            q_s = 0.0
            # Global fixed tool concurrency cap applies at tool admission boundary
            if global_tool_sem is not None:
                q0 = time.monotonic()
                global_tool_sem.acquire()
                q_s = time.monotonic() - q0
                try:
                    res = run_tool_step(step, ws, env, cgroup_dir, spec.original_workspace, tool_timeout_s)
                finally:
                    global_tool_sem.release()
            else:
                res = run_tool_step(step, ws, env, cgroup_dir, spec.original_workspace, tool_timeout_s)
            res["queue_s"] = q_s
            tool_queue_s += q_s
            tool_exec_s += res["exec_s"]
            if res["unexpected_error"]:
                unexpected_errors.append(f"{step.tool_name}({step.tool_use_id}): {res['unexpected_error']}")
            call_logs.append(res)

    finished = time.monotonic()
    return {
        "instance_id": spec.instance_id,
        "family": spec.family,
        "scheduled_arrival_s": arrival_t,
        "actual_start_rel_s": actual_start - trial_t0,
        "finish_rel_s": finished - trial_t0,
        "response_s": finished - target_start,
        "model_wait_s": model_wait_s,
        "tool_queue_s": tool_queue_s,
        "tool_exec_s": tool_exec_s,
        "tool_total_s": tool_queue_s + tool_exec_s,
        "tool_calls": len(call_logs),
        "timed_out_calls": sum(1 for c in call_logs if c["timed_out"]),
        "unexpected_error_count": len(unexpected_errors),
        "unexpected_errors": unexpected_errors[:5],
        "ok": (len(unexpected_errors) == 0),
        "calls": call_logs,
    }
