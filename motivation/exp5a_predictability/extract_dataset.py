#!/usr/bin/env python3
"""Extract strictly pre-execution and causal within-session features from 537 real traces.

Strictly read-only on the historical corpus. Enforces anti-leakage hygiene:
  - Normalizes all workspace/run/temp paths out of command & file inputs before feature extraction
  - Never reads post-execution workspace files from disk
  - Never includes task ID, repo name, or workload family as predictive features
  - Within-session history (Tier 2) strictly uses prior calls with post_ts <= current pre_ts
    (excluding in-flight overlapping siblings and future calls)
  - Explicitly flags sibling overlaps and sub-50ms un-sampled calls without fabricating zeros
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shlex
import time
from typing import Any


MAX_BRACKET_GAP_S = 0.5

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
THREAD_ENV_RE = re.compile(r"\b(OMP_NUM_THREADS|OPENBLAS_NUM_THREADS|MKL_NUM_THREADS|NUMEXPR_NUM_THREADS|BLIS_NUM_THREADS)\s*=")
HEAVY_PKG_RE = re.compile(
    r"\b(numpy|np|scipy|sklearn|scikit-learn|pandas|pd|matplotlib|plt|seaborn|torch|tensorflow|numba|dask|zarr|cv2|PIL|pydicom|pint|networkx|sympy|statsmodels|lightgbm|xgboost)\b"
)
LARGE_NUM_RE = re.compile(r"\b(\d{4,}|1e[3-9]|10\*\*[3-9])\b")
ABS_RUN_PATH_RE = re.compile(r"/home/[^\s'\"`]+")
TMP_PATH_RE = re.compile(r"/tmp/[^\s'\"`]+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_family(entry: dict[str, Any]) -> str:
    iid = str(entry.get("instance_id", ""))
    src = str(entry.get("source", "")).lower()
    if iid.startswith("BigCodeBench/") or "bigcodebench" in src:
        return "bigcodebench"
    if "hotpot" in src or (len(iid) == 24 and all(c in "0123456789abcdef" for c in iid)):
        return "hotpotqa"
    return "swe"


def extract_swe_repo(instance_id: str, family: str) -> str:
    if family != "swe":
        return f"non_swe:{family}"
    # SWE instance IDs follow owner__repo-prnum
    if "-" in instance_id:
        return instance_id.rsplit("-", 1)[0]
    return instance_id


def sanitize_text(text: str, orig_ws: str, orig_run_dir: str) -> str:
    """Remove run/workspace-identifying paths to prevent hidden task/repo ID leakage."""
    out = text
    if orig_ws:
        out = out.replace(orig_ws, "<WORKSPACE>")
    if orig_run_dir:
        out = out.replace(orig_run_dir, "<RUNDIR>")
    out = ABS_RUN_PATH_RE.sub("<ABSPATH>", out)
    out = TMP_PATH_RE.sub("<TMPPATH>", out)
    return out


def classify_command(tool_name: str, sanitized_cmd: str) -> str:
    low = (tool_name or "").strip().lower()
    if low in ("read", "write", "edit", "grep", "glob"):
        return low
    if low != "bash":
        return "other_tool"
    cmd = sanitized_cmd.strip()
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

    idx = 0
    while idx < len(tokens) and ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return "shell_other"

    head = Path(tokens[idx]).name
    if PYTHON_CMD_RE.match(head):
        return "python_exec"
    if head in SHELL_INSPECT_CMDS:
        if any(p.search(cmd) for p in TEST_RUNNER_PATTERNS):
            return "test_runner"
        if re.search(r"(?:&&|;|\|\|)\s*(?:\S*/)?python\d*", cmd):
            return "python_exec"
        return "shell_inspect"
    return "shell_other"


def extract_preexec_features(
    tool_name: str,
    tool_input: dict[str, Any] | None,
    orig_ws: str,
    orig_run_dir: str,
) -> tuple[dict[str, Any], str]:
    """Extract purely pre-execution observable features and sanitized text for TF-IDF."""
    args = tool_input if isinstance(tool_input, dict) else {}
    tname = (tool_name or "").strip()

    raw_cmd = str(args.get("command") or "")
    san_cmd = sanitize_text(raw_cmd, orig_ws, orig_run_dir)
    cmd_class = classify_command(tname, san_cmd)

    # First executable token after env assignments (Bash only)
    cmd_head = ""
    env_var_count = 0
    cmd_tokens: list[str] = []
    if tname == "Bash" and san_cmd.strip():
        first_line = san_cmd.strip().splitlines()[0].strip()
        try:
            cmd_tokens = shlex.split(first_line)
        except ValueError:
            cmd_tokens = first_line.split()
        idx = 0
        while idx < len(cmd_tokens) and ENV_ASSIGN_RE.match(cmd_tokens[idx]):
            env_var_count += 1
            idx += 1
        if idx < len(cmd_tokens):
            tok = cmd_tokens[idx]
            cmd_head = Path(tok).name if "/" in tok else tok
            if PYTHON_CMD_RE.match(cmd_head):
                cmd_head = "python"

    # File path features (strictly from tool_input string, never touching disk!)
    raw_fp = str(args.get("file_path") or args.get("path") or "")
    san_fp = sanitize_text(raw_fp, orig_ws, orig_run_dir)
    fp_rel = san_fp.replace("<WORKSPACE>/", "").replace("<WORKSPACE>", "")
    fp_parts = [p for p in fp_rel.split("/") if p]
    fp_ext = Path(fp_rel).suffix.lower() if fp_rel else ""

    # Payload byte lengths visible before execution
    input_json_bytes = len(json.dumps(args, ensure_ascii=False).encode("utf-8"))
    write_content = str(args.get("content") or "") if tname == "Write" else ""
    write_content_bytes = len(write_content.encode("utf-8")) if write_content else 0
    edit_old_bytes = len(str(args.get("old_string") or "").encode("utf-8")) if tname == "Edit" else 0
    edit_new_bytes = len(str(args.get("new_string") or "").encode("utf-8")) if tname == "Edit" else 0

    has_pytest = int(bool(re.search(r"(?:^|[\s/;&|])pytest(?:\s|$)", san_cmd)))
    has_pytest_targeted = int(
        bool(has_pytest and ("::" in san_cmd or re.search(r"\s-k\s", san_cmd) or re.search(r"test_\w+\.py", san_cmd)))
    )
    has_pytest_parallel = int(bool(has_pytest and re.search(r"\s-n\s*\S+", san_cmd)))
    has_check_py = int("check.py" in san_cmd)
    has_search_py = int("search.py" in san_cmd)
    has_python_c = int(bool(re.search(r"\bpython[\d.]*\s+(?:-\w+\s+)*-c\b", san_cmd)))
    has_python_m = int(bool(re.search(r"\bpython[\d.]*\s+-m\b", san_cmd)))
    has_git = int(bool(re.search(r"(?:^|[\s;&|])git\s", san_cmd)))
    has_pipe = int("|" in san_cmd and "||" not in san_cmd)
    has_chain = int(any(op in san_cmd for op in ("&&", "||", ";")))
    has_heredoc = int("<<" in san_cmd)
    has_redirect = int(">" in san_cmd)
    has_heavy_pkg = int(bool(HEAVY_PKG_RE.search(san_cmd)))
    has_large_num = int(bool(LARGE_NUM_RE.search(san_cmd)))
    has_thread_env = int(bool(THREAD_ENV_RE.search(san_cmd)))

    # Build clean pre-execution command/argument text for fold-local TF-IDF
    # For search.py, strip the free-form natural language question text so TF-IDF sees tool structure
    if has_search_py:
        tfidf_text = "tool_bash cmd_search_py shared_retrieval"
    elif tname == "Bash":
        # Keep structural command words & flags, strip workspace placeholders
        tfidf_text = f"tool_bash head_{cmd_head or 'none'} " + san_cmd[:1200]
    else:
        ext_tok = f"ext_{fp_ext.lstrip('.')}" if fp_ext else "ext_none"
        test_tok = "path_test" if "test" in fp_rel.lower() else "path_nontest"
        sol_tok = "file_solution" if fp_rel.endswith("solution.py") else ""
        tfidf_text = f"tool_{tname.lower()} {ext_tok} {test_tok} {sol_tok}".strip()

    feats = {
        "tool_name": tname,
        "cmd_class": cmd_class,
        "cmd_head": cmd_head or f"tool:{tname.lower()}",
        "cmd_char_len": len(san_cmd),
        "cmd_line_count": len(san_cmd.splitlines()) if san_cmd else 0,
        "cmd_token_count": len(cmd_tokens),
        "env_var_count": env_var_count,
        "has_thread_env": has_thread_env,
        "has_pipe": has_pipe,
        "has_chain": has_chain,
        "has_heredoc": has_heredoc,
        "has_redirect": has_redirect,
        "has_pytest": has_pytest,
        "has_pytest_targeted": has_pytest_targeted,
        "has_pytest_parallel": has_pytest_parallel,
        "has_check_py": has_check_py,
        "has_search_py": has_search_py,
        "has_python_c": has_python_c,
        "has_python_m": has_python_m,
        "has_git": has_git,
        "has_heavy_pkg_mention": has_heavy_pkg,
        "has_large_num_literal": has_large_num,
        "has_timeout_arg": int(args.get("timeout") is not None),
        "input_json_bytes": input_json_bytes,
        "write_content_bytes": write_content_bytes,
        "edit_old_bytes": edit_old_bytes,
        "edit_new_bytes": edit_new_bytes,
        "path_depth": len(fp_parts),
        "is_py_file": int(fp_ext == ".py"),
        "is_test_file": int("test" in fp_rel.lower()),
        "is_txt_or_md_file": int(fp_ext in (".txt", ".md", ".rst", ".json")),
        # Strictly used ONLY after Write completes to feed future calls' causal history (NOT used on Write itself)
        "_write_is_py": bool(tname == "Write" and fp_ext == ".py"),
        "_write_has_heavy_pkg": bool(tname == "Write" and fp_ext == ".py" and HEAVY_PKG_RE.search(write_content)),
        "_write_line_count": len(write_content.splitlines()) if (tname == "Write" and fp_ext == ".py") else 0,
    }
    return feats, tfidf_text


def interp_cumulative(ts: list[float], vals: list[float], target_t: float, max_gap: float) -> float | None:
    n = len(ts)
    if n == 0:
        return None
    pos = bisect_left(ts, target_t)
    if pos < n and ts[pos] == target_t:
        return vals[pos]
    if pos == 0:
        return vals[0] if (ts[0] - target_t <= max_gap) else None
    if pos == n:
        return vals[-1] if (target_t - ts[-1] <= max_gap) else None
    t_lo, t_hi = ts[pos - 1], ts[pos]
    if (target_t - t_lo) > max_gap and (t_hi - target_t) > max_gap:
        return None
    if t_hi <= t_lo:
        return vals[pos]
    frac = (target_t - t_lo) / (t_hi - t_lo)
    return vals[pos - 1] + frac * (vals[pos] - vals[pos - 1])


def process_one_task(entry: dict[str, Any]) -> dict[str, Any]:
    src = Path(entry["source"])
    family = classify_family(entry)
    instance_id = str(entry.get("instance_id") or src.name)
    swe_repo = extract_swe_repo(instance_id, family)
    orig_ws = str(src / "workspace")
    orig_run_dir = str(src)

    window = json.loads((src / "window.json").read_text(encoding="utf-8"))
    quality = json.loads((src / "observation-quality.json").read_text(encoding="utf-8"))
    summary = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    task_start_s = float(window["start_s"])

    begins: dict[str, dict[str, Any]] = {}
    ends: dict[str, dict[str, Any]] = {}
    with (src / "events.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") != "hook":
                continue
            pl = ev.get("payload") or {}
            hk = pl.get("hook_event_name")
            cid = str(pl.get("tool_use_id") or "")
            if hk == "PreToolUse":
                begins[cid] = {
                    "start_s": float(ev["monotonic_s"]),
                    "tool_name": str(pl.get("tool_name") or ""),
                    "tool_input": pl.get("tool_input"),
                }
            elif hk in ("PostToolUse", "PostToolUseFailure"):
                ends[cid] = {
                    "end_s": float(ev["monotonic_s"]),
                    "failed": (hk == "PostToolUseFailure"),
                }

    matched_ids = sorted(begins.keys() & ends.keys(), key=lambda c: (begins[c]["start_s"], ends[c]["end_s"]))
    unmatched = len(begins.keys() ^ ends.keys())

    # Stream resources.jsonl for monotonic_s and cgroup cpu.stat.usage_usec
    ts_list: list[float] = []
    cpu_list: list[float] = []
    mem_stat_avail = False
    mem_peak_avail = False
    with (src / "resources.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pool = row.get("pool") or {}
            cs = pool.get("cpu.stat")
            usage = cs.get("usage_usec") if isinstance(cs, dict) else None
            if usage is None:
                continue
            ts_list.append(float(row["monotonic_s"]))
            cpu_list.append(float(usage) / 1e6)
            if pool.get("memory.stat") is not None:
                mem_stat_avail = True
            if pool.get("memory.peak") is not None:
                mem_peak_avail = True

    intervals = [(begins[c]["start_s"], ends[c]["end_s"], c) for c in matched_ids]

    # First pass: extract raw targets & pre-exec features for all calls in this task
    raw_calls: list[dict[str, Any]] = []
    for idx, (t0, t1, cid) in enumerate(intervals):
        b = begins[cid]
        e = ends[cid]
        dur = max(0.0, t1 - t0)

        overlap_sibling = any(
            j != idx and s2 < t1 and t0 < e2
            for j, (s2, e2, _) in enumerate(intervals)
        )
        i_lo = bisect_left(ts_list, t0)
        i_hi = bisect_right(ts_list, t1)
        samples_inside = i_hi - i_lo

        c0 = interp_cumulative(ts_list, cpu_list, t0, MAX_BRACKET_GAP_S)
        c1 = interp_cumulative(ts_list, cpu_list, t1, MAX_BRACKET_GAP_S)
        cpu_s = max(0.0, c1 - c0) if (c0 is not None and c1 is not None and c1 >= c0 - 1e-6) else None

        pre_feats, tfidf_text = extract_preexec_features(b["tool_name"], b["tool_input"], orig_ws, orig_run_dir)
        raw_calls.append({
            "instance_id": instance_id,
            "family": family,
            "swe_repo": swe_repo,
            "call_index": idx,
            "tool_use_id": cid,
            "pre_ts": t0,
            "post_ts": t1,
            "failed": e["failed"],
            "duration_s": dur,
            "cpu_s": cpu_s,
            "overlapping_sibling_tool": overlap_sibling,
            "cpu_attributable": (not overlap_sibling) and (cpu_s is not None),
            "samples_inside": samples_inside,
            "pre_feats": pre_feats,
            "tfidf_text": tfidf_text,
        })

    # Second pass: attach STRICTLY CAUSAL within-session history (only calls with post_ts <= current pre_ts!)
    records: list[dict[str, Any]] = []
    for i, cur in enumerate(raw_calls):
        cur_pre = cur["pre_ts"]
        completed_prior = [p for p in raw_calls[:i] if p["post_ts"] <= cur_pre]

        prior_durs = [p["duration_s"] for p in completed_prior]
        prior_cpus = [p["cpu_s"] for p in completed_prior if p["cpu_attributable"] and p["cpu_s"] is not None]
        same_tool = [p for p in completed_prior if p["pre_feats"]["tool_name"] == cur["pre_feats"]["tool_name"]]
        same_cls = [p for p in completed_prior if p["pre_feats"]["cmd_class"] == cur["pre_feats"]["cmd_class"]]
        same_cls_durs = [p["duration_s"] for p in same_cls]
        same_cls_cpus = [p["cpu_s"] for p in same_cls if p["cpu_attributable"] and p["cpu_s"] is not None]

        # Strictly causal prior Write to .py files in this session (already completed before cur_pre)
        prior_py_writes = [p for p in completed_prior if p["pre_feats"]["_write_is_py"]]
        prior_written_py_bytes = sum(p["pre_feats"]["write_content_bytes"] for p in prior_py_writes)
        prior_written_py_lines = sum(p["pre_feats"]["_write_line_count"] for p in prior_py_writes)
        prior_written_py_heavy_pkg = int(any(p["pre_feats"]["_write_has_heavy_pkg"] for p in prior_py_writes))

        last_done = max(completed_prior, key=lambda p: p["post_ts"]) if completed_prior else None
        last_cpu_done = max(
            [p for p in completed_prior if p["cpu_attributable"] and p["cpu_s"] is not None],
            key=lambda p: p["post_ts"],
            default=None,
        )

        causal_hist = {
            "call_index": i,
            "elapsed_session_s": max(0.0, cur_pre - task_start_s),
            "prior_completed_calls": len(completed_prior),
            "prior_failed_calls": sum(1 for p in completed_prior if p["failed"]),
            "prior_same_tool_count": len(same_tool),
            "prior_same_class_count": len(same_cls),
            "prev_call_duration_s": last_done["duration_s"] if last_done else None,
            "prev_call_cpu_s": last_cpu_done["cpu_s"] if last_cpu_done else None,
            "prior_mean_duration_s": (sum(prior_durs) / len(prior_durs)) if prior_durs else None,
            "prior_max_duration_s": max(prior_durs) if prior_durs else None,
            "prior_mean_cpu_s": (sum(prior_cpus) / len(prior_cpus)) if prior_cpus else None,
            "prior_max_cpu_s": max(prior_cpus) if prior_cpus else None,
            "prior_same_class_mean_duration_s": (sum(same_cls_durs) / len(same_cls_durs)) if same_cls_durs else None,
            "prior_same_class_mean_cpu_s": (sum(same_cls_cpus) / len(same_cls_cpus)) if same_cls_cpus else None,
            "prior_same_class_max_cpu_s": max(same_cls_cpus) if same_cls_cpus else None,
            "prior_high_cpu_count_ge2": sum(1 for c in prior_cpus if c >= 2.0),
            "prior_written_py_bytes": prior_written_py_bytes,
            "prior_written_py_lines": prior_written_py_lines,
            "prior_written_py_heavy_pkg": prior_written_py_heavy_pkg,
        }

        clean_pre = {k: v for k, v in cur["pre_feats"].items() if not k.startswith("_")}
        records.append({
            "instance_id": instance_id,
            "family": family,
            "swe_repo": swe_repo,
            "tool_use_id": cur["tool_use_id"],
            "failed": cur["failed"],
            "duration_s": cur["duration_s"],
            "cpu_s": cur["cpu_s"],
            "overlapping_sibling_tool": cur["overlapping_sibling_tool"],
            "cpu_attributable": cur["cpu_attributable"],
            "samples_inside": cur["samples_inside"],
            "pre_exec": clean_pre,
            "tfidf_text": cur["tfidf_text"],
            "causal_history": causal_hist,
        })

    rejected = summary.get("tools_rejected_without_hooks") or {}
    return {
        "task_meta": {
            "instance_id": instance_id,
            "family": family,
            "swe_repo": swe_repo,
            "obs_valid": bool(quality.get("valid")),
            "unmatched_hooks": unmatched,
            "rejected_without_hooks": len(rejected) if isinstance(rejected, dict) else 0,
            "mem_stat_available": mem_stat_avail,
            "mem_peak_available": mem_peak_avail,
            "executed_calls": len(records),
        },
        "records": records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()

    t0 = time.monotonic()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    entries = corpus["tasks"] if isinstance(corpus, dict) else corpus
    args.out.mkdir(parents=True, exist_ok=True)

    if args.workers > 1 and len(entries) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(process_one_task, entries))
    else:
        results = [process_one_task(e) for e in entries]

    metas = [r["task_meta"] for r in results]
    records = [rec for r in results for rec in r["records"]]

    ds_path = args.out / "dataset.jsonl"
    with ds_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    non_ov = [r for r in records if r["cpu_attributable"]]
    sampled = [r for r in non_ov if r["samples_inside"] >= 1]
    swe_repos = Counter(m["swe_repo"] for m in metas if m["family"] == "swe")

    audit = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_path": str(args.corpus),
        "corpus_sha256": sha256_file(args.corpus),
        "extractor_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_sha256": sha256_file(ds_path),
        "total_tasks": len(metas),
        "tasks_by_family": dict(Counter(m["family"] for m in metas)),
        "swe_unique_repos": len(swe_repos),
        "swe_tasks_per_repo": dict(swe_repos.most_common()),
        "observation_valid_tasks": sum(1 for m in metas if m["obs_valid"]),
        "mem_peak_available_tasks": sum(1 for m in metas if m["mem_peak_available"]),
        "mem_stat_available_tasks": sum(1 for m in metas if m["mem_stat_available"]),
        "total_executed_calls": len(records),
        "total_failed_calls": sum(1 for r in records if r["failed"]),
        "total_unmatched_hooks": sum(m["unmatched_hooks"] for m in metas),
        "total_rejected_without_hooks": sum(m["rejected_without_hooks"] for m in metas),
        "overlapping_sibling_calls": sum(1 for r in records if r["overlapping_sibling_tool"]),
        "cpu_attributable_calls": len(non_ov),
        "cpu_attributable_pct": 100.0 * len(non_ov) / len(records) if records else 0.0,
        "cpu_attributable_sampled_ge1": len(sampled),
        "cpu_attributable_sub50ms": len(non_ov) - len(sampled),
        "total_attributable_cpu_s": sum(r["cpu_s"] for r in non_ov),
        "sampled_ge1_attributable_cpu_s": sum(r["cpu_s"] for r in sampled),
    }
    (args.out / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Extracted {len(records)} calls across {len(metas)} tasks "
        f"(CPU-attributable={len(non_ov)}, sampled>=1={len(sampled)}, SWE repos={len(swe_repos)}) "
        f"in {time.monotonic() - t0:.2f}s -> {args.out}"
    )


if __name__ == "__main__":
    main()
