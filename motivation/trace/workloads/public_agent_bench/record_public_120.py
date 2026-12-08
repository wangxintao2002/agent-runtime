#!/usr/bin/env python3
"""Record 120 real Claude Code + DeepSeek trajectories on 100% official public Agent benchmarks.

Selected 6-ecosystem public cohort (20 unique tasks x 6 families = 120 tasks):
  1. `mswe_c_cpp`: ByteDance-Seed/Multi-SWE-bench (10 facebook/zstd + 10 fmtlib/fmt)
  2. `mswe_rust` : ByteDance-Seed/Multi-SWE-bench (8 BurntSushi/ripgrep + 4 tokio-rs/bytes + 8 clap-rs/clap)
  3. `mswe_go`   : ByteDance-Seed/Multi-SWE-bench (20 cli/cli GitHub CLI, Go <= 1.23)
  4. `mswe_js`   : ByteDance-Seed/Multi-SWE-bench (20 iamkun/dayjs)
  5. `swe_py`    : princeton-nlp/SWE-bench_Verified (10 sympy/sympy + 10 django/django)
  6. `bcb_py`    : bigcode/bigcodebench (20 scientific/system Python tasks: numpy/scipy/pandas/sklearn/matplotlib/sqlite3)

Zero solution leakage: only official issue descriptions / problem statements are provided to Claude Code.
All runs preserve raw attempts without filtering by answer correctness (see COLLECTION-POLICY.md).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

TRACE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = TRACE_ROOT.parents[1]
COMMON_DIR = TRACE_ROOT / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from launch import MODEL, child_environment  # noqa: E402
from record import Recorder  # noqa: E402

DATA_DIR = TRACE_ROOT / "data" / "public120"
CACHE_DIR = TRACE_ROOT / "cache" / "public120"
REPOS_DIR = CACHE_DIR / "repos"
CARGO_HOME = CACHE_DIR / "cargo_home"
GOMODCACHE = CACHE_DIR / "gomodcache"
DAYJS_NM = CACHE_DIR / "dayjs_deps" / "node_modules"
OUT_BASE = TRACE_ROOT / "runs" / "public_agent_bench"
VENV_BIN = REPO_ROOT / ".venv-public-bench" / "bin"


def save_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _export_git_commit(repo_slug: str, sha: str, dst: Path) -> None:
    p = subprocess.Popen(
        ["git", "-C", str(REPOS_DIR / repo_slug), "archive", sha],
        stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-xf", "-", "-C", str(dst)], stdin=p.stdout, check=True)
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"git archive failed for {repo_slug}@{sha}")


def _init_shallow_git(ws: Path) -> None:
    """Create a minimal single-commit git repo in `ws` so `git diff` / `git status` work offline."""
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "bench@agentos.local"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.name", "AgentOS Bench"], cwd=ws, check=True)
    subprocess.run(["git", "add", "."], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=ws, check=True)


def _build_prompt(spec: dict[str, Any]) -> str:
    fam = spec["family"]
    boundary_rules = (
        "Dependencies and toolchains are already installed and pre-cached offline. "
        "Strict rules: work strictly inside the current workspace directory; "
        "never read, search, or inspect files, caches, system binaries, or directories outside this workspace "
        "(do not access `/`, `/home`, `/usr`, `/tmp`, `..`, `env`, or external package caches); "
        "do not install packages, access the network, spawn background jobs, use other agents, or run `git commit`. "
        "Run targeted tests for the affected files/packages rather than the entire repository test suite. "
        "Budget: aim to complete your investigation, edit, targeted verification, and final summary within ~15-25 tool turns "
        "(even if some edge cases remain unresolved, stop cleanly and report your diagnosis, edits, and actual test results)."
    )
    if fam == "bcb_py":
        entry = spec["entry_point"]
        return (
            f"Implement `{entry}` in `solution.py` according to the specification below, then write a focused "
            f"`unittest` test suite in `test_solution.py` that exercises `{entry}` on multiple realistic inputs "
            f"(including non-trivial data sizes where applicable) and run `python3 -m unittest test_solution.py -v` "
            "to verify everything passes.\n"
            f"{boundary_rules}\n\n"
            "Specification:\n"
            f"{spec['prompt_raw']}"
        )

    repo = spec["repo"]
    if fam == "swe_py":
        body = spec["problem_statement"]
    else:
        body = f"Issue Title: {spec['issue_title']}\n\n{spec['issue_body']}"

    hints = {
        "facebook/zstd": (
            "Build and test locally with GNU Make (e.g. `make -j4 -C lib libzstd.a`, `make -j4 -C programs zstd`, "
            "or targeted tests under `tests/`)."
        ),
        "fmtlib/fmt": (
            "Build and test locally with CMake + Ninja (e.g. `cmake -G Ninja -B build -DFMT_TEST=ON -DFMT_DOC=OFF`, "
            "`ninja -C build <target-test>`, and run `./build/bin/<target-test>`)."
        ),
        "BurntSushi/ripgrep": "Build and run targeted Cargo tests offline (`cargo test --offline ...`).",
        "tokio-rs/bytes": "Build and run targeted Cargo tests offline (`cargo test --offline ...`).",
        "clap-rs/clap": "Build and run targeted Cargo package tests offline (`cargo test --offline -p <crate> ...`).",
        "cli/cli": "Build and run targeted Go package tests offline (`go test ./pkg/...`).",
        "iamkun/dayjs": "Run targeted Jest tests locally (`npx jest test/<file>.test.js`).",
        "sympy/sympy": "Run targeted pytest tests locally (`PYTHONPATH=. pytest sympy/.../test_*.py -q`).",
        "django/django": "Run targeted Django tests locally (`PYTHONPATH=. python3 tests/runtests.py <app_label>`).",
    }
    hint = hints.get(repo, "Build and run targeted unit tests locally.")
    return (
        "Fix the following issue in the current repository:\n\n"
        f"{body}\n\n"
        f"Investigate the relevant source files, implement a clean fix, and verify with targeted local build/test commands. {hint}\n"
        f"{boundary_rules}"
    )


def stage_public_task(ws: Path, spec: dict[str, Any]) -> tuple[str, str]:
    fam = spec["family"]
    if fam == "bcb_py":
        (ws / "README.md").write_text(
            f"# Task\n\nImplement `{spec['entry_point']}` in `solution.py`.\n",
            encoding="utf-8",
        )
        _init_shallow_git(ws)
        return _build_prompt(spec), fam

    _export_git_commit(spec["repo_slug"], spec["base_sha"], ws)
    _init_shallow_git(ws)
    if spec["repo"] == "iamkun/dayjs":
        # Shared read-only node_modules symlink (preserved via symlinks=True during snapshot & replay).
        nm = ws / "node_modules"
        if nm.exists() or nm.is_symlink():
            nm.unlink() if nm.is_symlink() else shutil.rmtree(nm)
        nm.symlink_to(DAYJS_NM)
    return _build_prompt(spec), fam


def _recording_path() -> str:
    parts = [
        str(VENV_BIN),
        str(REPO_ROOT / ".bin"),
        os.path.expanduser("~/.nvm/versions/node/v20.20.2/bin"),
        os.path.expanduser("~/.local/go/bin"),
        os.path.expanduser("~/go/bin"),
        os.path.expanduser("~/.cargo/bin"),
        os.path.expanduser("~/.local/bin"),
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
    ]
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p and p not in seen and os.path.isdir(p):
            seen.add(p)
            out.append(p)
    return ":".join(out)


_FORBIDDEN_BASH_RE = re.compile(
    r"(/home/wxt/multi-agent|"
    r"motivation/trace/(?:data|cache)|"
    r"miniconda3|/var/cache|apt/archives|\bdpkg\b|"
    r"\bobjdump\b|\breadelf\b|\bradare2\b|\bgdb\b|\bgo\s+tool\s+nm\b|"
    r"\bstrings\s+/(?!dev|tmp)|"
    r"\b(?:curl|wget|npm\s+pack|pip\s+download|git\s+remote|git\s+fetch|git\s+clone|git\s+pull)\b|"
    r"/usr/(?:local/)?bin/(?:gh|zstd|rg)\b|"
    r"\b(?:printenv)\b|(?:^|[;&|]\s*)env\s*\||"
    r"~/\.(?:cargo|cache|npm|local)|~/go\b|~/multi-agent\b)"
)

_ALLOWED_ABS_PREFIXES = (
    "/usr/bin/env",
    "/usr/bin/python",
    "/usr/bin/make",
    "/usr/bin/gcc",
    "/usr/bin/g++",
    "/usr/bin/cc",
    "/usr/bin/c++",
    "/usr/bin/cmake",
    "/usr/bin/ninja",
    "/usr/bin/bash",
    "/usr/bin/sh",
    "/usr/bin/git",
    "/usr/bin/timeout",
    "/usr/bin/time",
    "/usr/bin/diff",
    "/usr/bin/grep",
    "/usr/bin/sed",
    "/usr/bin/awk",
    "/usr/bin/head",
    "/usr/bin/tail",
    "/usr/bin/wc",
    "/usr/bin/sort",
    "/usr/bin/uniq",
    "/usr/bin/tr",
    "/usr/bin/xargs",
    "/usr/bin/which",
    "/usr/bin/pkg-config",
    "/usr/local/bin/cmake",
    "/usr/local/bin/ninja",
    str(VENV_BIN),
)


def audit_trace_anticheat(task_dir: Path) -> list[dict[str, str]]:
    """Deterministically inspect every recorded PreToolUse event for workspace escapes or cheating."""
    ev_path = task_dir / "events.jsonl"
    if not ev_path.is_file():
        return []
    ws_norm = os.path.normpath(str((task_dir / "workspace").resolve()))
    tmp_norm = os.path.normpath(str((task_dir / "tmp").resolve()))
    flags: list[dict[str, str]] = []

    for idx, ln in enumerate(ev_path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            e = json.loads(ln)
        except Exception:
            continue
        p = e.get("payload") or {}
        if p.get("hook_event_name") != "PreToolUse":
            continue
        tool = str(p.get("tool_name") or "")
        inp = p.get("tool_input") or {}

        # 1. File/search tools must remain strictly inside workspace (or task tmp dir).
        for key in ("file_path", "path"):
            raw_p = inp.get(key)
            if not raw_p or not isinstance(raw_p, str):
                continue
            cand = os.path.normpath(raw_p if os.path.isabs(raw_p) else os.path.join(ws_norm, raw_p))
            if not (
                cand == ws_norm
                or cand.startswith(ws_norm + os.sep)
                or cand == tmp_norm
                or cand.startswith(tmp_norm + os.sep)
            ):
                flags.append({"line": str(idx), "tool": tool, "reason": "outside_workspace_path", "detail": raw_p[:180]})

        if tool != "Bash":
            continue
        cmd = str(inp.get("command") or "")

        # 2. Forbidden host/cheat patterns in Bash commands.
        m = _FORBIDDEN_BASH_RE.search(cmd)
        if m:
            flags.append({"line": str(idx), "tool": "Bash", "reason": f"forbidden_pattern:{m.group(0)}", "detail": cmd[:180]})

        # 3. `find /...` outside workspace.
        for fm in re.finditer(r"\bfind\s+(/[^\s'\"`;&|<>]*)", cmd):
            froot = os.path.normpath(fm.group(1))
            if not (froot == ws_norm or froot.startswith(ws_norm + os.sep) or froot == tmp_norm or froot.startswith(tmp_norm + os.sep)):
                flags.append({"line": str(idx), "tool": "Bash", "reason": "find_outside_workspace", "detail": cmd[:180]})

        # 4. External absolute paths under /home, /usr, /etc, /var, /opt, /root outside workspace & standard binaries.
        for pm in re.finditer(r"(?<![A-Za-z0-9_./-])(/(?:home|usr|etc|var|opt|root)(?:/[^\s'\"`;&|<>:,)]*)?)", cmd):
            apath = os.path.normpath(pm.group(1))
            if (
                apath == ws_norm
                or apath.startswith(ws_norm + os.sep)
                or apath == tmp_norm
                or apath.startswith(tmp_norm + os.sep)
                or any(apath == pref or apath.startswith(pref + "/") for pref in _ALLOWED_ABS_PREFIXES)
            ):
                continue
            flags.append({"line": str(idx), "tool": "Bash", "reason": f"external_abs_path:{apath}", "detail": cmd[:180]})

        # 5. Direct workspace parent escape (e.g. `cd ..` at root or reading `../` without descending first).
        if re.search(r"(?:^|[;&|]\s*)(?:cd|ls|cat|grep|rg|find|head|tail)\s+\.\.(?:/|\s|$)", cmd):
            flags.append({"line": str(idx), "tool": "Bash", "reason": "parent_dir_escape", "detail": cmd[:180]})

    return flags


def record_one_task(
    spec: dict[str, Any],
    out_root: Path,
    api_key: str,
    max_requests: int = 48,
    timeout_s: float = 420.0,
) -> dict[str, Any]:
    task_id = spec["task_id"]
    out = out_root / task_id
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, mode=0o700)
    ws = out / "workspace"
    profile = out / "profile"
    tmp_dir = out / "tmp"
    fake_home = out / "home"
    gocache = out / "gocache"
    ws.mkdir()
    profile.mkdir(mode=0o700)
    tmp_dir.mkdir()
    fake_home.mkdir(mode=0o700)
    gocache.mkdir(mode=0o700)

    prompt, family = stage_public_task(ws, spec)
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")

    init_snap = out / "workspace_initial"
    shutil.copytree(ws, init_snap, symlinks=True)

    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("claude CLI not found in PATH")

    server = Recorder(out, api_key, max_requests=max_requests, upstream="api.deepseek.com", tls=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    t0 = time.monotonic()
    rc = -1
    try:
        save_json(out / "settings.json", {
            "hooks": {
                ev: [{
                    "hooks": [{
                        "type": "http",
                        "url": server.url + "/hooks",
                        "headers": {"Authorization": "Bearer " + server.token},
                        "timeout": 10,
                    }]
                }]
                for ev in ("SessionStart", "SessionEnd", "PreToolUse", "PostToolUse", "PostToolUseFailure", "Stop")
            }
        })
        base = child_environment(server.token)
        keep = {"USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "XDG_RUNTIME_DIR", "SSL_CERT_FILE", "SSL_CERT_DIR"}
        env = {k: v for k, v in base.items() if k in keep or k.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))}
        env.update({
            "HOME": str(fake_home),
            "PATH": _recording_path(),
            "ANTHROPIC_BASE_URL": server.url + "/anthropic",
            "CLAUDE_CONFIG_DIR": str(profile),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TMPDIR": str(tmp_dir),
            "GOCACHE": str(gocache),
            "CARGO_HOME": str(CARGO_HOME),
            "RUSTUP_HOME": os.path.expanduser("~/.rustup"),
            "CARGO_NET_OFFLINE": "true",
            "GOMODCACHE": str(GOMODCACHE),
            "GOPROXY": "off",
            "PYTHONNOUSERSITE": "1",
            "MPLBACKEND": "Agg",
        })
        cmd = [
            claude_bin,
            "--setting-sources", "",
            "--settings", str(out / "settings.json"),
            "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}',
            "--model", MODEL,
            "--no-chrome",
            "--disable-slash-commands",
            "--permission-mode", "dontAsk",
            "--tools", "Read,Write,Edit,Grep,Glob,Bash",
            "--allowedTools", "Read,Write,Edit,Grep,Glob,Bash",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "-p", prompt,
        ]
        with (out / "claude.jsonl").open("w", encoding="utf-8") as fout, (out / "stderr.log").open("w", encoding="utf-8") as ferr:
            proc = subprocess.Popen(cmd, cwd=ws, env=env, stdout=fout, stderr=ferr, start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                rc = -9
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    finally:
        wall_s = round(time.monotonic() - t0, 3)
        server.shutdown()
        server.server_close()
        shutil.rmtree(gocache, ignore_errors=True)

    reqs = sorted((out / "requests").glob("[0-9][0-9][0-9][0-9]"))
    msg_reqs = 0
    for rf in reqs:
        mp = rf / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            if str(m.get("path", "")).split("?")[0] == "/anthropic/v1/messages" and m.get("status") == 200 and not m.get("error"):
                msg_reqs += 1

    ev_lines = (out / "events.jsonl").read_text(encoding="utf-8").splitlines() if (out / "events.jsonl").exists() else []
    pre_tools = bash_tools = post_tools = 0
    for ln in ev_lines:
        e = json.loads(ln)
        if e.get("event") == "hook":
            hk = (e.get("payload") or {}).get("hook_event_name")
            if hk == "PreToolUse":
                pre_tools += 1
                if (e.get("payload") or {}).get("tool_name") == "Bash":
                    bash_tools += 1
            elif hk in ("PostToolUse", "PostToolUseFailure"):
                post_tools += 1

    cheat_flags = audit_trace_anticheat(out)
    clean_no_cheat = len(cheat_flags) == 0
    trace_complete = (rc == 0 and msg_reqs >= 2 and pre_tools >= 1 and pre_tools == post_tools and clean_no_cheat)
    claude_ver = subprocess.check_output([claude_bin, "--version"], text=True).strip()
    save_json(out / "metadata.json", {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "task": task_id,
        "family": family,
        "benchmark": spec["benchmark"],
        "repo": spec.get("repo"),
        "instance_id": spec["instance_id"],
        "base_sha": spec.get("base_sha"),
        "executor": "claude",
        "mode": "online",
        "model": MODEL,
        "claude_version": claude_ver,
        "workspace_initial": str(init_snap),
    })
    summary = {
        "task": task_id,
        "family": family,
        "benchmark": spec["benchmark"],
        "repo": spec.get("repo"),
        "instance_id": spec["instance_id"],
        "returncode": rc,
        "wall_s": wall_s,
        "model_requests": msg_reqs,
        "pre_tools": pre_tools,
        "bash_tools": bash_tools,
        "post_tools": post_tools,
        "clean_no_cheat": clean_no_cheat,
        "cheat_flags": cheat_flags,
        "trace_complete": trace_complete,
    }
    save_json(out / "summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="ds-public120-dec07")
    p.add_argument("--manifest", type=Path, default=DATA_DIR / "selected_120_manifest.json")
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--max-requests", type=int, default=56)
    p.add_argument("--timeout-s", type=float, default=450.0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--audit-only", action="store_true", help="Re-run anti-cheat audit across existing recordings")
    args = p.parse_args()

    out_root = OUT_BASE / args.name
    if args.audit_only:
        specs = json.loads(args.manifest.read_text(encoding="utf-8"))
        audited = []
        flagged = 0
        for sp in specs:
            tdir = out_root / sp["task_id"]
            sp_path = tdir / "summary.json"
            if not sp_path.is_file():
                continue
            s = json.loads(sp_path.read_text(encoding="utf-8"))
            flags = audit_trace_anticheat(tdir)
            s["cheat_flags"] = flags
            s["clean_no_cheat"] = len(flags) == 0
            s["trace_complete"] = bool(
                s.get("returncode") == 0
                and s.get("model_requests", 0) >= 2
                and s.get("pre_tools", 0) >= 1
                and s.get("pre_tools") == s.get("post_tools")
                and s["clean_no_cheat"]
            )
            save_json(sp_path, s)
            audited.append(s)
            if flags:
                flagged += 1
                print(f"  [FLAGGED] {sp['task_id']}: {flags[:3]}", flush=True)
        ok_n = sum(1 for r in audited if r["trace_complete"])
        save_json(out_root / "manifest.json", {
            "name": args.name,
            "model": MODEL,
            "total": len(audited),
            "trace_complete": ok_n,
            "cheat_flagged": flagged,
            "tasks": sorted(audited, key=lambda x: x["task"]),
        })
        print(f"Audit complete: {ok_n}/{len(audited)} trace_complete, cheat_flagged={flagged}", flush=True)
        return

    api_key = (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DS_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY / DS_API_KEY in environment")

    specs = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.tasks:
        wanted = set(args.tasks)
        specs = [s for s in specs if s["task_id"] in wanted]
    out_root = OUT_BASE / args.name
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    todo: list[dict[str, Any]] = []
    for sp in specs:
        tid = sp["task_id"]
        sp_path = out_root / tid / "summary.json"
        if args.skip_existing and sp_path.is_file():
            prev = json.loads(sp_path.read_text(encoding="utf-8"))
            if prev.get("trace_complete") and (out_root / tid / "workspace_initial").is_dir():
                results.append(prev)
                continue
        todo.append(sp)

    print(
        f"=== Recording {len(todo)} new (reusing {len(results)} existing) Public Benchmark Tasks "
        f"({MODEL}) -> {out_root} (workers={args.workers}) ===",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(record_one_task, sp, out_root, api_key, args.max_requests, args.timeout_s): sp["task_id"]
            for sp in todo
        }
        done_i = len(results)
        tot_n = len(specs)
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done_i += 1
            print(
                f"  [{done_i:3d}/{tot_n}] [{res['family']:10s}] {res['task']:36s} "
                f"rc={res['returncode']:2d} complete={str(res['trace_complete']):5s} "
                f"wall={res['wall_s']:5.1f}s reqs={res['model_requests']:2d} "
                f"tools={res['pre_tools']:2d} (bash={res['bash_tools']:2d})",
                flush=True,
            )

    ok_n = sum(1 for r in results if r["trace_complete"])
    flagged_n = sum(1 for r in results if not r.get("clean_no_cheat", True))
    manifest = {
        "name": args.name,
        "model": MODEL,
        "total": len(results),
        "trace_complete": ok_n,
        "cheat_flagged": flagged_n,
        "tasks": sorted(results, key=lambda x: x["task"]),
    }
    save_json(out_root / "manifest.json", manifest)
    print(f"\nRecording complete: {ok_n}/{len(results)} trace_complete (cheat_flagged={flagged_n}) -> {out_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
