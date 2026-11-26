#!/usr/bin/env python3
"""Lightweight HTTP/JSON daemon + Claude Code PreToolUse/PostToolUse hook CLI for AgentOS Runtime.

Endpoints:
  GET  /health       -> liveness + cgroup root
  GET  /metrics      -> live 5-dim telemetry + macro budget + predictor stats
  POST /predict      -> sub-ms dual-target pre-execution prediction (returns lane + aligned env/cmd)
  POST /llm/enter    -> notify runtime that agent entered remote LLM wait (proactive core reclaim)
  POST /llm/exit     -> notify runtime that agent exited remote LLM wait
  POST /execute      -> run a tool command directly under cgroup supervision & self-calibration

Zero external dependencies (pure Python stdlib `http.server.ThreadingHTTPServer`).
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import urllib.request
from typing import Any

from runtime.cgroup_manager import parse_cpu_range
from runtime.models import ToolRequest
from runtime.parallelism import align_environment, align_shell_command
from runtime.scheduler import AgentOSRuntime


def make_handler(rt: AgentOSRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep stdout clean

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "cgroup_root": str(rt.domain.root), "cpus": rt.cpus})
            elif self.path == "/metrics":
                self._send_json(200, rt.status())
            else:
                self._send_json(404, {"error": f"unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            try:
                data = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return

            if self.path == "/llm/enter":
                rt.enter_llm_wait(str(data.get("agent_id", "unknown")), str(data.get("task_group", "auto")))
                self._send_json(200, {"ok": True, "macro": rt.macro.snapshot()})
                return

            if self.path == "/llm/exit":
                rt.exit_llm_wait(str(data.get("agent_id", "unknown")))
                self._send_json(200, {"ok": True, "macro": rt.macro.snapshot()})
                return

            if self.path == "/predict":
                req = ToolRequest(
                    call_id=str(data.get("call_id", "pred")),
                    agent_id=str(data.get("agent_id", "default")),
                    task_group=str(data.get("task_group", "code")),
                    tool_name=str(data.get("tool_name", "Bash")),
                    command=str(data.get("command", "")),
                    cwd=Path(str(data.get("cwd", "."))),
                )
                pred = rt.predictor.predict(req)
                budget = rt.macro.current_slot_width("heavy_s0") if pred.scaling_class == "true_parallel" else (1 if pred.is_heavy else None)
                aligned_cmd = align_shell_command(req.command, budget) if budget is not None else req.command
                aligned_env = align_environment({}, budget) if budget is not None else {}
                self._send_json(
                    200,
                    {
                        "is_heavy": pred.is_heavy,
                        "heavy_prob": round(pred.heavy_prob, 4),
                        "scaling_class": pred.scaling_class,
                        "signature": pred.signature,
                        "source": pred.source,
                        "decision_us": round(pred.decision_us, 2),
                        "recommended_parallelism": budget,
                        "aligned_command": aligned_cmd,
                        "aligned_env": aligned_env,
                    },
                )
                return

            if self.path == "/execute":
                req = ToolRequest(
                    call_id=str(data.get("call_id", "exec")),
                    agent_id=str(data.get("agent_id", "default")),
                    task_group=str(data.get("task_group", "code")),
                    tool_name=str(data.get("tool_name", "Bash")),
                    command=str(data.get("command", "")),
                    cwd=Path(str(data.get("cwd", "."))),
                    timeout_s=float(data.get("timeout_s", 120.0)),
                )
                res = rt.run_tool(req)
                self._send_json(200, res.to_dict())
                return

            self._send_json(404, {"error": f"unknown endpoint: {self.path}"})

    return Handler


def start_daemon_server(rt: AgentOSRuntime, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(rt))
    srv.daemon_threads = True
    return srv


def claude_code_pre_hook(daemon_url: str, task_group: str = "code") -> int:
    """Claude Code PreToolUse hook entrypoint (reads hook JSON on stdin, emits updatedInput JSON if aligned)."""
    payload = json.loads(sys.stdin.read() or "{}")
    tool_name = str(payload.get("tool_name", ""))
    tool_input = payload.get("tool_input") or {}
    if tool_name != "Bash":
        return 0
    cmd = str(tool_input.get("command", ""))
    req_body = json.dumps(
        {
            "call_id": str(payload.get("tool_use_id", "hook")),
            "agent_id": str(payload.get("session_id", "claude")),
            "task_group": task_group,
            "tool_name": tool_name,
            "command": cmd,
            "cwd": str(payload.get("cwd", ".")),
        }
    ).encode("utf-8")
    req = urllib.request.Request(f"{daemon_url.rstrip('/')}/predict", data=req_body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=0.5) as resp:
            decision = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return 0  # Fail-open: never break Claude Code if daemon is offline

    if decision.get("recommended_parallelism") is not None:
        env_prefix = " ".join(f"{k}={v}" for k, v in (decision.get("aligned_env") or {}).items())
        new_cmd = f"{env_prefix} {decision['aligned_command']}".strip()
        if new_cmd != cmd:
            out = {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "updatedInput": {**tool_input, "command": new_cmd},
                }
            }
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_serve = sub.add_parser("serve", help="Run the AgentOS Runtime HTTP daemon")
    sp_serve.add_argument("--host", default="127.0.0.1")
    sp_serve.add_argument("--port", type=int, default=19090)
    sp_serve.add_argument("--cpus", type=str, required=True, help="Physical CPUs on a single NUMA node, e.g. 34-45,54,57,58,60")
    sp_serve.add_argument("--numa-node", type=int, default=1)
    sp_serve.add_argument("--heavy-slots", type=int, default=4)
    sp_serve.add_argument("--memory-max-gib", type=int, default=48)

    sp_hook = sub.add_parser("hook-pre", help="Claude Code PreToolUse hook client")
    sp_hook.add_argument("--url", default="http://127.0.0.1:19090")
    sp_hook.add_argument("--task-group", default="code")

    args = p.parse_args()
    if args.cmd == "hook-pre":
        sys.exit(claude_code_pre_hook(args.url, args.task_group))

    cpus = parse_cpu_range(args.cpus)
    with AgentOSRuntime(
        cpus=cpus,
        numa_node=args.numa_node,
        n_heavy_slots=args.heavy_slots,
        memory_max_gib=args.memory_max_gib,
    ) as rt:
        srv = start_daemon_server(rt, host=args.host, port=args.port)
        actual_port = srv.server_address[1]
        print(f"AgentOS Runtime daemon listening on http://{args.host}:{actual_port} (cpus={cpus}, cgroup={rt.domain.root})", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()


if __name__ == "__main__":
    main()
