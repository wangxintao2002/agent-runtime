#!/usr/bin/env python3
"""Production-ready Unified CLI & Live Upstream LLM Proxy + Claude Code HTTP Hook Daemon for AgentOS.

Capabilities:
  1. `probe-cpus` : Auto-detect cleanest idle physical cores on a single NUMA node (SMT-aware).
  2. `gen-config` : Generate ready-to-use Claude Code `--settings` JSON & launch env exports.
  3. `serve`      : Start unified AgentOS Runtime supervising live concurrent Claude Code sessions:
                    - Native HTTP `PreToolUse` / `PostToolUse` / `PostToolUseFailure` scheduling hook
                    - Real upstream Anthropic/DeepSeek HTTPS/HTTP pass-through proxy (`/anthropic/...`)
                      that automatically tracks per-agent `LLM_INFLIGHT` windows for zero-lag core reclaim!
                    - Live `/health` and `/metrics` 5-dimensional telemetry endpoints + periodic console status.
                    - Guaranteed zero-leftover cgroup v2 cleanup on SIGINT/SIGTERM.
"""
from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import signal
import ssl
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.cgroup_manager import format_cpu_list, parse_cpu_range  # noqa: E402
from runtime.models import ToolRequest, is_lc_group, parse_posix_times_file  # noqa: E402
from runtime.parallelism import align_environment, align_shell_command  # noqa: E402
from runtime.scheduler import AgentOSRuntime  # noqa: E402


def probe_clean_physical_cpus(count: int, numa_node: int = 1, sample_s: float = 0.4) -> list[int]:
    """Identify the `count` least-busy physical cores (checking SMT siblings) on `numa_node`."""
    node_cpulist_p = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
    if node_cpulist_p.exists():
        node_cpus = set(parse_cpu_range(node_cpulist_p.read_text(encoding="utf-8")))
    else:
        node_cpus = set(range(os.cpu_count() or 1))

    # Deduplicate SMT siblings so we only select distinct physical cores
    phys_to_sibs: dict[int, list[int]] = {}
    for c in sorted(node_cpus):
        sib_p = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        if sib_p.exists():
            sibs = parse_cpu_range(sib_p.read_text(encoding="utf-8"))
        else:
            sibs = [c]
        rep = min(sibs)
        if rep in node_cpus:
            phys_to_sibs[rep] = sibs

    def _snap() -> dict[int, tuple[int, int]]:
        out: dict[int, tuple[int, int]] = {}
        for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
                parts = line.split()
                cid = int(parts[0][3:])
                vals = [int(x) for x in parts[1:]]
                busy = sum(vals) - vals[3] - (vals[4] if len(vals) > 4 else 0)
                out[cid] = (busy, sum(vals))
        return out

    a = _snap()
    time.sleep(max(0.05, sample_s))
    b = _snap()

    ranked: list[tuple[float, int]] = []
    for pcpu, sibs in phys_to_sibs.items():
        max_pct = 0.0
        for s in sibs:
            if s in a and s in b:
                dt = max(1, b[s][1] - a[s][1])
                pct = 100.0 * (b[s][0] - a[s][0]) / dt
                if pct > max_pct:
                    max_pct = pct
        ranked.append((max_pct, pcpu))
    ranked.sort()
    chosen = sorted(c for _, c in ranked[:count])
    if len(chosen) < count:
        raise RuntimeError(f"Only found {len(chosen)} physical CPUs on NUMA {numa_node}, requested {count}")
    return chosen


def generate_claude_settings(gateway_url: str, task_group: str = "code", hook_timeout_s: int = 120) -> dict[str, Any]:
    hook_url = f"{gateway_url.rstrip('/')}/hooks?task_group={task_group}"
    return {
        "hooks": {
            ev: [{"hooks": [{"type": "http", "url": hook_url, "timeout": hook_timeout_s}]}]
            for ev in ("SessionStart", "SessionEnd", "PreToolUse", "PostToolUse", "PostToolUseFailure", "Stop")
        }
    }


class LiveAgentOSServer:
    """Unified HTTP Daemon serving real Claude Code hooks + optional upstream LLM pass-through proxy."""

    def __init__(
        self,
        runtime: AgentOSRuntime,
        *,
        host: str = "127.0.0.1",
        port: int = 19090,
        upstream_url: str | None = None,
        upstream_timeout_s: float = 180.0,
    ) -> None:
        self.rt = runtime
        self.upstream_url = upstream_url.rstrip("/") if upstream_url else None
        self.upstream_parsed = urlparse(self.upstream_url) if self.upstream_url else None
        self.upstream_timeout_s = upstream_timeout_s

        self._lock = threading.Lock()
        self._active_calls: dict[str, dict[str, Any]] = {}
        self.proxy_requests = 0
        self.hook_requests = 0
        self._pid_dir = Path(tempfile.mkdtemp(prefix="agentos_live_pids_"))

        owner = self

        class LiveHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path_clean = self.path.split("?")[0]
                if path_clean == "/health":
                    self._send_json(200, {
                        "status": "ok",
                        "cpus": owner.rt.cpus,
                        "cgroup_root": str(owner.rt.domain.root),
                        "upstream_proxy": owner.upstream_url,
                    })
                elif path_clean == "/metrics":
                    st = owner.rt.status()
                    st["live_gateway"] = {
                        "hook_requests": owner.hook_requests,
                        "proxy_requests": owner.proxy_requests,
                        "active_calls": len(owner._active_calls),
                    }
                    self._send_json(200, st)
                else:
                    self._send_json(404, {"error": f"unknown route: {path_clean}"})

            def do_POST(self) -> None:
                path_clean = self.path.split("?")[0]
                query = self.path.split("?", 1)[1] if "?" in self.path else ""
                qmap = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)

                n = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(n) if n > 0 else b"{}"

                if path_clean == "/hooks":
                    try:
                        payload = json.loads(raw_body.decode("utf-8"))
                    except Exception as exc:
                        self._send_json(400, {"error": f"invalid JSON: {exc}"})
                        return
                    resp = owner._handle_hook(payload, task_group=qmap.get("task_group", "auto"))
                    self._send_json(200, resp)
                    return

                if path_clean == "/llm/enter":
                    data = json.loads(raw_body.decode("utf-8") or "{}")
                    owner.rt.enter_llm_wait(str(data.get("agent_id", "unknown")), str(data.get("task_group", "auto")))
                    self._send_json(200, {"ok": True, "macro": owner.rt.macro.snapshot()})
                    return

                if path_clean == "/llm/exit":
                    data = json.loads(raw_body.decode("utf-8") or "{}")
                    owner.rt.exit_llm_wait(str(data.get("agent_id", "unknown")))
                    self._send_json(200, {"ok": True, "macro": owner.rt.macro.snapshot()})
                    return

                # Pass-through LLM API proxy (e.g., `/anthropic/v1/messages` or `/v1/messages`)
                if owner.upstream_parsed is not None and ("/v1/messages" in path_clean or path_clean.startswith("/anthropic")):
                    agent_id = self.headers.get("X-AgentOS-Agent-Id") or f"proxy_{self.client_address[1]}"
                    task_group = self.headers.get("X-AgentOS-Task-Group") or qmap.get("task_group", "auto")
                    owner._proxy_upstream(self, raw_body, agent_id=agent_id, task_group=task_group)
                    return

                self._send_json(404, {"error": f"unsupported endpoint: {path_clean}"})

        self.server = ThreadingHTTPServer((host, port), LiveHandler)
        self.server.daemon_threads = True
        self.url = f"http://{host}:{self.server.server_port}"
        self._thread: threading.Thread | None = None

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self.server.serve_forever()

    def close(self) -> None:
        with self._lock:
            stale = list(self._active_calls.keys())
        for ck in stale:
            self._finalize_call(ck, failed=True)
        self.server.shutdown()
        self.server.server_close()
        for f in self._pid_dir.glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            self._pid_dir.rmdir()
        except OSError:
            pass

    def _proxy_upstream(
        self, handler: BaseHTTPRequestHandler, raw_body: bytes, *, agent_id: str, task_group: str
    ) -> None:
        """Transparently stream upstream LLM API while signalling `LLM_INFLIGHT` proactive core reclaim."""
        assert self.upstream_parsed is not None
        is_messages = self.path_is_messages(handler.path)
        with self._lock:
            self.proxy_requests += 1

        if is_messages:
            self.rt.enter_llm_wait(agent_id, task_group)

        conn: http.client.HTTPConnection | None = None
        sent_headers = False
        try:
            u = self.upstream_parsed
            host = u.hostname or "127.0.0.1"
            port = u.port or (443 if u.scheme == "https" else 80)
            if u.scheme == "https":
                conn = http.client.HTTPSConnection(host, port, timeout=self.upstream_timeout_s, context=ssl.create_default_context())
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self.upstream_timeout_s)

            # Compose target path cleanly (strip leading `/anthropic` if upstream already ends with `/anthropic`)
            req_path = handler.path
            base_path = u.path.rstrip("/")
            if base_path and req_path.startswith(base_path + "/"):
                target_path = req_path
            elif base_path and req_path.startswith("/anthropic/") and base_path.endswith("/anthropic"):
                target_path = base_path + req_path[len("/anthropic"):]
            else:
                target_path = base_path + req_path

            fwd_headers = {
                k: v for k, v in handler.headers.items()
                if k.lower() in {
                    "content-type", "authorization", "x-api-key", "anthropic-version",
                    "anthropic-beta", "user-agent", "accept",
                }
            }
            fwd_headers["Accept-Encoding"] = "identity"
            conn.request("POST", target_path, body=raw_body, headers=fwd_headers)
            resp = conn.getresponse()

            handler.send_response(resp.status)
            ctype = resp.getheader("Content-Type", "application/json")
            handler.send_header("Content-Type", ctype)
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.close_connection = True
            sent_headers = True

            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not chunk:
                    break
                handler.wfile.write(chunk)
                handler.wfile.flush()
        except Exception as exc:
            if not sent_headers:
                err = json.dumps({"error": f"upstream proxy error: {type(exc).__name__}: {exc}"}).encode("utf-8")
                handler.send_response(502)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(err)))
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.close_connection = True
                handler.wfile.write(err)
        finally:
            if conn is not None:
                conn.close()
            if is_messages:
                self.rt.exit_llm_wait(agent_id)

    @staticmethod
    def path_is_messages(path: str) -> bool:
        clean = path.split("?")[0]
        return clean.endswith("/v1/messages")

    def _handle_hook(self, payload: dict[str, Any], task_group: str) -> dict[str, Any]:
        with self._lock:
            self.hook_requests += 1
        ev = str(payload.get("hook_event_name", ""))
        tool_name = str(payload.get("tool_name", ""))
        sess_id = str(payload.get("session_id", "default"))
        call_id = str(payload.get("tool_use_id", ""))
        call_key = f"{sess_id}:{call_id}"
        tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}

        if ev == "PreToolUse" and tool_name == "Bash":
            cmd = str(tool_input.get("command", ""))
            cwd = Path(str(payload.get("cwd", ".")))
            req = ToolRequest(
                call_id=call_id,
                agent_id=sess_id,
                task_group=task_group,
                tool_name="Bash",
                command=cmd,
                cwd=cwd,
            )
            pred = self.rt.predictor.predict(req)
            lane_name, target_cg, aligned_p, held_tokens, allow_demote = self.rt.acquire_lane(
                req, pred.is_heavy, pred.scaling_class, est_exec_s=pred.estimated_exec_s
            )
            t_admit = time.monotonic()

            macro_kind: str | None = None
            if is_lc_group(task_group):
                self.rt.macro.enter_lc()
                macro_kind = "lc"
            elif not pred.is_heavy:
                self.rt.macro.enter_light()
                macro_kind = "light"
            else:
                self.rt.macro.enter_heavy()
                macro_kind = "heavy"

            aligned_cmd = align_shell_command(cmd, aligned_p) if aligned_p is not None else cmd
            aligned_env = align_environment({}, aligned_p) if aligned_p is not None else {}

            safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in call_key)[:56]
            cpufile: Path = self._pid_dir / f"{safe}.cpu"
            pidfile: Path | None = None
            lines = [
                f"echo $$ > {shlex.quote(str(target_cg / 'cgroup.procs'))} 2>/dev/null || true",
                f"trap 'times > {shlex.quote(str(cpufile))} 2>/dev/null || true' EXIT",
            ]
            if allow_demote:
                pidfile = self._pid_dir / f"{safe}.pid"
                lines.append(f"echo $$ > {shlex.quote(str(pidfile))}")
                self.rt.reactive.register_external_pidfile(call_key, pidfile, allow_demote=True)
            for k, v in aligned_env.items():
                lines.append(f"export {k}={shlex.quote(v)}")
            lines.append(aligned_cmd)
            wrapped_cmd = f"setsid -w bash -c {shlex.quote(chr(10).join(lines))}"

            with self._lock:
                self._active_calls[call_key] = {
                    "sess_id": sess_id, "req": req, "pred": pred, "t_admit": t_admit,
                    "held_tokens": held_tokens, "macro_kind": macro_kind, "pidfile": pidfile,
                    "cpufile": cpufile,
                }
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": {**tool_input, "command": wrapped_cmd},
                }
            }

        if ev in ("PostToolUse", "PostToolUseFailure"):
            self._finalize_call(call_key, failed=(ev == "PostToolUseFailure"))
            return {}

        if ev in ("SessionEnd", "Stop"):
            with self._lock:
                stale = [k for k, v in self._active_calls.items() if v["sess_id"] == sess_id]
            for ck in stale:
                self._finalize_call(ck, failed=True)
            return {}

        return {}

    def _finalize_call(self, call_key: str, failed: bool) -> None:
        with self._lock:
            st = self._active_calls.pop(call_key, None)
        if st is None:
            return
        exec_s = max(0.0, time.monotonic() - st["t_admit"])
        mon = {"demoted": False, "peak_pids": 1, "peak_mem_mib": 0.0}
        if st["pidfile"] is not None:
            mon = self.rt.reactive.unregister_external(call_key)
            try:
                st["pidfile"].unlink(missing_ok=True)
            except OSError:
                pass
        real_cpu_s: float | None = None
        cpufile = st.get("cpufile")
        if cpufile is not None:
            real_cpu_s = parse_posix_times_file(cpufile)
            try:
                cpufile.unlink(missing_ok=True)
            except OSError:
                pass
        mk = st["macro_kind"]
        if mk in ("lc", "qa"):
            self.rt.macro.exit_lc(latency_s=exec_s)
        elif mk == "light":
            self.rt.macro.exit_light(latency_s=exec_s)
        elif mk == "heavy":
            self.rt.macro.exit_heavy()
        self.rt.release_lane(int(st["held_tokens"]))
        if self.rt.enable_online_calibration:
            self.rt.predictor.observe_completion(
                st["req"], st["pred"], wall_s=exec_s,
                cpu_s=(real_cpu_s if real_cpu_s is not None else exec_s),
                peak_pids=mon["peak_pids"], peak_mem_mib=mon["peak_mem_mib"], demoted=mon["demoted"],
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_probe = sub.add_parser("probe-cpus", help="Detect cleanest idle physical cores on a single NUMA node")
    sp_probe.add_argument("--count", type=int, default=16)
    sp_probe.add_argument("--numa-node", type=int, default=1)

    sp_cfg = sub.add_parser("gen-config", help="Generate Claude Code settings.json for live AgentOS attachment")
    sp_cfg.add_argument("--url", default="http://127.0.0.1:19090")
    sp_cfg.add_argument("--task-group", default="code")
    sp_cfg.add_argument("--out", type=Path)

    sp_srv = sub.add_parser("serve", help="Run unified live AgentOS Runtime + Claude Code HTTP Hook + LLM Proxy")
    sp_srv.add_argument("--host", default="127.0.0.1")
    sp_srv.add_argument("--port", type=int, default=19090)
    sp_srv.add_argument("--cpus", type=str, help="Explicit physical CPUs (auto-probes if omitted)")
    sp_srv.add_argument("--auto-cpu-count", type=int, default=16)
    sp_srv.add_argument("--numa-node", type=int, default=1)
    sp_srv.add_argument("--memory-max-gib", type=float, default=32.0)
    sp_srv.add_argument("--upstream", type=str, default=None, help="Upstream LLM endpoint, e.g. https://api.deepseek.com/anthropic")
    sp_srv.add_argument("--write-settings", type=Path, default=None, help="Optionally write ready-to-use Claude settings.json")
    sp_srv.add_argument("--status-interval-s", type=float, default=5.0)

    args = p.parse_args()
    if args.cmd == "probe-cpus":
        cpus = probe_clean_physical_cpus(args.count, args.numa_node)
        print(json.dumps({"numa_node": args.numa_node, "count": len(cpus), "cpus": cpus, "spec": format_cpu_list(cpus)}, indent=2))
        return

    if args.cmd == "gen-config":
        cfg = generate_claude_settings(args.url, args.task_group)
        txt = json.dumps(cfg, indent=2) + "\n"
        if args.out:
            args.out.write_text(txt, encoding="utf-8")
            print(f"Wrote Claude Code hook settings -> {args.out}")
        else:
            print(txt)
        return

    cpus = parse_cpu_range(args.cpus) if args.cpus else probe_clean_physical_cpus(args.auto_cpu_count, args.numa_node)
    stop_ev = threading.Event()

    def _on_sig(*_: Any) -> None:
        stop_ev.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    with AgentOSRuntime(cpus=cpus, numa_node=args.numa_node, memory_max_gib=args.memory_max_gib, prefix="agentos_live") as rt:
        srv = LiveAgentOSServer(rt, host=args.host, port=args.port, upstream_url=args.upstream)
        srv.start_background()
        if args.write_settings:
            args.write_settings.write_text(json.dumps(generate_claude_settings(srv.url), indent=2) + "\n", encoding="utf-8")
        print(
            f"[AgentOS Live] listening={srv.url} cpus={format_cpu_list(cpus)} (N={len(cpus)}, NUMA={args.numa_node}) "
            f"mem_max={args.memory_max_gib}GiB upstream={args.upstream or 'disabled'} cgroup={rt.domain.root}",
            flush=True,
        )
        try:
            while not stop_ev.wait(timeout=args.status_interval_s):
                m = rt.macro.snapshot()
                g = rt.parallel_gate.snapshot()
                print(
                    f"[AgentOS Status] mem={rt.telemetry.current_mem_mib/1024:.2f}/{args.memory_max_gib:.1f}GiB "
                    f"heavy_cpus={m['heavy_cpus_count']}/{m['total_cpus']} qa={m['qa_active']} "
                    f"par_active={g['active_parallel']}/{g['max_slots']} bp={g['backpressure_events']} "
                    f"demotes={rt.reactive.demotion_count} reclaims={m['proactive_reclaim_count']} "
                    f"hooks={srv.hook_requests} proxy={srv.proxy_requests}",
                    flush=True,
                )
        finally:
            srv.close()
    print("[AgentOS Live] clean shutdown complete (0 leftover cgroups).", flush=True)


if __name__ == "__main__":
    main()
