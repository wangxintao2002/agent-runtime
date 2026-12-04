"""Production-style AgentOS HTTP Gateway & Replay Proxy for real Claude Code CLI integration.

Serves real `/home/wxt/.local/bin/claude` processes with:
  1. Per-session Anthropic SSE endpoint (`/session/<sid>/anthropic/v1/messages`)
     - Streams deterministic recorded or scripted multi-turn responses (zero cloud API flake)
     - Fires real gateway `LLM_INFLIGHT` notifications (`enter_llm_wait` / `exit_llm_wait`)
  2. Real Claude Code HTTP hook endpoint (`/session/<sid>/hooks`)
     - `PreToolUse`: sub-ms `PreExecPredictor` classification, work-conserving heavy concurrency gate,
       cross-ecosystem parallelism alignment, atomic cgroup v2 migration via `setsid -w` + `updatedInput`,
       and 250 ms `ReactiveFallbackMonitor` pidfile registration for fast-lane tools
     - `PostToolUse` / `PostToolUseFailure`: releases gates, updates macro controller, collects reactive
       demotion & usage stats, and feeds real completion telemetry back into online self-calibration
"""
from __future__ import annotations

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
import sys
import tempfile
import threading
import time
from typing import Any

from runtime.models import ToolRequest, is_lc_group, parse_posix_times_file
from runtime.parallelism import align_environment, align_shell_command
from runtime.scheduler import AgentOSRuntime

TRACE_COMMON = Path(__file__).resolve().parents[1] / "motivation" / "trace" / "common"
if str(TRACE_COMMON) not in sys.path:
    sys.path.append(str(TRACE_COMMON))
import replay as trace_replay  # noqa: E402


@dataclass
class ToolCallRecord:
    session_id: str
    agent_id: str
    task_group: str
    call_id: str
    tool_name: str
    command: str
    lane: str
    predicted_heavy: bool
    scaling_class: str
    prediction_source: str
    aligned_parallelism: int | None
    predict_us: float
    hook_overhead_ms: float
    queue_wait_ms: float
    exec_s: float
    wall_s: float
    demoted: bool
    peak_pids: int
    peak_mem_mib: float
    failed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "task_group": self.task_group,
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "command": self.command[:180],
            "lane": self.lane,
            "predicted_heavy": self.predicted_heavy,
            "scaling_class": self.scaling_class,
            "prediction_source": self.prediction_source,
            "aligned_parallelism": self.aligned_parallelism,
            "predict_us": round(self.predict_us, 2),
            "hook_overhead_ms": round(self.hook_overhead_ms, 3),
            "queue_wait_ms": round(self.queue_wait_ms, 3),
            "exec_s": round(self.exec_s, 4),
            "wall_s": round(self.wall_s, 4),
            "demoted": self.demoted,
            "peak_pids": self.peak_pids,
            "peak_mem_mib": round(self.peak_mem_mib, 2),
            "failed": self.failed,
        }


@dataclass
class SessionSpec:
    session_id: str
    agent_id: str
    task_group: str
    turns: list[list[tuple[float, bytes]]]
    delay_scale: float = 1.0
    turn_idx: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    extra_requests: int = 0


def build_recorded_turns(source_dir: Path, workspace: Path, delay_scale: float = 1.0) -> list[list[tuple[float, bytes]]]:
    """Load real recorded `/anthropic/v1/messages` SSE turns from a 537-corpus task directory."""
    original_ws = source_dir.resolve(strict=True) / "workspace"
    workspace = workspace.resolve()
    folders = sorted((source_dir / "requests").glob("[0-9][0-9][0-9][0-9]"))
    turns: list[list[tuple[float, bytes]]] = []
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        req_path = str(meta.get("path", "")).split("?")[0]
        if req_path != "/anthropic/v1/messages":
            continue
        frames = trace_replay.response_frames(folder, original_ws, workspace)
        scaled = [(max(0.0, d * delay_scale), raw) for d, raw in frames]
        turns.append(scaled)
    if not turns:
        raise ValueError(f"No /anthropic/v1/messages turns found in {source_dir}")
    return turns


def build_scripted_turns(
    tool_turns: list[tuple[float, list[tuple[str, dict[str, Any]]]]],
    final_delay_s: float = 0.05,
    final_text: str = "Completed all requested checks.",
    model: str = "deepseek-flash[1m]",
    id_prefix: str = "s",
) -> list[list[tuple[float, bytes]]]:
    """Synthesize valid Anthropic SSE turns driving real Claude Code CLI tool executions."""
    turns: list[list[tuple[float, bytes]]] = []
    call_seq = 0
    for t_idx, (delay_s, calls) in enumerate(tool_turns, start=1):
        frames: list[tuple[float, bytes]] = []
        base_d = max(0.0, float(delay_s))
        frames.append((
            base_d,
            _sse("message_start", {
                "type": "message_start",
                "message": {
                    "id": f"msg_{id_prefix}_{t_idx}",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 120 * t_idx, "output_tokens": 1},
                },
            }),
        ))
        for b_idx, (tool_name, tool_input) in enumerate(calls):
            call_seq += 1
            cid = f"toolu_{id_prefix}_{t_idx:02d}_{call_seq:03d}"
            frames.append((base_d, _sse("content_block_start", {
                "type": "content_block_start",
                "index": b_idx,
                "content_block": {"type": "tool_use", "id": cid, "name": tool_name, "input": {}},
            })))
            frames.append((base_d, _sse("content_block_delta", {
                "type": "content_block_delta",
                "index": b_idx,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool_input, ensure_ascii=False)},
            })))
            frames.append((base_d, _sse("content_block_stop", {"type": "content_block_stop", "index": b_idx})))
        frames.append((base_d, _sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 24 * max(1, len(calls))},
        })))
        frames.append((base_d, _sse("message_stop", {"type": "message_stop"})))
        turns.append(frames)

    # Final text turn
    fd = max(0.0, float(final_delay_s))
    final_frames = [
        (fd, _sse("message_start", {
            "type": "message_start",
            "message": {
                "id": f"msg_final_{len(turns) + 1}",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 200, "output_tokens": 1},
            },
        })),
        (fd, _sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})),
        (fd, _sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": final_text}})),
        (fd, _sse("content_block_stop", {"type": "content_block_stop", "index": 0})),
        (fd, _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 8}})),
        (fd, _sse("message_stop", {"type": "message_stop"})),
    ]
    turns.append(final_frames)
    return turns


def _sse(event_name: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n".encode("utf-8")


class AgentOSClaudeGateway:
    """Multi-session Claude Code HTTP Hook + Deterministic Replay Gateway wired to AgentOSRuntime."""

    def __init__(self, runtime: AgentOSRuntime, managed: bool = True) -> None:
        self.rt = runtime
        self.managed = managed
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionSpec] = {}
        self._active_calls: dict[str, dict[str, Any]] = {}
        self.call_records: list[ToolCallRecord] = []
        self.hook_errors: list[str] = []
        self._pid_dir = Path(tempfile.mkdtemp(prefix="agentos_claude_pids_"))

        gw = self

        class GatewayHandler(BaseHTTPRequestHandler):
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

            def do_POST(self) -> None:
                path_clean = self.path.split("?")[0]
                parts = [p for p in path_clean.split("/") if p]
                if len(parts) < 3 or parts[0] != "session":
                    self._send_json(404, {"error": f"bad route: {path_clean}"})
                    return
                sid = parts[1]
                sub = "/" + "/".join(parts[2:])
                n = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return

                sess = gw.get_session(sid)
                if sess is None:
                    self._send_json(404, {"error": f"unknown session {sid}"})
                    return

                if sub == "/hooks":
                    resp = gw._handle_hook(sess, payload)
                    self._send_json(200, resp)
                    return

                if sub == "/anthropic/v1/messages/count_tokens":
                    self._send_json(200, {"input_tokens": 128})
                    return

                if sub == "/anthropic/v1/messages":
                    gw._handle_messages(self, sess)
                    return

                self._send_json(404, {"error": f"unsupported subroute {sub}"})

        class _HighConcHTTPServer(ThreadingHTTPServer):
            request_queue_size = 512
            daemon_threads = True

        self._server = _HighConcHTTPServer(("127.0.0.1", 0), GatewayHandler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def register_session(self, spec: SessionSpec) -> str:
        with self._lock:
            self._sessions[spec.session_id] = spec
        return f"{self.url}/session/{spec.session_id}"

    def get_session(self, sid: str) -> SessionSpec | None:
        with self._lock:
            return self._sessions.get(sid)

    def cleanup_session(self, sid: str) -> None:
        """Defensive cleanup: ensure no gate or macro counter leaks if a session terminates early."""
        with self._lock:
            stale = [cid for cid, st in self._active_calls.items() if st["session_id"] == sid]
        for cid in stale:
            self._finalize_call(cid, failed=True)
        sess = self.get_session(sid)
        if sess is not None and self.managed:
            self.rt.exit_llm_wait(sess.agent_id)

    def close(self) -> None:
        with self._lock:
            stale_cids = list(self._active_calls.keys())
        for cid in stale_cids:
            self._finalize_call(cid, failed=True)
        self._server.shutdown()
        self._server.server_close()
        for f in self._pid_dir.glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            self._pid_dir.rmdir()
        except OSError:
            pass

    def _handle_messages(self, handler: BaseHTTPRequestHandler, sess: SessionSpec) -> None:
        with sess.lock:
            idx = sess.turn_idx
            if idx < len(sess.turns):
                frames = sess.turns[idx]
                sess.turn_idx += 1
            else:
                sess.extra_requests += 1
                # Graceful fallback end_turn if Claude asks an extra follow-up turn
                frames = build_scripted_turns([], final_delay_s=0.0, final_text="Done.")[-1]

        if self.managed:
            self.rt.enter_llm_wait(sess.agent_id, sess.task_group)
        started = time.monotonic()
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.close_connection = True
            for delay_s, raw in frames:
                wait_s = (started + delay_s) - time.monotonic()
                if wait_s > 0.001:
                    time.sleep(wait_s)
                handler.wfile.write(raw)
                handler.wfile.flush()
        except OSError:
            pass
        finally:
            if self.managed:
                self.rt.exit_llm_wait(sess.agent_id)

    def _handle_hook(self, sess: SessionSpec, payload: dict[str, Any]) -> dict[str, Any]:
        ev = str(payload.get("hook_event_name", ""))
        tool_name = str(payload.get("tool_name", ""))
        call_id = str(payload.get("tool_use_id", ""))
        call_key = f"{sess.session_id}:{call_id}"
        tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}

        if ev == "PreToolUse":
            t_hook_start = time.monotonic()
            cmd = str(tool_input.get("command", "")) if tool_name == "Bash" else ""
            cwd = Path(str(payload.get("cwd", ".")))

            if not self.managed or tool_name != "Bash":
                with self._lock:
                    self._active_calls[call_key] = {
                        "session_id": sess.session_id,
                        "agent_id": sess.agent_id,
                        "task_group": sess.task_group,
                        "call_id": call_id,
                        "tool_name": tool_name,
                        "command": cmd,
                        "req": None,
                        "pred": None,
                        "lane": "unmanaged" if not self.managed else "builtin",
                        "pred_heavy": False,
                        "scaling_class": "light",
                        "pred_source": "unmanaged" if not self.managed else "builtin",
                        "aligned_p": None,
                        "predict_us": 0.0,
                        "hook_overhead_ms": (time.monotonic() - t_hook_start) * 1000.0,
                        "queue_wait_ms": 0.0,
                        "t_arrive": t_hook_start,
                        "t_admit": time.monotonic(),
                        "held_tokens": 0,
                        "macro_kind": None,
                        "pidfile": None,
                    }
                return {}

            req = ToolRequest(
                call_id=call_id,
                agent_id=sess.agent_id,
                task_group=sess.task_group,
                tool_name="Bash",
                command=cmd,
                cwd=cwd,
            )
            pred = self.rt.predictor.predict(req)
            t_after_pred = time.monotonic()

            lane_name, target_cg, aligned_p, held_tokens, allow_demote = self.rt.acquire_lane(
                req, pred.is_heavy, pred.scaling_class, est_exec_s=pred.estimated_exec_s
            )
            t_admit = time.monotonic()
            queue_wait_ms = max(0.0, (t_admit - t_after_pred) * 1000.0)

            macro_kind: str | None = None
            if is_lc_group(sess.task_group):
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

            safe_cid = "".join(c if c.isalnum() or c in "_-" else "_" for c in call_key)[:56]
            cpufile: Path = self._pid_dir / f"{safe_cid}.cpu"
            pidfile: Path | None = None
            lines = [
                f"echo $$ > {shlex.quote(str(target_cg / 'cgroup.procs'))} 2>/dev/null || true",
                f"trap 'times > {shlex.quote(str(cpufile))} 2>/dev/null || true' EXIT",
            ]
            if allow_demote:
                pidfile = self._pid_dir / f"{safe_cid}.pid"
                lines.append(f"echo $$ > {shlex.quote(str(pidfile))}")
                self.rt.reactive.register_external_pidfile(call_key, pidfile, allow_demote=True)
            for k, v in aligned_env.items():
                lines.append(f"export {k}={shlex.quote(v)}")
            lines.append(aligned_cmd)
            inner_script = "\n".join(lines)
            wrapped_cmd = f"setsid -w bash -c {shlex.quote(inner_script)}"

            # Pure scheduling/rewrite overhead excluding concurrency queue wait
            hook_overhead_ms = max(0.0, (time.monotonic() - t_hook_start) * 1000.0 - queue_wait_ms)
            with self._lock:
                self._active_calls[call_key] = {
                    "session_id": sess.session_id,
                    "agent_id": sess.agent_id,
                    "task_group": sess.task_group,
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "command": cmd,
                    "req": req,
                    "pred": pred,
                    "lane": lane_name,
                    "pred_heavy": pred.is_heavy,
                    "scaling_class": pred.scaling_class,
                    "pred_source": pred.source,
                    "aligned_p": aligned_p,
                    "predict_us": pred.decision_us,
                    "hook_overhead_ms": hook_overhead_ms,
                    "queue_wait_ms": queue_wait_ms,
                    "t_arrive": t_hook_start,
                    "t_admit": t_admit,
                    "held_tokens": held_tokens,
                    "macro_kind": macro_kind,
                    "pidfile": pidfile,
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
            self.cleanup_session(sess.session_id)
            return {}

        return {}

    def _finalize_call(self, call_key: str, failed: bool) -> None:
        with self._lock:
            st = self._active_calls.pop(call_key, None)
        if st is None:
            return
        t_end = time.monotonic()
        exec_s = max(0.0, t_end - st["t_admit"])
        wall_s = max(0.0, t_end - st["t_arrive"])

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

        self.rt.release_lane(int(st.get("held_tokens", 0)))

        if self.managed and st["req"] is not None and st["pred"] is not None and self.rt.enable_online_calibration:
            self.rt.predictor.observe_completion(
                st["req"],
                st["pred"],
                wall_s=exec_s,
                cpu_s=(real_cpu_s if real_cpu_s is not None else exec_s),
                peak_pids=mon["peak_pids"],
                peak_mem_mib=mon["peak_mem_mib"],
                demoted=mon["demoted"],
            )

        rec = ToolCallRecord(
            session_id=st["session_id"],
            agent_id=st["agent_id"],
            task_group=st["task_group"],
            call_id=st["call_id"],
            tool_name=st["tool_name"],
            command=st["command"],
            lane=st["lane"],
            predicted_heavy=st["pred_heavy"],
            scaling_class=st["scaling_class"],
            prediction_source=st["pred_source"],
            aligned_parallelism=st["aligned_p"],
            predict_us=st["predict_us"],
            hook_overhead_ms=st["hook_overhead_ms"],
            queue_wait_ms=st["queue_wait_ms"],
            exec_s=exec_s,
            wall_s=wall_s,
            demoted=bool(mon["demoted"]),
            peak_pids=int(mon["peak_pids"]),
            peak_mem_mib=float(mon["peak_mem_mib"]),
            failed=failed,
        )
        with self._lock:
            self.call_records.append(rec)
