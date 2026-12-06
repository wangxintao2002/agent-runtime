"""Core immutable data structures for the AgentOS two-tier prediction-guided runtime."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import re
import shlex
from typing import Any


# Standard cloud-native QoS classes (zero benchmark coupling):
#   - "auto" (default): zero-label automatic pre-exec classification + online CPU-time self-calibration
#   - "lc" / "interactive" / "online": explicit Latency-Critical QoS for co-located interactive services
#     ("qa" retained strictly as a deprecated backward-compatibility alias for older harness scripts)
LC_QOS_CLASSES = frozenset({"lc", "interactive", "online", "qa"})
_TIMES_TOKEN_RE = re.compile(r"(\d+)m(\d+(?:\.\d+)?)s")


def is_lc_group(task_group: str | None) -> bool:
    """Return True if caller explicitly opted into Latency-Critical (LC) QoS."""
    return bool(task_group) and task_group.strip().lower() in LC_QOS_CLASSES


def parse_posix_times_file(path: Path) -> float | None:
    """Parse bash builtin `times` output into total user+sys CPU seconds (0-fork exact CPU telemetry)."""
    try:
        txt = path.read_text(encoding="utf-8")
    except OSError:
        return None
    matches = _TIMES_TOKEN_RE.findall(txt)
    if not matches:
        return None
    return sum(int(m) * 60.0 + float(s) for m, s in matches)


def command_metrics_script(command: str, path: Path) -> str:
    """Run a Bash command and record its wall and user+system CPU seconds."""
    dest = shlex.quote(str(path.absolute()))
    start = shlex.quote(str(path.absolute()) + ".start")
    trap = '{ echo "$_aos_t0 $EPOCHREALTIME"; times; } > ' + dest + ' 2>/dev/null || true'
    # Isolate user EXIT traps, exec, and shell option changes from the observer.
    return (f"times > {start}\n_aos_t0=$EPOCHREALTIME\ntrap {shlex.quote(trap)} EXIT\n"
            f"(\n:\n{command}\n)")


def parse_cmd_metrics_file(path: Path) -> tuple[float | None, float | None]:
    """Return (command wall seconds, baseline-subtracted CPU seconds), preserving gaps."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, None
    wall = cpu = None
    try:
        begin, end = map(float, lines[0].split())
        if math.isfinite(end - begin) and end >= begin:
            wall = end - begin
    except (ValueError, IndexError):
        pass
    times = _TIMES_TOKEN_RE.findall(" ".join(lines[1:]))
    try:
        start = _TIMES_TOKEN_RE.findall(Path(str(path) + ".start").read_text(encoding="utf-8"))
    except OSError:
        start = []
    if len(times) == len(start) == 4:
        cpu = max(0.0, sum((int(m) - int(m0)) * 60 + float(s) - float(s0)
                           for (m, s), (m0, s0) in zip(times, start)))
    return wall, cpu


@dataclass(frozen=True)
class ToolRequest:
    """Incoming tool execution request intercepted before process launch."""

    call_id: str
    agent_id: str
    task_group: str  # "auto" (default, zero-label), "lc" (explicit interactive QoS), or arbitrary label
    tool_name: str  # e.g. "Bash", "Grep", "Read"
    command: str  # Shell command string (or tool summary for non-Bash)
    cwd: Path
    argv: tuple[str, ...] | None = None  # Explicit argv; if None, executed via /bin/bash -c command
    env: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 120.0
    expected_failed: bool = False


@dataclass(frozen=True)
class PredictionDecision:
    """Sub-millisecond pre-execution dual-target prediction result."""

    is_heavy: bool
    heavy_prob: float
    scaling_class: str  # "light", "low_parallel", "true_parallel"
    cmd_class: str
    signature: str
    source: str  # "prior", "session_causal", "online_calibrated"
    decision_us: float  # Hot-path latency in microseconds
    estimated_exec_s: float = 2.0  # Online causal estimate of pure execution duration (for Aging-SJF)
    dur_key: str = ""  # Phase-aware duration calibration key (e.g. "ninja@cold" vs "ninja@inc")
    ws_scale: float = 1.0  # Cached structural workspace scale factor for cross-repo duration estimation

    pred_cpu_s: float = 0.0
    pred_serial_s: float = 0.0
    pred_parallel_cpu_s: float = 0.0
    pred_eff_cores: float = 1.0
    pred_mem_mib: float = 0.0
    pred_pids: float = 1.0
    uncertainty: float = 1.0
    tier: str = "light"
    pred_wall_s: float = 0.0
    # Preserve pre-execution features even if the command changes its input files.
    _features: tuple[tuple[str, float], ...] = field(default=(), repr=False, compare=False)
    _priors: tuple[float, ...] = field(default=(), repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        public = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        public.update(heavy_prob=round(self.heavy_prob, 4), decision_us=round(self.decision_us, 2))
        return public


@dataclass(frozen=True)
class ToolExecutionResult:
    """Full accounting record returned after cgroup-supervised tool completion."""

    call_id: str
    agent_id: str
    task_group: str
    prediction: PredictionDecision
    lane: str  # "qa", "fast", "heavy_s0", ...
    aligned_parallelism: int | None
    wait_s: float
    exec_s: float
    total_s: float
    cpu_s: float | None
    peak_mem_mib: float
    peak_pids: int
    demoted: bool
    returncode: int
    timed_out: bool
    ok: bool
    error: str | None = None
    cmd_wall_s: float | None = None
    usage_sampled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "task_group": self.task_group,
            "lane": self.lane,
            "aligned_parallelism": self.aligned_parallelism,
            "prediction": self.prediction.to_dict(),
            "wait_s": round(self.wait_s, 5),
            "exec_s": round(self.exec_s, 5),
            "total_s": round(self.total_s, 5),
            "cpu_s": round(self.cpu_s, 5) if self.cpu_s is not None else None,
            "cmd_wall_s": self.cmd_wall_s,
            "usage_sampled": self.usage_sampled,
            "peak_mem_mib": round(self.peak_mem_mib, 2),
            "peak_pids": self.peak_pids,
            "demoted": self.demoted,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "ok": self.ok,
            "error": self.error,
        }
