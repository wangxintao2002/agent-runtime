"""Core immutable data structures for the AgentOS two-tier prediction-guided runtime."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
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
    cpu_s: float
    peak_mem_mib: float
    peak_pids: int
    demoted: bool
    returncode: int
    timed_out: bool
    ok: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "task_group": self.task_group,
            "lane": self.lane,
            "aligned_parallelism": self.aligned_parallelism,
            "prediction": {
                "is_heavy": self.prediction.is_heavy,
                "heavy_prob": round(self.prediction.heavy_prob, 4),
                "scaling_class": self.prediction.scaling_class,
                "cmd_class": self.prediction.cmd_class,
                "signature": self.prediction.signature,
                "source": self.prediction.source,
                "decision_us": round(self.prediction.decision_us, 2),
            },
            "wait_s": round(self.wait_s, 5),
            "exec_s": round(self.exec_s, 5),
            "total_s": round(self.total_s, 5),
            "cpu_s": round(self.cpu_s, 5),
            "peak_mem_mib": round(self.peak_mem_mib, 2),
            "peak_pids": self.peak_pids,
            "demoted": self.demoted,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "ok": self.ok,
            "error": self.error,
        }
