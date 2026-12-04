"""Sub-millisecond Dual-Target Online Pre-Execution Predictor with Post-Execution Self-Calibration.

Directly motivated by Experiments 3c, 5a, 5b, and 6:
  - Target 1 (`is_heavy`): light fast-lane vs controlled heavy pool (prevents 50x HOL blocking).
  - Target 2 (`scaling_class`): `low_parallel` (cap p=1 to stop 4-5x CPU spin waste) vs
    `true_parallel` (align p=slot_cores to cut latency 12-37%, peak RAM 67-87%, peak PIDs 85-95%).

Three-layer lightweight decision hierarchy (zero heavy ML/TF-IDF, <0.2ms hot path):
  1. Cold-start command-structure prior (covers Python, Node.js, Go, C++, Rust, compression/build/search CLIs).
  2. Session causal history (adjusts borderline scripts using prior completed calls in the same agent session).
  3. Online signature self-calibration (EMA over actual cgroup cpu_s, wall_s, effective_cores, peak_pids,
     and 250ms reactive demotions -> learns unknown black-box scripts like `./run_job.sh` on the fly!).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import threading
import time
from typing import Any

from runtime.models import PredictionDecision, ToolRequest, is_lc_group


LIGHT_TOOLS = frozenset({"Read", "Edit", "Write", "Glob", "TodoWrite", "WebFetch"})

LIGHT_SHELL_PREFIXES = frozenset({
    "ls", "pwd", "cd", "echo", "cat", "head", "tail", "wc", "stat", "file",
    "find", "rg", "grep", "egrep", "fgrep", "sed", "awk", "cut", "sort", "uniq",
    "tr", "diff", "which", "whereis", "env", "printenv", "mkdir", "rm", "cp",
    "mv", "touch", "chmod", "ln", "basename", "dirname", "realpath", "true", "false",
    "git",
})

# Commands that are reliably multi-process / multi-thread true-parallel across ecosystems
TRUE_PARALLEL_RE = re.compile(
    r"\b(?:ninja|make|cmake\s+--build|cargo\s+(?:build|test|check|clippy)|"
    r"go\s+(?:test|build)|node\s+.*--test|jest|vitest|esbuild|tsc|webpack|vite|"
    r"zstd\b.*-T\d+|pigz|xz\b.*-T\d+|gcc|g\+\+|clang\+\+|rustc|pytest\b.*-n\s*(?:auto|\d+))\b"
)

# Python test/exec heavy commands (empirically low-parallel / BLAS-spin prone unless calibrated otherwise)
PY_HEAVY_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|nosetests|tox|python3?(?:\.\d+)?)\b"
)

# Lightweight python one-liners that are fast metadata checks (e.g. `python -c "import sys; print(sys.version)"`)
PY_TRIVIAL_RE = re.compile(
    r"python3?(?:\.\d+)?\s+(?:--version|-V|-c\s+['\"](?:import\s+(?:sys|os|platform|json|inspect)[^'\"]{0,90})['\"])"
)


def _split_shell_segments(raw: str) -> list[str]:
    """Split a shell command into top-level segments across `&&`, `||`, `;`, `|` (ignoring heredoc bodies)."""
    head = raw.splitlines()[0] if "<<" in raw else raw
    parts = re.split(r"\s*(?:&&|\|\||;|\||\n)\s*", head)
    return [p.strip() for p in parts if p.strip()]


def _classify_segment(seg: str) -> tuple[int, str, str]:
    """Return `(priority, cmd_class, normalized_signature)` for one shell segment."""
    try:
        tokens = shlex.split(seg)
    except ValueError:
        tokens = seg.split()

    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        idx += 1
    core = tokens[idx:] if idx < len(tokens) else tokens
    if not core:
        return 0, "empty_light", "bash:empty"

    exe = core[0].rsplit("/", 1)[-1]
    sub = core[1].rsplit("/", 1)[-1] if len(core) > 1 and not core[1].startswith("-") else ""

    if TRUE_PARALLEL_RE.search(seg):
        prio, cmd_class = 4, "parallel_build_test"
    elif PY_TRIVIAL_RE.search(seg):
        prio, cmd_class = 0, "python_trivial"
    elif PY_HEAVY_RE.search(seg):
        prio, cmd_class = 3, "python_test_exec"
    elif exe in LIGHT_SHELL_PREFIXES:
        prio, cmd_class = 0, "shell_light"
    elif exe.endswith(".sh") or core[0].startswith("./") or exe in ("bash", "sh"):
        prio, cmd_class = 2, "custom_script"
    else:
        prio, cmd_class = 1, f"other:{exe}"

    if sub:
        norm_sub = re.sub(r"\d+", "N", sub)[:48]
        sig = f"{exe}:{norm_sub}"
    else:
        sig = f"{exe}"
    return prio, cmd_class, sig


def extract_command_signature(tool_name: str, command: str) -> tuple[str, str]:
    """Return `(cmd_class, normalized_signature)` in sub-millisecond pure string ops.

    For compound shell pipelines/chains (`cmdA && cmdB | tail`), extracts the dominant
    highest-priority segment so trailing filters/checks (`| tail`, `&& ls`, `&& git diff`)
    never pollute online calibration statistics of either heavy builds or light shell tools.
    """
    if tool_name in LIGHT_TOOLS:
        return "builtin_light", f"tool:{tool_name}"
    if tool_name == "Grep":
        return "search_light", "tool:Grep"

    raw = command.strip()
    if not raw:
        return "empty_light", "bash:empty"

    segments = _split_shell_segments(raw)
    if not segments:
        return "empty_light", "bash:empty"

    best_prio = -1
    best_cls = "empty_light"
    best_sig = "bash:empty"
    for seg in segments:
        prio, cls, sig = _classify_segment(seg)
        if prio > best_prio:
            best_prio, best_cls, best_sig = prio, cls, sig
    return best_cls, best_sig


_SKIP_WS_DIRS = frozenset({"build", "target", "node_modules", ".git", "__pycache__", ".venv", "venv", "dist"})
_SCAN_WS_SUBDIRS = frozenset({"src", "include", "crates", "tests", "test", "pkg", "packages", "logs", "core", "cmd", "internal", "lib"})


def _scan_workspace_scale(cwd: Path) -> float:
    """Fast bounded 1-level filesystem scale estimate (<0.1ms, cached per workspace).

    Returns a normalized scale factor in [0.5, 2.5] around a 12-entry baseline so cold-start
    duration estimates distinguish small vs large repositories without workload labels.
    """
    try:
        s_cwd = str(cwd)
        if not s_cwd or s_cwd in ("/", "/tmp", ".") or not os.path.isdir(s_cwd):
            return 1.0
        count = 0
        subdirs: list[str] = []
        with os.scandir(s_cwd) as it:
            for ent in it:
                name = ent.name
                if name.startswith(".") or name in _SKIP_WS_DIRS:
                    continue
                if ent.is_dir(follow_symlinks=False):
                    if name in _SCAN_WS_SUBDIRS:
                        subdirs.append(ent.path)
                    else:
                        count += 1
                else:
                    count += 1
                if count >= 64:
                    break
        for sub in subdirs:
            if count >= 64:
                break
            try:
                with os.scandir(sub) as sit:
                    for ent in sit:
                        if ent.name.startswith(".") or ent.name in _SKIP_WS_DIRS:
                            continue
                        count += 1
                        if count >= 64:
                            break
            except OSError:
                continue
        if count <= 0:
            return 1.0
        return max(0.5, min(2.5, count / 12.0))
    except OSError:
        return 1.0


def _detect_build_phase(command: str, cwd: Path, prev_heavy_calls: int) -> str:
    """Purely structural build-phase classifier (`cold` vs `inc` vs `race`), zero workload hardcoding."""
    if "-race" in command or "-fsanitize" in command:
        return "race"
    try:
        s_cwd = str(cwd)
        if s_cwd and s_cwd not in ("/", "/tmp", "."):
            if (
                os.path.isdir(os.path.join(s_cwd, "target"))
                or os.path.isfile(os.path.join(s_cwd, "build", "build.ninja"))
                or os.path.isfile(os.path.join(s_cwd, "build", "Makefile"))
            ):
                return "inc"
    except OSError:
        pass
    if prev_heavy_calls >= 1:
        return "inc"
    return "cold"


@dataclass
class SignatureStats:
    """Online exponential moving statistics per normalized command signature."""

    count: int = 0
    heavy_obs: int = 0
    demotion_obs: int = 0
    ema_wall_s: float = 0.0
    ema_cpu_s: float = 0.0
    ema_eff_cores: float = 0.0  # cpu_s / wall_s
    ema_peak_pids: float = 0.0
    ema_peak_mem_mib: float = 0.0
    last_updated_s: float = 0.0

    def update(
        self,
        wall_s: float,
        cpu_s: float,
        peak_pids: int,
        peak_mem_mib: float,
        demoted: bool,
        heavy_cpu_thresh_s: float = 1.5,
        heavy_wall_thresh_s: float = 0.45,
        alpha: float = 0.35,
    ) -> None:
        eff_cores = cpu_s / max(wall_s, 0.02)
        verified_demote = demoted and (cpu_s >= 0.20 or peak_pids >= 8 or peak_mem_mib >= 512.0)
        is_heavy_obs = (
            (cpu_s >= heavy_cpu_thresh_s)
            or (wall_s >= heavy_wall_thresh_s and cpu_s >= 0.35)
            or verified_demote
        )
        if self.count == 0:
            self.ema_wall_s = wall_s
            self.ema_cpu_s = cpu_s
            self.ema_eff_cores = eff_cores
            self.ema_peak_pids = float(peak_pids)
            self.ema_peak_mem_mib = peak_mem_mib
        else:
            self.ema_wall_s = (1 - alpha) * self.ema_wall_s + alpha * wall_s
            self.ema_cpu_s = (1 - alpha) * self.ema_cpu_s + alpha * cpu_s
            self.ema_eff_cores = (1 - alpha) * self.ema_eff_cores + alpha * eff_cores
            self.ema_peak_pids = (1 - alpha) * self.ema_peak_pids + alpha * float(peak_pids)
            self.ema_peak_mem_mib = (1 - alpha) * self.ema_peak_mem_mib + alpha * peak_mem_mib
        self.count += 1
        if is_heavy_obs:
            self.heavy_obs += 1
        if verified_demote:
            self.demotion_obs += 1
        self.last_updated_s = time.monotonic()

    @property
    def heavy_rate(self) -> float:
        return (self.heavy_obs / self.count) if self.count > 0 else 0.0


@dataclass
class SessionHistory:
    """Causal per-agent session history (only completed prior tool calls; zero future leakage)."""

    total_calls: int = 0
    heavy_calls: int = 0
    recent_cpu_ema: float = 0.0
    recent_heavy_wall_ema: float = 0.0
    recent_inc_wall_ema: float = 0.0
    last_was_heavy: bool = False

    def record(self, cpu_s: float, wall_s: float, was_heavy: bool, is_inc: bool = False) -> None:
        self.total_calls += 1
        if was_heavy:
            self.heavy_calls += 1
            self.recent_heavy_wall_ema = (
                wall_s if self.recent_heavy_wall_ema == 0.0 else (0.6 * self.recent_heavy_wall_ema + 0.4 * wall_s)
            )
            if is_inc:
                self.recent_inc_wall_ema = (
                    wall_s if self.recent_inc_wall_ema == 0.0 else (0.6 * self.recent_inc_wall_ema + 0.4 * wall_s)
                )
        self.recent_cpu_ema = 0.6 * self.recent_cpu_ema + 0.4 * cpu_s
        self.last_was_heavy = was_heavy


class PreExecPredictor:
    """Thread-safe dual-target online pre-execution predictor with post-execution self-calibration."""

    def __init__(
        self,
        heavy_threshold: float = 0.50,
        calibration_min_obs: int = 1,
        true_parallel_eff_cores_thresh: float = 1.65,
        true_parallel_pids_thresh: float = 4.0,
    ) -> None:
        self.heavy_threshold = heavy_threshold
        self.calibration_min_obs = calibration_min_obs
        self.true_parallel_eff_cores_thresh = true_parallel_eff_cores_thresh
        self.true_parallel_pids_thresh = true_parallel_pids_thresh
        self._lock = threading.Lock()
        self._sig_stats: dict[str, SignatureStats] = {}
        self._dur_stats: dict[str, tuple[int, float]] = {}  # dur_key -> (count, ema_norm_wall_s)
        self._ws_scale_cache: dict[str, float] = {}
        self._sessions: dict[str, SessionHistory] = {}
        self.predict_count = 0
        self.calibration_updates = 0
        self.decision_us_samples: list[float] = []

    def _get_ws_scale(self, cwd: Path) -> float:
        key = str(cwd)
        with self._lock:
            cached = self._ws_scale_cache.get(key)
        if cached is not None:
            return cached
        val = _scan_workspace_scale(cwd)
        with self._lock:
            if len(self._ws_scale_cache) > 4096:
                self._ws_scale_cache.clear()
            self._ws_scale_cache[key] = val
        return val

    def _cold_start_prior(self, req: ToolRequest, cmd_class: str) -> tuple[float, str]:
        """Return `(prior_heavy_prob, prior_scaling_class)` strictly from pre-exec structure."""
        if is_lc_group(req.task_group):
            return 0.02, "light"
        if cmd_class in ("builtin_light", "search_light", "shell_light", "empty_light", "python_trivial"):
            return 0.03, "light"
        if cmd_class == "parallel_build_test":
            return 0.92, "true_parallel"
        if cmd_class == "python_test_exec":
            # Empirically from Exp 5a + Exp 3c: pytest/python verification is heavily skewed toward
            # heavy low-parallel calls; session/signature calibration lowers FPR on trivial scripts.
            return 0.80, "low_parallel"
        if cmd_class == "custom_script":
            # Unknown custom script starts optimistically light (fast-lane) and is safeguarded by
            # 250ms reactive demotion + immediate online self-calibration!
            return 0.25, "light"
        return 0.15, "light"

    def predict(self, req: ToolRequest) -> PredictionDecision:
        t0 = time.perf_counter()
        cmd_class, sig = extract_command_signature(req.tool_name, req.command)
        prior_p, prior_scale = self._cold_start_prior(req, cmd_class)

        with self._lock:
            sstat = self._sig_stats.get(sig)
            sess = self._sessions.get(req.agent_id)
            # Snapshot mutable fields quickly under lock
            stat_snap = (
                sstat.count,
                sstat.heavy_rate,
                sstat.demotion_obs,
                sstat.ema_eff_cores,
                sstat.ema_peak_pids,
                sstat.ema_cpu_s,
                sstat.ema_wall_s,
            ) if sstat is not None else None
            sess_snap = (
                sess.total_calls,
                sess.heavy_calls,
                sess.recent_cpu_ema,
                sess.recent_heavy_wall_ema,
                sess.recent_inc_wall_ema,
            ) if sess is not None else None

        prob = prior_p
        scaling_class = prior_scale
        source = "prior"

        # Layer 2: Session causal refinement (for ambiguous commands before signature converges)
        if sess_snap is not None and sess_snap[0] >= 2 and cmd_class in ("python_test_exec", "custom_script"):
            tot, hcnt, rec_cpu, _rec_hwall, _rec_iwall = sess_snap
            sess_heavy_ratio = hcnt / tot
            # Shrink false positives when an agent session has been purely lightweight scripts
            if cmd_class == "python_test_exec" and hcnt == 0 and tot >= 3 and rec_cpu < 0.25:
                prob = 0.35
                source = "session_causal"
            elif cmd_class == "custom_script" and sess_heavy_ratio >= 0.5 and rec_cpu >= 1.0:
                prob = max(prob, 0.55)
                source = "session_causal"

        # Layer 3: Online signature self-calibration (strongest signal once observed)
        if stat_snap is not None and stat_snap[0] >= self.calibration_min_obs:
            cnt, hrate, demotes, ema_eff, ema_pids, ema_cpu, _ema_wall = stat_snap
            # Immediate promotion if this unknown signature previously triggered a 250ms reactive demotion!
            if demotes > 0 and hrate >= 0.5:
                prob = max(0.85, 0.25 * prior_p + 0.75 * hrate)
                source = "online_calibrated"
            else:
                # Empirically verified low-CPU I/O-bound tools (e.g. HTTP/DB/RPC/CLI clients) converge on Call #2
                # even with zero task labels (`task_group="auto"`), while compute tools use smooth Bayesian shrinkage.
                k_prior = 1.0 if (demotes == 0 and hrate == 0.0 and ema_cpu < 0.25) else 2.0
                w = cnt / (cnt + k_prior)
                prob = (1.0 - w) * prob + w * hrate
                source = "online_calibrated"

            if prob >= self.heavy_threshold:
                # Calibrate scaling class online: distinguish true-parallel vs low-parallel oversubscription
                if prior_scale == "true_parallel":
                    scaling_class = "true_parallel"
                elif ema_eff >= self.true_parallel_eff_cores_thresh and ema_pids >= self.true_parallel_pids_thresh:
                    scaling_class = "true_parallel"
                elif ema_cpu >= 1.0 or demotes > 0 or prior_scale == "low_parallel":
                    scaling_class = "low_parallel"
                else:
                    scaling_class = "low_parallel"
            else:
                scaling_class = "light"

        is_heavy = prob >= self.heavy_threshold
        if not is_heavy:
            scaling_class = "light"
        elif scaling_class == "light":
            scaling_class = "low_parallel"

        # Phase-aware & workspace-scale-normalized causal execution-duration estimator (for Aging-SJF)
        dur_key = ""
        ws_scale = 1.0
        if not is_heavy:
            est_exec_s = 0.25
        else:
            ws_scale = self._get_ws_scale(req.cwd)
            prev_heavy = sess_snap[1] if sess_snap is not None else 0
            phase = _detect_build_phase(req.command, req.cwd, prev_heavy)
            dur_key = f"{sig}@{phase}"
            with self._lock:
                dur_snap = self._dur_stats.get(dur_key)

            if dur_snap is not None and dur_snap[0] >= 1 and dur_snap[1] > 0.0:
                phase_est = dur_snap[1] * ws_scale
                if phase == "inc" and sess_snap is not None and sess_snap[4] > 0.0:
                    est_exec_s = 0.6 * phase_est + 0.4 * sess_snap[4]
                elif phase != "inc" and sess_snap is not None and sess_snap[3] > 0.0:
                    est_exec_s = 0.7 * phase_est + 0.3 * sess_snap[3]
                else:
                    est_exec_s = phase_est
            else:
                # Cold-start phase prior scaled by structural workspace size (zero workload labels)
                base_prior = 1.5 if phase == "inc" else (8.0 if phase == "race" else 4.0)
                est_exec_s = base_prior * ws_scale
        est_exec_s = max(0.25, min(60.0, est_exec_s))

        decision_us = (time.perf_counter() - t0) * 1e6
        with self._lock:
            self.predict_count += 1
            if len(self.decision_us_samples) < 5000:
                self.decision_us_samples.append(decision_us)

        return PredictionDecision(
            is_heavy=is_heavy,
            heavy_prob=prob,
            scaling_class=scaling_class,
            cmd_class=cmd_class,
            signature=sig,
            source=source,
            decision_us=decision_us,
            estimated_exec_s=est_exec_s,
            dur_key=dur_key,
            ws_scale=ws_scale,
        )

    def observe_completion(
        self,
        req: ToolRequest,
        pred: PredictionDecision,
        wall_s: float,
        cpu_s: float,
        peak_pids: int,
        peak_mem_mib: float,
        demoted: bool,
    ) -> None:
        """Online post-execution self-calibration hook called after every completed tool execution."""
        if is_lc_group(req.task_group):
            return
        verified_demote = demoted and (cpu_s >= 0.20 or peak_pids >= 8 or peak_mem_mib >= 512.0)
        was_heavy = (cpu_s >= 1.5) or (wall_s >= 0.45 and cpu_s >= 0.35) or verified_demote
        is_inc = pred.dur_key.endswith("@inc")
        with self._lock:
            sstat = self._sig_stats.get(pred.signature)
            if sstat is None:
                sstat = SignatureStats()
                self._sig_stats[pred.signature] = sstat
            sstat.update(wall_s=wall_s, cpu_s=cpu_s, peak_pids=peak_pids, peak_mem_mib=peak_mem_mib, demoted=demoted)

            if pred.dur_key and wall_s > 0.0:
                norm_wall = wall_s / max(0.5, pred.ws_scale)
                prev_dur = self._dur_stats.get(pred.dur_key)
                if prev_dur is None:
                    self._dur_stats[pred.dur_key] = (1, norm_wall)
                else:
                    cnt, ema_norm = prev_dur
                    self._dur_stats[pred.dur_key] = (cnt + 1, 0.65 * ema_norm + 0.35 * norm_wall)

            sess = self._sessions.get(req.agent_id)
            if sess is None:
                sess = SessionHistory()
                self._sessions[req.agent_id] = sess
            sess.record(cpu_s=cpu_s, wall_s=wall_s, was_heavy=was_heavy, is_inc=is_inc)
            self.calibration_updates += 1

    def stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            us = sorted(self.decision_us_samples)
            p50 = us[len(us) // 2] if us else 0.0
            p95 = us[min(len(us) - 1, int(0.95 * (len(us) - 1)))] if us else 0.0
            return {
                "predict_count": self.predict_count,
                "calibration_updates": self.calibration_updates,
                "tracked_signatures": len(self._sig_stats),
                "tracked_sessions": len(self._sessions),
                "decision_p50_us": round(p50, 2),
                "decision_p95_us": round(p95, 2),
                "top_calibrated_signatures": {
                    sig: {
                        "count": st.count,
                        "heavy_rate": round(st.heavy_rate, 3),
                        "demotions": st.demotion_obs,
                        "ema_cpu_s": round(st.ema_cpu_s, 2),
                        "ema_eff_cores": round(st.ema_eff_cores, 2),
                        "ema_peak_pids": round(st.ema_peak_pids, 1),
                    }
                    for sig, st in list(self._sig_stats.items())[:25]
                },
            }
