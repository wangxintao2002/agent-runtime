"""Pure online, phase-aware regression of physical command resources."""
from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
from functools import lru_cache
from itertools import islice
import math
import os
from pathlib import Path
import re
import shlex
import stat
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


@lru_cache(maxsize=1024)
def _shell_tokens(segment: str) -> tuple[str, ...]:
    # Only syntax is cached. Every prediction measures the current files.
    if any(c in segment for c in "'\"\\"):
        try:
            return tuple(shlex.split(segment))
        except ValueError:
            pass
    return tuple(segment.split())


def _classify_segment(seg: str) -> tuple[int, str, str]:
    """Return (priority, command class, normalized signature) for one shell segment."""
    tokens = _shell_tokens(seg[:4096])
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        idx += 1
    core = tokens[idx:] if idx < len(tokens) else tokens
    if not core:
        return 0, "empty_light", "bash:empty"

    exe = core[0].rsplit("/", 1)[-1]
    sub = core[1].rsplit("/", 1)[-1] if len(core) > 1 and not core[1].startswith("-") else ""
    is_interpreter = exe.startswith("python") or exe in ("bash", "sh", "node", "perl", "ruby")
    if not sub and len(core) > 1:
        for i, tok in enumerate(core[1:], start=1):
            if is_interpreter and tok == "-m" and i + 1 < len(core):
                sub = f"m:{core[i + 1].rsplit('/', 1)[-1]}"
                break
            if is_interpreter and tok in ("-c", "-e"):
                sub = tok
                break
            if is_interpreter and tok == "-":
                sub = "stdin"
                break
            if tok in ("--test", "--build", "--check"):
                sub = tok
                break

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
    cls, sig, _ = _command_structure(tool_name, command)
    return cls, sig


def _command_structure(tool_name: str, command: str) -> tuple[str, str, str]:
    if tool_name in LIGHT_TOOLS:
        return "builtin_light", f"tool:{tool_name}", ""
    if tool_name == "Grep":
        return "search_light", "tool:Grep", ""

    raw = command.strip()
    if not raw:
        return "empty_light", "bash:empty", ""

    segments = _split_shell_segments(raw)
    if not segments:
        return "empty_light", "bash:empty", ""

    best_prio = -1
    best_cls = "empty_light"
    best_sig = "bash:empty"
    dominant = ""
    for seg in segments:
        prio, cls, sig = _classify_segment(seg)
        if prio > best_prio:
            best_prio, best_cls, best_sig, dominant = prio, cls, sig, seg
            if prio == 4:
                break
    return best_cls, best_sig, dominant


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
            for ent in islice(it, 128):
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
                    for ent in islice(sit, 128):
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


def _detect_build_phase(command: str, cwd: Path, prev_heavy_calls: int,
                        prev_same_sig_calls: int = 0, *, inspect_files: bool = True) -> str:
    if "-race" in command or "-fsanitize" in command:
        return "race"
    if prev_heavy_calls or prev_same_sig_calls:
        return "inc"
    if inspect_files and (os.path.isdir(os.path.join(cwd, "target")) or any(
        os.path.isfile(os.path.join(cwd, "build", marker))
        for marker in ("build.ninja", "Makefile", "CMakeCache.txt")
    )):
        return "inc"
    return "cold"


def _input_files(pattern: str, deadline_ns: int):
    """Expand shell path components with a bounded directory inspection budget."""
    if not any(c in pattern for c in "*?["):
        yield pattern
        return
    directory, basename = os.path.split(pattern)
    if not any(c in directory for c in "*?["):
        try:
            with os.scandir(directory or ".") as entries:
                for index, ent in enumerate(islice(entries, 128)):
                    if index and index % 8 == 0 and time.perf_counter_ns() >= deadline_ns:
                        return
                    if (not ent.name.startswith(".") or basename.startswith(".")) and fnmatch.fnmatchcase(ent.name, basename):
                        yield ent.path
        except OSError:
            pass
        return
    parts = pattern.split(os.sep)
    paths = [os.sep] if os.path.isabs(pattern) else [""]
    remaining = 128
    for part in filter(None, parts):
        if not any(c in part for c in "*?["):
            paths = [os.path.join(base, part) for base in paths]
            continue
        if not remaining:
            return
        matches = []
        for base in paths:
            try:
                with os.scandir(base or ".") as entries:
                    for ent in entries:
                        if remaining % 8 == 0 and time.perf_counter_ns() >= deadline_ns:
                            return
                        remaining -= 1
                        if (not ent.name.startswith(".") or part.startswith(".")) and fnmatch.fnmatchcase(ent.name, part):
                            matches.append(ent.path)
                        if remaining == 0 or len(matches) == 16:
                            break
            except OSError:
                pass
            if remaining == 0 or len(matches) == 16:
                break
        paths = matches
    yield from paths


def _estimate_input_bytes_log(command: str, cwd: Path) -> float:
    """Sum regular files inspected within the time, argument and stat budgets."""
    deadline = time.perf_counter_ns() + 20_000
    tokens = _shell_tokens(command[:4096])
    if not tokens or tokens[0] in ("Read", "Grep", "echo", "pwd", "cd", "true", "false"):
        return 0.0
    total = candidates = inspected = 0
    for token in tokens[1:]:
        if token.startswith(("-", ">", "<", "$")) or token in ("|", "&&", ";", "./..."):
            continue
        candidates += 1
        for name in _input_files(os.path.join(cwd, token), deadline):
            inspected += 1
            try:
                info = os.stat(name)
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
            except (OSError, ValueError):
                pass
            if inspected == 16 or (inspected > 1 and time.perf_counter_ns() >= deadline):
                return math.log1p(total / 4096.0) / 8.0
        if candidates == 3:
            break
    return math.log1p(total / 4096.0) / 8.0


class _OnlineLogRidge:
    """Diagonal Bayesian regression of a log residual around a structural prior."""

    def __init__(self, lam: float = 1.0, obs_var: float = 0.5, g_max: float = 6.0,
                 lo: float = 0.01, hi: float = 120.0, forgetting: float = 0.96, drift_err_thresh: float = 1.35):
        self.lam, self.obs_var, self.g_max = lam, obs_var, g_max
        self.lo, self.hi = lo, hi
        self.log_lo, self.log_hi = math.log(lo), math.log(hi)
        self.w: dict[str, float] = {}
        self.g: dict[str, float] = {}
        self.forgetting = forgetting
        self.drift_err_thresh = drift_err_thresh
        self.last_err: dict[str, float] = {}

    def _log_prediction(self, prior_val: float, feats: dict[str, float]) -> float:
        y = math.log(max(self.lo, min(self.hi, prior_val)))
        y += sum(self.w.get(k, 0.0) * v for k, v in feats.items())
        return max(self.log_lo, min(self.log_hi, y))

    def predict(self, prior_val: float, feats: dict[str, float]) -> tuple[float, float]:
        variance = sum(v * v / (self.lam + self.g.get(k, 0.0)) for k, v in feats.items())
        return math.exp(self._log_prediction(prior_val, feats)), variance

    def update(self, prior_val: float, feats: dict[str, float], obs_val: float, weight: float = 1.0) -> None:
        obs = math.log(max(self.lo, min(self.hi, obs_val)))
        raw_err = obs - self._log_prediction(prior_val, feats)
        err = max(-5.0, min(3.5, raw_err))
        r = self.obs_var / max(0.05, weight)
        eff_g = {}
        for k in feats:
            g_eff = self.g.get(k, 0.0) * self.forgetting
            if weight >= 0.5 and abs(raw_err) >= self.drift_err_thresh and g_eff > 1.5:
                prev_e = self.last_err.get(k, 0.0)
                if prev_e * raw_err > 0.0 and abs(prev_e) >= self.drift_err_thresh * 0.75:
                    g_eff *= 0.35
            eff_g[k] = g_eff
        denom = r + sum(v * v / (self.lam + eff_g[k]) for k, v in feats.items())
        for k, v in feats.items():
            self.w[k] = self.w.get(k, 0.0) + v * err / ((self.lam + eff_g[k]) * denom)
            self.g[k] = min(self.g_max, eff_g[k] + v * v / r)
            if weight >= 0.5:
                self.last_err[k] = raw_err


@dataclass
class SignatureStats:
    """Online exponential moving statistics per normalized command signature."""

    count: int = 0
    heavy_obs: int = 0
    demotion_obs: int = 0
    ema_cpu_s: float | None = None
    ema_eff_cores: float | None = None
    ema_peak_pids: float | None = None

    def update(self, cpu_s: float | None, eff: float | None, pids: int | None,
               verified_demote: bool, was_heavy: bool) -> None:
        def ema(previous: float | None, value: float | None) -> float | None:
            if value is None:
                return previous
            return value if previous is None else 0.65 * previous + 0.35 * value

        self.ema_cpu_s = ema(self.ema_cpu_s, cpu_s)
        self.ema_eff_cores = ema(self.ema_eff_cores, eff)
        self.ema_peak_pids = ema(self.ema_peak_pids, pids)
        self.count += 1
        self.heavy_obs += was_heavy
        self.demotion_obs += verified_demote

    @property
    def heavy_rate(self) -> float:
        return (self.heavy_obs / self.count) if self.count > 0 else 0.0


@dataclass
class SessionHistory:
    """Causal per-agent session history (only completed prior tool calls; zero future leakage)."""

    total_calls: int = 0
    heavy_calls: int = 0
    recent_cpu_ema: float = 0.0
    cpu_observations: int = 0
    signature_counts: dict[str, int] = field(default_factory=dict)

    def record(self, signature: str, cpu_s: float | None, was_heavy: bool) -> None:
        self.total_calls += 1
        self.heavy_calls += was_heavy
        self.signature_counts[signature] = self.signature_counts.get(signature, 0) + 1
        if cpu_s is not None:
            self.cpu_observations += 1
            self.recent_cpu_ema = 0.6 * self.recent_cpu_ema + 0.4 * cpu_s


class PreExecPredictor:
    """Thread-safe dual-target online pre-execution predictor with post-execution self-calibration."""

    def __init__(
        self,
        heavy_threshold: float = 0.50,
        calibration_min_obs: int = 1,
        true_parallel_eff_cores_thresh: float = 1.65,
        true_parallel_pids_thresh: float = 4.0,
        *, inspect_files: bool = True,
    ) -> None:
        self.heavy_threshold = heavy_threshold
        self.calibration_min_obs = calibration_min_obs
        self.true_parallel_eff_cores_thresh = true_parallel_eff_cores_thresh
        self.true_parallel_pids_thresh = true_parallel_pids_thresh
        self._lock = threading.Lock()
        self._sig_stats: dict[str, SignatureStats] = {}
        self.inspect_files = inspect_files
        self._phase_obs: dict[str, SignatureStats] = {}
        self.m_cpu = _OnlineLogRidge(lo=0.005)
        self.m_wall = _OnlineLogRidge(lo=0.005)
        self.m_eff = _OnlineLogRidge(lo=0.2, hi=16.0)
        self.m_mem = _OnlineLogRidge(lo=8.0, hi=32768.0)
        self.m_pids = _OnlineLogRidge(lo=1.0, hi=256.0)
        self._models = (self.m_cpu, self.m_wall, self.m_eff, self.m_mem, self.m_pids)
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

    def predict(self, req: ToolRequest) -> PredictionDecision:
        t0 = time.perf_counter()
        cls, sig, segment = _command_structure(req.tool_name, req.command)
        exe = sig.partition(":")[0]
        parallel_prior = cls == "parallel_build_test"
        # A thread-count flag on a stream transform describes input work, not a build cache.
        stream_parallel = re.search(r"(?:^|\s)-T\d+(?:\s|$)", req.command) if parallel_prior else False
        needs_fs_phase = ((parallel_prior and not stream_parallel)
                          or (cls == "python_test_exec" and not exe.startswith("python")))
        source = "prior"
        with self._lock:
            sess = self._sessions.get(req.agent_id)
            prev_heavy = sess.heavy_calls if sess else 0
            prev_same = sess.signature_counts.get(sig, 0) if sess else 0
            light_session = bool(sess and sess.cpu_observations >= 3 and not prev_heavy and sess.recent_cpu_ema < 0.25)
            heavy_session = bool(sess and sess.total_calls >= 2 and prev_heavy >= sess.total_calls / 2
                                 and sess.recent_cpu_ema >= 1.0)

        phase = (_detect_build_phase(req.command, req.cwd, prev_heavy, prev_same, inspect_files=self.inspect_files)
                 if needs_fs_phase else "cold")
        ws = self._get_ws_scale(req.cwd) if self.inspect_files and needs_fs_phase and phase != "inc" else 1.0
        key = f"{sig}@{phase}"
        feats = {f"p:{key}": 1.0, f"s:{sig}": 0.10 if parallel_prior and phase == "inc" else 0.35}
        # Generic interpreters run wildly unrelated scripts/modules; don't couple them via shared e:{exe}.
        if not (exe.startswith("python") or exe in ("bash", "sh", "node")):
            feats[f"e:{exe}"] = 0.25
        for flag in ("--test", "--workspace", "--release", "-race"):
            if flag in req.command:
                feats[f"f:{flag}"] = 0.25
        for token, flag in (("./...", "all_pkgs"), ("*", "glob")):
            if token in req.command:
                feats[f"f:{flag}"] = 0.25
        if not parallel_prior and "|" in req.command:
            feats["f:pipe"] = 0.25
        if ws != 1.0:
            feats[f"ws:{sig}"] = math.log(ws)
        if self.inspect_files and (cls not in ("builtin_light", "search_light", "empty_light", "python_trivial", "shell_light")
                                   or exe in ("rg", "grep", "awk", "sed", "sort", "wc", "cat")):
            size = _estimate_input_bytes_log(segment, req.cwd)
            if size:
                feats[f"in:{exe}"] = size

        if parallel_prior:
            if stream_parallel:
                wall_prior = 1.0
                priors = (1.8, wall_prior, 2.0, 64.0, 2.0)
            else:
                wall_prior = {"cold": 4.0, "race": 8.0, "inc": 0.75}[phase] * ws
                priors = (2 * wall_prior, wall_prior, 2.0, 128.0, 4.0)
        elif cls == "python_test_exec" and not (
            light_session and not re.search(r"\b(?:unittest|pytest|py\.test|nosetests|tox)\b", segment)
        ):
            priors = (1.5 * ws, 1.5 * ws, 1.0, 64.0, 2.0)
        elif cls == "custom_script" and heavy_session:
            priors = (1.2, 1.2, 1.0, 32.0, 2.0)
            source = "session_causal"
        else:
            priors = (0.12, 0.15, 0.8, 24.0, 1.0)
            if cls == "python_test_exec" and light_session:
                source = "session_causal"

        with self._lock:
            (cpu, variance), (wall, _), (eff, _), (mem, _), (pids, _) = (
                model.predict(prior, feats) for model, prior in zip(self._models, priors))
            stats = self._phase_obs.get(key)
            if stats and stats.count >= self.calibration_min_obs:
                source = "online_calibrated"
            promoted = bool(stats and stats.demotion_obs and stats.heavy_rate >= 0.5)

        pipe_stages = req.command.count("|")
        parallel = (parallel_prior or eff >= self.true_parallel_eff_cores_thresh
                    or (eff >= 1.5 and pids >= self.true_parallel_pids_thresh)
                    or (cpu >= 0.85 and pids >= 4.5 + pipe_stages))
        parallel_cpu = 0.0
        if eff > 1.05 and cpu > wall:
            parallel_cpu = min(cpu, (cpu - wall) / (1 - 1 / max(2.0, eff)))
        if parallel_prior and cpu >= 0.90 and parallel_cpu < 0.5 * cpu:
            parallel_cpu = min(cpu, max(parallel_cpu, cpu * (1 - 1 / max(1.8, eff)) / 0.5))
        serial = cpu - parallel_cpu
        work = min(wall, serial + parallel_cpu / 2, cpu / 2) if parallel else wall
        pressure = max(cpu / 0.90, eff / self.true_parallel_eff_cores_thresh, mem / 512, pids / 8)
        prob = pressure / (1 + pressure)
        if promoted:
            prob = max(prob, 0.85)
        if is_lc_group(req.task_group):
            tier, scaling, prob = "lc", "light", 0.02
        elif prob < self.heavy_threshold:
            tier, scaling = "light", "light"
        elif parallel:
            burst = (
                (source != "prior" or phase == "inc")
                and cpu < 2.5
                and work < 1.5
                and mem < 512
                and (parallel_prior or pids < 4.5)
            )
            tier, scaling = ("aligned_burst" if burst else "heavy_parallel"), "true_parallel"
        else:
            tier, scaling = "heavy_serial", "low_parallel"

        decision_us = (time.perf_counter() - t0) * 1e6
        with self._lock:
            self.predict_count += 1
            if len(self.decision_us_samples) < 5000:
                self.decision_us_samples.append(decision_us)
        return PredictionDecision(is_heavy=scaling != "light", heavy_prob=prob, scaling_class=scaling,
                                  cmd_class=cls, signature=sig, source=source, decision_us=decision_us,
                                  estimated_exec_s=work, dur_key=key, ws_scale=ws, pred_cpu_s=cpu,
                                  pred_wall_s=wall, pred_serial_s=serial, pred_parallel_cpu_s=parallel_cpu,
                                  pred_eff_cores=eff, pred_mem_mib=mem, pred_pids=pids, uncertainty=variance,
                                  tier=tier, _features=tuple(feats.items()), _priors=priors)

    def observe_completion(self, req: ToolRequest, pred: PredictionDecision, wall_s: float | None,
                           cpu_s: float | None, peak_pids: int | None, peak_mem_mib: float | None,
                           demoted: bool, allocated_p: int | None = None, host_contended: bool = False) -> None:
        """Update only observed targets, using the features and priors at admission."""
        if not pred._features:  # Decisions constructed by older callers.
            pred = self.predict(req)
        feats = dict(pred._features)
        cpu, mem, pids = cpu_s or 0., peak_mem_mib or 0., peak_pids or 0
        eff = (max(0.2, min(16.0, cpu / max(wall_s, 1e-3)))
               if cpu_s is not None and wall_s is not None else None)
        verified = demoted and (cpu >= 0.25 or pids >= 8 or mem >= 512)
        heavy = cpu >= 1.2 or ((eff or 0) >= 1.5 and cpu >= 0.85) or pids >= 8 or mem >= 512 or verified
        wall_weight = 0.15 if host_contended and (wall_s or 0) > pred.estimated_exec_s * 1.25 else 1.0
        eff_censored = host_contended and cpu >= 0.85 and eff is not None and eff < pred.pred_eff_cores
        observations = (cpu_s, wall_s, None if eff_censored else eff, peak_mem_mib, peak_pids)
        with self._lock:
            for model, prior, obs, weight in zip(self._models, pred._priors, observations, (1., wall_weight, 1., 1., 1.)):
                if obs is not None:
                    model.update(prior, feats, obs, weight)
            for table, key in ((self._phase_obs, pred.dur_key), (self._sig_stats, pred.signature)):
                stats = table.setdefault(key, SignatureStats())
                stats.update(cpu_s, eff, peak_pids, verified, heavy)
            sess = self._sessions.setdefault(req.agent_id, SessionHistory())
            sess.record(pred.signature, cpu_s, heavy)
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
                        "ema_cpu_s": round(st.ema_cpu_s, 2) if st.ema_cpu_s is not None else None,
                        "ema_eff_cores": round(st.ema_eff_cores, 2) if st.ema_eff_cores is not None else None,
                        "ema_peak_pids": round(st.ema_peak_pids, 1) if st.ema_peak_pids is not None else None,
                    }
                    for sig, st in list(self._sig_stats.items())[:25]
                },
            }
