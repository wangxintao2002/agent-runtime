"""Compare online signature EMA and log ridge at recorded Bash hook boundaries."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import heapq
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.models import ToolRequest
from runtime.predictor import PreExecPredictor, extract_command_signature


def _events(path: Path):
    previous = -math.inf
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") != "hook":
                continue
            timestamp = float(event["monotonic_s"])
            if timestamp < previous:
                raise ValueError(f"Decreasing hook timestamp in {path}")
            previous = timestamp
            yield timestamp, path, event["payload"]


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            result[index] = (i + j - 1) / 2
        i = j
    return result


@dataclass(frozen=True)
class Sample:
    observed: float
    ema: float
    ridge: float
    ema_us: float
    ridge_us: float
    heavy_parallel: bool


def _scores(rows: list[Sample], model: str):
    actual = [row.observed for row in rows]
    predicted = [getattr(row, model) for row in rows]
    if not actual:
        return (None,) * 4
    # 5 ms is the model's measurement floor, including for zero-tick commands.
    log_mae = statistics.mean(abs(math.log(max(.005, a)) - math.log(max(.005, p)))
                              for a, p in zip(actual, predicted))
    relative = statistics.mean(abs(a - p) / max(.005, a) for a, p in zip(actual, predicted))
    rho = None
    if len(set(actual)) > 1 and len(set(predicted)) > 1:
        rho = statistics.correlation(_ranks(actual), _ranks(predicted))
    latency = sorted(getattr(row, model + "_us") for row in rows)
    return log_mae, relative, rho, latency[math.ceil(.95 * len(latency)) - 1]


def evaluate(directories: list[Path]):
    paths = set()
    for directory in directories:
        matches = []
        for root, children, files in os.walk(directory.resolve()):
            if "events.jsonl" in files:
                matches.append(Path(root) / "events.jsonl")
                children.clear()  # A recorded workspace may itself contain unrelated JSONL fixtures.
        if not matches:
            raise ValueError(f"No events.jsonl under {directory}")
        paths.update(matches)

    # A finished workspace can contain artifacts and inputs created by future calls.
    predictor = PreExecPredictor(inspect_files=False)
    ema: dict[str, dict[str, float]] = {"wall": {}, "cpu": {}}
    samples: dict[str, list[Sample]] = {"wall": [], "cpu": []}
    counts = Counter()
    pending = {}
    streams = (_events(path) for path in sorted(paths))
    for now, path, hook in heapq.merge(*streams, key=lambda event: event[0]):
        kind = hook.get("hook_event_name")
        key = (path, hook.get("session_id", ""), hook.get("tool_use_id"))
        if kind == "PreToolUse" and hook.get("tool_name") == "Bash":
            if key in pending:
                raise ValueError(f"Duplicate live tool ID {key}")
            cmd = hook["tool_input"]["command"]
            req = ToolRequest(str(key[2]), f"{path}:{key[1]}", "auto", "Bash", cmd, Path("."))
            t0 = time.perf_counter_ns()
            cls, sig = extract_command_signature("Bash", cmd)
            # Unseen signatures start from the same cold structural priors.
            if cls == "parallel_build_test":
                prior = (8., 4.)
            elif cls == "python_test_exec":
                prior = (1.5, 1.5)
            else:
                prior = (.12, .15)
            base = (ema["cpu"].get(sig, prior[0]), ema["wall"].get(sig, prior[1]))
            base_us = (time.perf_counter_ns() - t0) / 1000
            t0 = time.perf_counter_ns()
            pred = predictor.predict(req)
            ridge_us = (time.perf_counter_ns() - t0) / 1000
            pending[key] = (now, req, pred, base, base_us, ridge_us)
            counts["started"] += 1
        elif kind in ("PostToolUse", "PostToolUseFailure"):
            if key not in pending:
                if hook.get("tool_name") == "Bash":
                    counts["unmatched_post"] += 1
                continue
            start, req, pred, base, base_us, ridge_us = pending.pop(key)
            wall = hook.get("cmd_wall_s")
            if wall is None:
                wall = now - start
                counts["hook_interval_wall"] += 1
            cpu = hook.get("cpu_s")
            pids, mem = hook.get("peak_pids"), hook.get("peak_mem_mib")
            if hook.get("usage_sampled") is False:
                pids = mem = None
            heavy = (pred.cmd_class == "parallel_build_test" or (cpu or 0.) >= 1.2
                     or (cpu or 0.) >= .85 and cpu / max(.001, wall) >= 1.5
                     or (pids or 0) >= 8 or (mem or 0.) >= 512)
            for target, obs, baseline, ridge in (("wall", wall, base[1], pred.pred_wall_s),
                                                 ("cpu", cpu, base[0], pred.pred_cpu_s)):
                if obs is None:
                    counts["missing_" + target] += 1
                    continue
                samples[target].append(Sample(obs, baseline, ridge, base_us, ridge_us, heavy))
                old = ema[target].get(pred.signature, obs)
                ema[target][pred.signature] = .65 * old + .35 * obs
            predictor.observe_completion(req, pred, wall, cpu, pids, mem, bool(hook.get("demoted")),
                                         allocated_p=hook.get("aligned_parallelism"),
                                         host_contended=bool(hook.get("host_contended")))
            counts["completed"] += 1
            counts["failed"] += kind == "PostToolUseFailure"
    counts["incomplete"] = len(pending)
    return samples, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-dirs", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    try:
        samples, counts = evaluate(args.recording_dirs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Bash hook counts", dict(counts))
    print("Merged by recorded monotonic time. Filesystem features require live inputs and are disabled here.")
    print("Wall uses cmd_wall_s when recorded and otherwise the pre-to-post hook interval.")
    print("Heavy/parallel includes structural parallel commands and physically heavy observations.")
    print("Errors use a 5 ms denominator/log floor. P95 decision latency is in microseconds.")
    print(f"{'target / cohort':23} {'n':>6}  {'metric':12} {'signature EMA':>14} {'online ridge':>14}")
    for target, rows in samples.items():
        for cohort, group in (("all", rows), ("heavy/parallel", [row for row in rows if row.heavy_parallel])):
            baseline, ridge = (_scores(group, model) for model in ("ema", "ridge"))
            for metric, a, b in zip(("log-MAE", "mean rel err", "Spearman", "P95 us"), baseline, ridge):
                columns = ["n/a" if v is None else f"{v:.4f}" for v in (a, b)]
                print(f"{target + ' / ' + cohort:23} {len(group):6}  {metric:12} {columns[0]:>14} {columns[1]:>14}")


if __name__ == "__main__":
    main()
