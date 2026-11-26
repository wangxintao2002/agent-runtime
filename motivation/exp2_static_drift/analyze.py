#!/usr/bin/env python3
"""Independent audit and drift-penalty analysis for Experiment 2 sweep results."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Any

from cgroup_pool import FAMILIES
from run_sweep import POLICY_CATALOG, REGIME_CATALOG


def agg_vals(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "std": None}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
        "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
    }


def compute_drift_and_penalties(
    cells: dict[str, dict[str, Any]],
    regimes: list[str],
    static_policies: list[str],
    metric_key: str,
) -> dict[str, Any]:
    """Identify best static partition per regime and cross-regime misconfiguration penalties."""
    best_per_regime: dict[str, dict[str, Any]] = {}
    for r in regimes:
        candidates = []
        for pol in static_policies:
            cell = cells.get(r, {}).get(pol)
            if cell and cell["overall"][metric_key]["mean"] is not None:
                candidates.append((cell["overall"][metric_key]["mean"], pol))
        if candidates:
            candidates.sort()
            best_val, best_pol = candidates[0]
            best_per_regime[r] = {"policy": best_pol, "value": best_val}

    penalties: list[dict[str, Any]] = []
    for src_r, info in best_per_regime.items():
        pol = info["policy"]
        for dst_r in regimes:
            if dst_r == src_r or dst_r not in best_per_regime:
                continue
            dst_best = best_per_regime[dst_r]
            dst_cell = cells[dst_r][pol]
            applied_val = dst_cell["overall"][metric_key]["mean"]
            opt_val = dst_best["value"]
            if applied_val is None or opt_val is None or opt_val <= 0:
                continue
            penalty_pct = 100.0 * (applied_val - opt_val) / opt_val
            # Also check worst-hit family tool time degradation
            fam_penalties = {}
            opt_cell = cells[dst_r][dst_best["policy"]]
            for fam in FAMILIES:
                a_f = dst_cell["by_family"].get(fam, {}).get("mean_tool_total_s", {}).get("mean")
                o_f = opt_cell["by_family"].get(fam, {}).get("mean_tool_total_s", {}).get("mean")
                if a_f is not None and o_f is not None and o_f > 0:
                    fam_penalties[fam] = 100.0 * (a_f - o_f) / o_f
            penalties.append({
                "source_regime": src_r,
                "source_best_policy": pol,
                "target_regime": dst_r,
                "target_best_policy": dst_best["policy"],
                "applied_value": applied_val,
                "target_opt_value": opt_val,
                "penalty_pct": penalty_pct,
                "family_tool_penalties_pct": fam_penalties,
            })

    distinct_winners = sorted({v["policy"] for v in best_per_regime.values()})
    return {
        "metric": metric_key,
        "best_per_regime": best_per_regime,
        "distinct_winning_policies": distinct_winners,
        "drift_observed": len(distinct_winners) > 1,
        "cross_regime_penalties": penalties,
        "max_penalty_pct": max((p["penalty_pct"] for p in penalties), default=0.0),
    }


def analyze_sweep(sweep_dir: Path) -> dict[str, Any]:
    plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
    results = [
        json.loads(line)
        for line in (sweep_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    regimes = list(plan["regimes"].keys())
    policies = list(plan["policies"].keys())
    static_policies = [p for p in policies if plan["policies"][p]["kind"] == "static_partition"]

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        grouped[(r["regime"], r["policy"])].append(r)

    cells: dict[str, dict[str, Any]] = {r: {} for r in regimes}
    for r in regimes:
        for pol in policies:
            rows = grouped.get((r, pol), [])
            valid_rows = [x for x in rows if x["valid"]]
            # Aggregate over valid repeats; keep invalid counts explicitly visible
            ov_keys = (
                "mean_response_s",
                "p50_response_s",
                "p95_response_s",
                "mean_tool_total_s",
                "p50_tool_total_s",
                "p95_tool_total_s",
                "mean_tool_queue_s",
                "mean_tool_exec_s",
            )
            overall = {k: agg_vals([x["overall"][k] for x in valid_rows if x["overall"][k] is not None]) for k in ov_keys}
            by_fam: dict[str, Any] = {}
            for fam in FAMILIES:
                f_keys = (
                    "mean_response_s",
                    "p95_response_s",
                    "mean_tool_total_s",
                    "p95_tool_total_s",
                    "mean_tool_queue_s",
                    "mean_tool_exec_s",
                )
                by_fam[fam] = {
                    k: agg_vals([
                        x["by_family"][fam][k]
                        for x in valid_rows
                        if fam in x["by_family"] and x["by_family"][fam][k] is not None
                    ])
                    for k in f_keys
                }
            cg_root_cores = agg_vals([x["cgroup"]["root"]["mean_cores"] for x in valid_rows])
            cg_groups = {
                fam: {
                    "mean_cores": agg_vals([x["cgroup"]["groups"][fam]["mean_cores"] for x in valid_rows]),
                    "cpu_psi_some_frac": agg_vals([x["cgroup"]["groups"][fam]["cpu_psi_some_frac"] for x in valid_rows]),
                }
                for fam in FAMILIES
            }
            ret_p50 = agg_vals([
                x["retrieval_service"]["p50_latency_s"]
                for x in valid_rows
                if x["retrieval_service"]["p50_latency_s"] is not None
            ])
            ret_p95 = agg_vals([
                x["retrieval_service"]["p95_latency_s"]
                for x in valid_rows
                if x["retrieval_service"]["p95_latency_s"] is not None
            ])
            smt_busy = agg_vals([
                x["cgroup"]["smt_sibling_busy_mean"]
                for x in valid_rows
                if x["cgroup"]["smt_sibling_busy_mean"] is not None
            ])
            cells[r][pol] = {
                "total_repeats": len(rows),
                "valid_repeats": len(valid_rows),
                "invalid_repeats": len(rows) - len(valid_rows),
                "makespan_s": agg_vals([x["makespan_s"] for x in valid_rows]),
                "overall": overall,
                "by_family": by_fam,
                "root_mean_cores": cg_root_cores,
                "cgroup_groups": cg_groups,
                "retrieval_p50_s": ret_p50,
                "retrieval_p95_s": ret_p95,
                "smt_sibling_busy_mean": smt_busy,
            }

    drift_tool = compute_drift_and_penalties(cells, regimes, static_policies, "mean_tool_total_s")
    drift_resp = compute_drift_and_penalties(cells, regimes, static_policies, "mean_response_s")
    drift_p95_tool = compute_drift_and_penalties(cells, regimes, static_policies, "p95_tool_total_s")

    summary = {
        "sweep_dir": str(sweep_dir),
        "cpus": plan["cpus"],
        "delay_scale": plan["args"]["delay_scale"],
        "arrival_span_s": plan["args"]["arrival_span_s"],
        "planned_trials": len(plan["trials"]),
        "completed_trials": len(results),
        "valid_trials": sum(1 for r in results if r["valid"]),
        "invalid_trials": sum(1 for r in results if not r["valid"]),
        "regimes": regimes,
        "policies": policies,
        "static_policies": static_policies,
        "cells": cells,
        "drift_analysis": {
            "mean_tool_total_s": drift_tool,
            "mean_response_s": drift_resp,
            "p95_tool_total_s": drift_p95_tool,
        },
    }
    return summary


def fmt(v: float | None, d: int = 2) -> str:
    return "N/A" if v is None else f"{v:.{d}f}"


def write_report(summary: dict[str, Any], out_path: Path) -> None:
    ncores = len(summary["cpus"])
    lines: list[str] = []
    lines.append(f"# 实验 2：{ncores} 核受限异构混跑与最优静态分配漂移报告")
    lines.append("")
    lines.append(
        f"- 硬件边界：cgroup v2 `cpuset` 绑定 Socket 1 的 **{ncores} 个独立物理核**（`CPUs {summary['cpus'][0]}-{summary['cpus'][-1]}`，NUMA 1，无 swap）；"
        f"`delay_scale = {summary['delay_scale']}`，到达窗口 `{summary['arrival_span_s']}s`"
    )
    lines.append(
        f"- 试次审计：计划 **{summary['planned_trials']}** 次，完成 **{summary['completed_trials']}** 次，"
        f"全部校验有效 **{summary['valid_trials']}** 次（异常/失效 {summary['invalid_trials']} 次）"
    )
    lines.append("")

    for r in summary["regimes"]:
        rlabel = REGIME_CATALOG[r]["label"]
        lines.append(f"## 场景 `{r}`：{rlabel}")
        lines.append("")
        lines.append(
            "| 策略 | 有效重复 | 整体端到端均值 (s) | 整体端到端 P95 (s) | 整体本地工具均值 (s) | 整体工具 P95 (s) | "
            "QA 工具均值 (s) | BCB 工具均值 (s) | SWE 工具均值 (s) | 检索 P95 (s) | 总均耗核 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pol in summary["policies"]:
            c = summary["cells"][r][pol]
            ov = c["overall"]
            bf = c["by_family"]
            plabel = POLICY_CATALOG[pol]["label"]
            lines.append(
                f"| `{pol}` ({plabel}) | {c['valid_repeats']}/{c['total_repeats']} | "
                f"{fmt(ov['mean_response_s']['mean'])} | {fmt(ov['p95_response_s']['mean'])} | "
                f"**{fmt(ov['mean_tool_total_s']['mean'])}** | {fmt(ov['p95_tool_total_s']['mean'])} | "
                f"{fmt(bf['qa']['mean_tool_total_s']['mean'])} | {fmt(bf['bcb']['mean_tool_total_s']['mean'])} | "
                f"{fmt(bf['swe']['mean_tool_total_s']['mean'])} | {fmt(c['retrieval_p95_s']['mean'])} | "
                f"{fmt(c['root_mean_cores']['mean'], 1)} |"
            )
        lines.append("")

    lines.append("## 最优静态分配漂移与跨场景错配损失")
    lines.append("")
    for metric_name, label in [
        ("mean_tool_total_s", "整体本地工具耗时均值"),
        ("p95_tool_total_s", "整体本地工具耗时 P95"),
        ("mean_response_s", "整体端到端响应均值"),
    ]:
        da = summary["drift_analysis"][metric_name]
        lines.append(f"### 按「{label}」评估（是否发生最优配比漂移：`{da['drift_observed']}`）")
        lines.append("")
        for r, info in da["best_per_regime"].items():
            lines.append(f"- 场景 `{r}` 最优静态分配：**`{info['policy']}`**（{fmt(info['value'])} s）")
        lines.append("")
        if da["cross_regime_penalties"]:
            lines.append("| 原场景最优策略 | 套用到目标场景 | 目标场景自身最优 | 错配后指标 (s) | 目标最优 (s) | 整体恶化幅度 | 各家族工具耗时恶化 (QA / BCB / SWE) |")
            lines.append("|---|---|---|---:|---:|---:|---|")
            for p in da["cross_regime_penalties"]:
                fp = p["family_tool_penalties_pct"]
                fstr = " / ".join(f"{fam}:{fp[fam]:+.1f}%" for fam in FAMILIES if fam in fp)
                lines.append(
                    f"| `{p['source_regime']}` → `{p['source_best_policy']}` | `{p['target_regime']}` | `{p['target_best_policy']}` | "
                    f"{fmt(p['applied_value'])} | {fmt(p['target_opt_value'])} | **{p['penalty_pct']:+.1f}%** | {fstr} |"
                )
            lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep-dir", type=Path, required=True)
    args = p.parse_args()

    summary = analyze_sweep(args.sweep_dir)
    (args.sweep_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(summary, args.sweep_dir / "REPORT.md")
    print(f"Wrote audited summary and REPORT.md -> {args.sweep_dir}")


if __name__ == "__main__":
    main()
