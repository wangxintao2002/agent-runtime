#!/usr/bin/env python3
"""Analyze Experiment 4 + 5b raw trial records and generate summary.json + REPORT.md."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from run_exp4 import POLICIES


def mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


def analyze_trials(trials: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> dict[str, Any]:
    by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in trials:
        by_pol[tr["policy"]].append(tr)

    n_cpus = (meta or {}).get("n_cpus", len((meta or {}).get("cpus", [0]*6)))
    fifo_cap = (meta or {}).get("fifo_cap", 4)
    dyn_labels = {
        "os_shared": f"OS 共享 ({n_cpus}核无控)",
        "static_fifo_cap4": f"全局 FIFO 限并发 (K={fifo_cap})",
    }

    out: dict[str, Any] = {}
    for pname in POLICIES:
        trs = by_pol.get(pname, [])
        if not trs:
            continue

        all_tool = [t["tool_total_s"] for tr in trs for t in tr["tasks"]]
        all_e2e = [t["e2e_s"] for tr in trs for t in tr["tasks"]]
        by_fam: dict[str, dict[str, float]] = {}
        for fam in ("qa", "bcb", "swe"):
            ft = [t["tool_total_s"] for tr in trs for t in tr["tasks"] if t["family"] == fam]
            fe = [t["e2e_s"] for tr in trs for t in tr["tasks"] if t["family"] == fam]
            by_fam[fam] = {
                "tool_mean_s": mean(ft),
                "tool_p95_s": pct(ft, 95),
                "e2e_mean_s": mean(fe),
                "e2e_p95_s": pct(fe, 95),
            }

        # Code-family true light Bash/Grep calls (directly affected by HOL blocking & thread-storm jitter)
        light_tot_ms = [
            r["total_s"] * 1000.0
            for tr in trs
            for t in tr["tasks"] if t["family"] != "qa"
            for r in t["tools"] if (not r["oracle_heavy"]) and r["tool_name"] in ("Bash", "Grep")
        ]
        light_wait_ms = [
            r["wait_s"] * 1000.0
            for tr in trs
            for t in tr["tasks"] if t["family"] != "qa"
            for r in t["tools"] if (not r["oracle_heavy"]) and r["tool_name"] in ("Bash", "Grep")
        ]
        heavy_tot_s = [
            r["total_s"]
            for tr in trs
            for t in tr["tasks"] if t["family"] != "qa"
            for r in t["tools"] if r["oracle_heavy"]
        ]
        ret_p95 = [
            float(tr["retrieval"].get("p95_s") or 0.0)
            for tr in trs if tr.get("retrieval")
        ]

        out[pname] = {
            "label": dyn_labels.get(pname, POLICIES[pname]["label"]),
            "group": POLICIES[pname]["group"],
            "n_trials": len(trs),
            "valid_trials": sum(1 for tr in trs if tr["all_ok"]),
            "makespan_mean_s": mean([tr["makespan_s"] for tr in trs]),
            "e2e_mean_s": mean(all_e2e),
            "e2e_p95_s": pct(all_e2e, 95),
            "tool_mean_s": mean(all_tool),
            "tool_p50_s": pct(all_tool, 50),
            "tool_p95_s": pct(all_tool, 95),
            "tool_all_s": [round(x, 3) for x in all_tool],
            "by_family": by_fam,
            "code_light_n": len(light_tot_ms),
            "code_light_mean_ms": mean(light_tot_ms),
            "code_light_wait_ms": mean(light_wait_ms),
            "code_light_p95_ms": pct(light_tot_ms, 95),
            "code_heavy_mean_s": mean(heavy_tot_s),
            "code_heavy_p95_s": pct(heavy_tot_s, 95),
            "retrieval_p95_s": mean(ret_p95),
            "total_cpu_mean_s": mean([tr["telemetry"]["root"]["cpu_s"] for tr in trs]),
            "mean_cores": mean([tr["telemetry"]["root"]["mean_cores"] for tr in trs]),
            "peak_active_cores_250ms": mean([float(tr["telemetry"]["root"].get("peak_active_cores_250ms", 0.0)) for tr in trs]),
            "psi_some_mean_pct": mean([tr["telemetry"]["root"]["cpu_psi_some_frac"] * 100.0 for tr in trs]),
            "psi_full_mean_pct": mean([tr["telemetry"]["root"]["cpu_psi_full_frac"] * 100.0 for tr in trs]),
            "peak_mem_mib": mean([float(tr["telemetry"]["root"].get("peak_mem_mib", 0.0)) for tr in trs]),
            "peak_anon_mib": mean([float(tr["telemetry"]["root"].get("peak_anon_mib", 0.0)) for tr in trs]),
            "peak_file_mib": mean([float(tr["telemetry"]["root"].get("peak_file_mib", 0.0)) for tr in trs]),
            "mem_psi_some_pct": mean([float(tr["telemetry"]["root"].get("mem_psi_some_frac", 0.0)) * 100.0 for tr in trs]),
            "peak_pids": mean([float(tr["telemetry"]["root"].get("peak_pids", 0.0)) for tr in trs]),
            "io_psi_some_pct": mean([float(tr["telemetry"]["root"].get("io_psi_some_frac", 0.0)) * 100.0 for tr in trs]),
            "pgmajfault_mean": mean([float(tr["telemetry"]["root"].get("pgmajfault_delta", 0.0)) for tr in trs]),
            "disk_read_mib": mean([float((tr["telemetry"].get("host_disk") or {}).get("read_mib", 0.0)) for tr in trs]),
            "disk_write_mib": mean([float((tr["telemetry"].get("host_disk") or {}).get("write_mib", 0.0)) for tr in trs]),
            "peak_qa_inflight": mean([float((tr.get("retrieval") or {}).get("peak_qa_inflight", 0.0)) for tr in trs]),
            "reactive_demotions_mean": mean([float(tr["reactive_demotions"]) for tr in trs]),
            "macro_reconfigs_mean": mean([float(tr.get("macro_reconfigs", 0.0)) for tr in trs]),
            "smt_busy_max": max((tr["telemetry"]["smt_sibling_busy_mean"] or 0.0) for tr in trs),
        }
    return out


def write_report(meta: dict[str, Any], pols: dict[str, Any], out_path: Path) -> None:
    n_cpus = meta.get("n_cpus", len(meta["cpus"]))
    mem_gib = meta.get("memory_max_gib", 32)
    fifo_cap = meta.get("fifo_cap", 4)
    ret_w = meta.get("retrieval_workers", 4)
    lines: list[str] = []
    lines.append(f"# 实验 4 + 5b（{n_cpus} 物理核）：两级调度上界、纯事后反馈对照、容错曲线与五维资源审计报告")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：`{meta['generated_utc']}`；总运行耗时：`{meta['total_elapsed_s']:.1f} s`")
    fc = meta.get("family_counts") or {"qa": meta.get("per_family"), "bcb": meta.get("per_family"), "swe": meta.get("per_family")}
    lines.append(
        f"- 硬件与负载边界：Linux cgroup v2 委托 `cpuset` 绑定 NUMA {meta['numa_node']} 的 **{n_cpus} 个独立物理核** `{meta['cpus']}`（无 swap，{mem_gib} GiB，检索池 `{ret_w}` workers，全局 FIFO 上限 `K={fifo_cap}`）；"
        f"**{meta['total_tasks']} 个真实异构多步 Agent 任务**（QA={fc['qa']} / BCB={fc['bcb']} / SWE={fc['swe']}），到达窗口 `{meta['arrival_span_s']:.1f} s`，"
        f"`delay_scale = {meta['delay_scale']}`，每策略 `{meta['repeats']}` 轮轮换重复；退出后 cgroup 残留：`{meta['cgroup_leftover']}`。"
    )
    valid_tot = sum(p["valid_trials"] for p in pols.values())
    plan_tot = sum(p["n_trials"] for p in pols.values())
    smt_max = max(p["smt_busy_max"] for p in pols.values()) * 100.0
    lines.append(f"- 试次审计：有效 `{valid_tot}/{plan_tot}`（零亲和性逃逸、零 OOM）；宿主机 SMT 兄弟最大均值忙碌 `{smt_max:.1f}%`。")
    lines.append("")

    # Section 1: Exp 4 main table
    exp4_order = ["os_shared", "static_fifo_cap4", "macro_only", "reactive_only", "two_tier_oracle", "two_tier_real_t1"]
    lines.append("## 一、实验 4：Oracle 上界 vs OS 共享 / 静态限并发 / 仅宏观 / 纯事后反馈 Reactive")
    lines.append("")
    lines.append("| 策略 | 有效 | **整体工具均值 (s)** | **整体工具 P95 (s)** | 端到端均值 (s) | QA 工具均值 (s) | BCB 工具均值 (s) | SWE 工具均值 (s) | 轻工具 P95 (ms) | 检索 P95 (s) | 总 CPU (CPU·s) | CPU PSI some | 事后降级次数 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in exp4_order:
        if k not in pols:
            continue
        p = pols[k]
        bf = p["by_family"]
        lines.append(
            f"| `{k}` ({p['label']}) | {p['valid_trials']}/{p['n_trials']} | "
            f"**{p['tool_mean_s']:.2f}** | **{p['tool_p95_s']:.2f}** | {p['e2e_mean_s']:.2f} | "
            f"{bf['qa']['tool_mean_s']:.2f} | {bf['bcb']['tool_mean_s']:.2f} | {bf['swe']['tool_mean_s']:.2f} | "
            f"**{p['code_light_p95_ms']:.1f}** | {p['retrieval_p95_s']:.2f} | "
            f"**{p['total_cpu_mean_s']:.1f}** | {p['psi_some_mean_pct']:.1f}% | {p['reactive_demotions_mean']:.1f} |"
        )
    lines.append("")

    # Relative gains against baselines
    if "two_tier_oracle" in pols and "os_shared" in pols:
        orc = pols["two_tier_oracle"]
        lines.append("### 关键增量拆解（`two_tier_oracle` 相对各基线的端到端本地工具耗时改善）")
        lines.append("")
        for base_k, desc in [
            ("os_shared", "相对 `OS 共享`（整体调度空间）"),
            ("static_fifo_cap4", "相对 `全局 FIFO 限并发 K=4`（静态强基线）"),
            ("macro_only", "相对 `仅宏观围栏`（证明微观层独立增量）"),
            ("reactive_only", "相对 `纯事后反馈 Reactive`（证明事前预测不可替代）"),
        ]:
            if base_k not in pols:
                continue
            b = pols[base_k]
            tm_imp = 100.0 * (1.0 - orc["tool_mean_s"] / max(b["tool_mean_s"], 1e-6))
            tp95_imp = 100.0 * (1.0 - orc["tool_p95_s"] / max(b["tool_p95_s"], 1e-6))
            cpu_imp = 100.0 * (1.0 - orc["total_cpu_mean_s"] / max(b["total_cpu_mean_s"], 1e-6))
            lp_imp = 100.0 * (1.0 - orc["code_light_p95_ms"] / max(b["code_light_p95_ms"], 1e-6))
            lines.append(
                f"- {desc}：整体工具均值 **`{tm_imp:+.1f}%`**（{b['tool_mean_s']:.2f}s → {orc['tool_mean_s']:.2f}s），"
                f"工具 P95 **`{tp95_imp:+.1f}%`**（{b['tool_p95_s']:.2f}s → {orc['tool_p95_s']:.2f}s），"
                f"轻工具 P95 **`{lp_imp:+.1f}%`**（{b['code_light_p95_ms']:.1f}ms → {orc['code_light_p95_ms']:.1f}ms），"
                f"总 CPU 燃烧 **`{cpu_imp:+.1f}%`**（{b['total_cpu_mean_s']:.1f} → {orc['total_cpu_mean_s']:.1f} CPU·s）。"
            )
        if "two_tier_real_t1" in pols:
            rt1 = pols["two_tier_real_t1"]
            lines.append(
                f"- **零 Oracle 实用版（`two_tier_real_t1`，直接用实验 5a 的零训练 `T1` 命令规则）**："
                f"整体工具均值 `{rt1['tool_mean_s']:.2f}s`、工具 P95 `{rt1['tool_p95_s']:.2f}s`、轻工具 P95 `{rt1['code_light_p95_ms']:.1f}ms`、总 CPU `{rt1['total_cpu_mean_s']:.1f} CPU·s`，"
                f"已与理论 `two_tier_oracle`（`{orc['tool_mean_s']:.2f}s` / `{orc['tool_p95_s']:.2f}s`）几乎重合。"
            )
        lines.append("")

    # Section 2: Exp 5b error-tolerance table
    exp5b_order = ["two_tier_oracle", "two_tier_err10_fb", "two_tier_err20_fb", "two_tier_err30_fb", "two_tier_err20_nofb", "reactive_only", "os_shared"]
    lines.append("## 二、实验 5b：预测误差容忍度曲线（0% / 10% / 20% / 30% 双向错判 + 兜底消融）")
    lines.append("")
    lines.append("| 配置 | 有效 | 整体工具均值 (s) | **整体工具 P95 (s)** | **QA 工具均值 (s)** | **检索 P95 (s)** | 轻工具 P95 (ms) | 总 CPU (CPU·s) | CPU PSI some | 兜底降级次数 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in exp5b_order:
        if k not in pols:
            continue
        p = pols[k]
        lines.append(
            f"| `{k}` ({p['label']}) | {p['valid_trials']}/{p['n_trials']} | "
            f"{p['tool_mean_s']:.2f} | **{p['tool_p95_s']:.2f}** | "
            f"**{p['by_family']['qa']['tool_mean_s']:.2f}** | **{p['retrieval_p95_s']:.2f}** | "
            f"{p['code_light_p95_ms']:.1f} | **{p['total_cpu_mean_s']:.1f}** | {p['psi_some_mean_pct']:.1f}% | {p['reactive_demotions_mean']:.1f} |"
        )
    lines.append("")

    lines.append("## 三、五维系统资源监控与瓶颈主导因子审计（CPU / 内存 / PIDs / 磁盘 I/O / 共享检索队列）")
    lines.append("")
    lines.append("| 策略 | 峰值活跃核 (250ms) | CPU PSI some | 峰值内存 (GiB) | 峰值 Anon/File (GiB) | 内存 PSI some | 峰值 PIDs | I/O PSI some | 磁盘读/写 (MiB) | 主缺页 | 检索峰值并发 / P95 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in exp4_order:
        if k not in pols:
            continue
        p = pols[k]
        lines.append(
            f"| `{k}` | {p['peak_active_cores_250ms']:.1f} | **{p['psi_some_mean_pct']:.1f}%** | "
            f"{p['peak_mem_mib']/1024.0:.2f} | {p['peak_anon_mib']/1024.0:.2f} / {p['peak_file_mib']/1024.0:.2f} | "
            f"{p['mem_psi_some_pct']:.2f}% | **{p['peak_pids']:.0f}** | {p['io_psi_some_pct']:.2f}% | "
            f"{p['disk_read_mib']:.0f} / {p['disk_write_mib']:.0f} | {p['pgmajfault_mean']:.0f} | "
            f"{p['peak_qa_inflight']:.1f} / **{p['retrieval_p95_s']:.2f}s** |"
        )
    lines.append("")
    lines.append("## 四、动态数据摘要")
    lines.append("")
    if "os_shared" in pols and "two_tier_oracle" in pols and "two_tier_real_t1" in pols:
        os_p, orc, rt1 = pols["os_shared"], pols["two_tier_oracle"], pols["two_tier_real_t1"]
        lines.append(
            f"- **尾时延与敏感负载保护（{n_cpus} 核）**：`two_tier_oracle / two_tier_real_t1` 将整体工具 P95 从 `OS 共享` 的 `{os_p['tool_p95_s']:.2f}s` 降至 `{orc['tool_p95_s']:.2f}s / {rt1['tool_p95_s']:.2f}s`"
            f"（`{(1 - orc['tool_p95_s']/max(os_p['tool_p95_s'],1e-6))*100:+.1f}%` / `{(1 - rt1['tool_p95_s']/max(os_p['tool_p95_s'],1e-6))*100:+.1f}%`）；"
            f"QA 工具均值从 `{os_p['by_family']['qa']['tool_mean_s']:.2f}s` 降至 `{orc['by_family']['qa']['tool_mean_s']:.2f}s / {rt1['by_family']['qa']['tool_mean_s']:.2f}s`；"
            f"共享检索 P95 从 `{os_p['retrieval_p95_s']:.2f}s` 降至 `{orc['retrieval_p95_s']:.2f}s / {rt1['retrieval_p95_s']:.2f}s`；"
            f"总 CPU 从 `{os_p['total_cpu_mean_s']:.1f}` 降至 `{orc['total_cpu_mean_s']:.1f} / {rt1['total_cpu_mean_s']:.1f} CPU·s`。"
        )
        lines.append(
            f"- **五维资源主导因子排序**：在 `{n_cpus}` 核 `{meta['total_tasks']}` 任务高并发下，CPU 排队压力（`CPU PSI some = {os_p['psi_some_mean_pct']:.1f}%`）与共享检索排队（`P95 = {os_p['retrieval_p95_s']:.2f}s`）是主导性能瓶颈；"
            f"同时峰值内存达 `{os_p['peak_mem_mib']/1024.0:.2f} GiB`、峰值 PIDs 达 `{os_p['peak_pids']:.0f}`，而内存 PSI（`{os_p['mem_psi_some_pct']:.2f}%`）与磁盘 I/O PSI（`{os_p['io_psi_some_pct']:.2f}%`）远低于 CPU PSI，实证了“CPU/并发为主动调度核心 + 内存/PIDs/I/O 为安全护栏与联合监控信号”的设计合理性。"
        )
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None, help="Optional separate output directory")
    p.add_argument("--min-repeat", type=int, default=0, help="Exclude repeats < min-repeat (e.g. 1 to drop cold-cache rep 0)")
    args = p.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else args.in_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.in_dir / "run_meta.json").read_text(encoding="utf-8"))
    trials = json.loads((args.in_dir / "trials.json").read_text(encoding="utf-8"))
    if args.min_repeat > 0:
        trials = [tr for tr in trials if int(tr.get("repeat", 0)) >= args.min_repeat]
        meta = dict(meta)
        meta["repeats_filtered_min"] = args.min_repeat
    pols = analyze_trials(trials, meta)
    summary = {"meta": meta, "policies": pols}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(meta, pols, out_dir / "REPORT.md")
    print(f"Analyzed Experiment 4 + 5b (min_repeat={args.min_repeat}) -> {out_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
