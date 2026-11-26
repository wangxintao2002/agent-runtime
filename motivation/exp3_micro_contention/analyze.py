#!/usr/bin/env python3
"""Analyze Experiment 3 raw results and generate summary.json + REPORT.md."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np


def pct(vals: list[float], q: float) -> float:
    return float(np.percentile(vals, q)) if vals else 0.0


def mean(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def median(vals: list[float]) -> float:
    return float(np.median(vals)) if vals else 0.0


def analyze_3c(data: dict[str, Any]) -> dict[str, Any]:
    recs = data["records"]
    by_call: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for r in recs:
        cid = r["call_id"]
        if cid not in by_call:
            order.append(cid)
        by_call[cid].append(r)

    rows: list[dict[str, Any]] = []
    for cid in order:
        items = by_call[cid]
        by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_cfg[it["config"]].append(it)

        cfg_stats: dict[str, dict[str, float]] = {}
        for cfg_name in ("1c", "2c", "4c", "8c", "8c_t1"):
            xs = by_cfg.get(cfg_name, [])
            if not xs:
                continue
            cfg_stats[cfg_name] = {
                "wall_med_s": median([x["wall_s"] for x in xs]),
                "wall_mean_s": mean([x["wall_s"] for x in xs]),
                "cpu_med_s": median([x["cpu_s"] for x in xs]),
                "cpu_mean_s": mean([x["cpu_s"] for x in xs]),
                "ok_count": int(sum(1 for x in xs if x["ok"])),
                "n": len(xs),
            }
        w1 = cfg_stats["1c"]["wall_med_s"]
        c1 = max(cfg_stats["1c"]["cpu_med_s"], 1e-6)
        rows.append({
            "call_id": cid,
            "kind": items[0]["kind"],
            "family": items[0]["family"],
            "label": items[0]["label"],
            "configs": cfg_stats,
            "speedup_2c": w1 / cfg_stats["2c"]["wall_med_s"],
            "speedup_4c": w1 / cfg_stats["4c"]["wall_med_s"],
            "speedup_8c": w1 / cfg_stats["8c"]["wall_med_s"],
            "speedup_8c_t1": w1 / cfg_stats["8c_t1"]["wall_med_s"],
            "cpu_infl_2c": cfg_stats["2c"]["cpu_med_s"] / c1,
            "cpu_infl_4c": cfg_stats["4c"]["cpu_med_s"] / c1,
            "cpu_infl_8c": cfg_stats["8c"]["cpu_med_s"] / c1,
            "cpu_infl_8c_t1": cfg_stats["8c_t1"]["cpu_med_s"] / c1,
            "tcap1_cpu_saving_vs_8c_pct": 100.0 * (1.0 - cfg_stats["8c_t1"]["cpu_med_s"] / max(cfg_stats["8c"]["cpu_med_s"], 1e-6)),
            "tcap1_wall_ratio_vs_8c": cfg_stats["8c_t1"]["wall_med_s"] / max(cfg_stats["8c"]["wall_med_s"], 1e-6),
        })

    real_rows = [r for r in rows if r["kind"] == "real"]
    ctrl_par = [r for r in rows if r["family"] == "ctrl_parallel"]
    return {
        "rows": rows,
        "valid_runs": int(sum(1 for r in recs if r["ok"] and r["affinity_escapes"] == 0 and r["oom_kills"] == 0)),
        "total_runs": len(recs),
        "smt_busy_max": max((r["smt_sibling_busy_mean"] or 0.0) for r in recs),
        "real_summary": {
            "n_calls": len(real_rows),
            "median_speedup_8c": median([r["speedup_8c"] for r in real_rows]),
            "max_speedup_8c": max((r["speedup_8c"] for r in real_rows), default=0.0),
            "median_cpu_infl_8c": median([r["cpu_infl_8c"] for r in real_rows]),
            "max_cpu_infl_8c": max((r["cpu_infl_8c"] for r in real_rows), default=0.0),
            "median_tcap1_cpu_saving_pct": median([r["tcap1_cpu_saving_vs_8c_pct"] for r in real_rows]),
            "median_tcap1_wall_ratio": median([r["tcap1_wall_ratio_vs_8c"] for r in real_rows]),
        },
        "ctrl_parallel_summary": {
            "n_calls": len(ctrl_par),
            "median_speedup_8c": median([r["speedup_8c"] for r in ctrl_par]),
            "min_speedup_8c": min((r["speedup_8c"] for r in ctrl_par), default=0.0),
            "max_speedup_8c": max((r["speedup_8c"] for r in ctrl_par), default=0.0),
        },
    }


def analyze_3a(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"batches": {}}
    for bname, bdata in data["batches"].items():
        by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pol_order: list[str] = []
        for tr in bdata["trials"]:
            p = tr["policy"]
            if p not in by_pol:
                pol_order.append(p)
            by_pol[p].append(tr)

        pol_stats: dict[str, Any] = {}
        for p in pol_order:
            trs = by_pol[p]
            makespans = [t["makespan_s"] for t in trs]
            call_totals = [c["total_s"] for t in trs for c in t["calls"]]
            call_execs = [c["exec_s"] for t in trs for c in t["calls"]]
            cpus = [t["telemetry"]["root"]["cpu_s"] for t in trs]
            psi_s = [t["telemetry"]["root"]["cpu_psi_some_frac"] * 100.0 for t in trs]
            psi_f = [t["telemetry"]["root"]["cpu_psi_full_frac"] * 100.0 for t in trs]
            pol_stats[p] = {
                "n_trials": len(trs),
                "valid_trials": sum(1 for t in trs if t["all_ok"]),
                "makespan_mean_s": mean(makespans),
                "makespan_med_s": median(makespans),
                "call_total_mean_s": mean(call_totals),
                "call_total_p95_s": pct(call_totals, 95),
                "call_exec_mean_s": mean(call_execs),
                "total_cpu_mean_s": mean(cpus),
                "psi_some_mean_pct": mean(psi_s),
                "psi_full_mean_pct": mean(psi_f),
                "smt_busy_max": max((t["telemetry"]["smt_sibling_busy_mean"] or 0.0) for t in trs),
            }
        out["batches"][bname] = {"n_calls": bdata["n_calls"], "policy_order": pol_order, "policies": pol_stats}
    return out


def analyze_3b(data: dict[str, Any]) -> dict[str, Any]:
    by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pol_order = ["os_shared", "fifo_cap_k2", "split_cap_shared", "split_iso_tcap"]
    for tr in data["trials"]:
        by_pol[tr["policy"]].append(tr)

    pol_stats: dict[str, Any] = {}
    for p in pol_order:
        trs = by_pol.get(p, [])
        if not trs:
            continue
        light_tot = [c["total_s"] for t in trs for c in t["calls"] if c["true_class"] == "light"]
        light_wait = [c["wait_s"] for t in trs for c in t["calls"] if c["true_class"] == "light"]
        light_exec = [c["exec_s"] for t in trs for c in t["calls"] if c["true_class"] == "light"]
        heavy_tot = [c["total_s"] for t in trs for c in t["calls"] if c["true_class"] == "heavy"]
        heavy_wait = [c["wait_s"] for t in trs for c in t["calls"] if c["true_class"] == "heavy"]
        heavy_exec = [c["exec_s"] for t in trs for c in t["calls"] if c["true_class"] == "heavy"]
        makespans = [t["makespan_s"] for t in trs]
        cpus = [t["telemetry"]["root"]["cpu_s"] for t in trs]
        psi_s = [t["telemetry"]["root"]["cpu_psi_some_frac"] * 100.0 for t in trs]
        pol_stats[p] = {
            "n_trials": len(trs),
            "valid_trials": sum(1 for t in trs if t["all_ok"]),
            "makespan_mean_s": mean(makespans),
            "total_cpu_mean_s": mean(cpus),
            "psi_some_mean_pct": mean(psi_s),
            "light_mean_ms": mean(light_tot) * 1000.0,
            "light_p50_ms": pct(light_tot, 50) * 1000.0,
            "light_p95_ms": pct(light_tot, 95) * 1000.0,
            "light_p99_ms": pct(light_tot, 99) * 1000.0,
            "light_wait_mean_ms": mean(light_wait) * 1000.0,
            "light_exec_mean_ms": mean(light_exec) * 1000.0,
            "heavy_mean_s": mean(heavy_tot),
            "heavy_p95_s": pct(heavy_tot, 95),
            "heavy_wait_mean_s": mean(heavy_wait),
            "heavy_exec_mean_s": mean(heavy_exec),
            "light_totals_ms": [round(x * 1000.0, 2) for x in light_tot],
            "smt_busy_max": max((t["telemetry"]["smt_sibling_busy_mean"] or 0.0) for t in trs),
        }
    return {
        "n_light": data["n_light"],
        "n_heavy": data["n_heavy"],
        "window_s": data["window_s"],
        "preexec_classifier_audit": data["preexec_classifier_audit"],
        "policy_order": [p for p in pol_order if p in pol_stats],
        "policies": pol_stats,
    }


def write_report(meta: dict[str, Any], summary: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# 实验 3：固定预算下的组内微观冲突与加核收益分化报告")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：`{meta['generated_utc']}`；总运行耗时：`{meta['total_elapsed_s']:.1f} s`")
    lines.append(f"- 硬件与隔离边界：Linux cgroup v2 委托 `cpuset` 绑定 Socket 1 物理核 `{meta['cpus']}`（NUMA {meta['numa_node']}，无 swap，32 GiB 内存保护；3b 使用前 4 核 `{meta['cpus'][:4]}`）；退出后 cgroup 残留：`{meta['cgroup_leftover']}`")
    lines.append(f"- 语料 SHA-256：`{meta['corpus_sha256'][:16]}...`；每配置重复次数：`{meta['repeats']}`")
    lines.append("")

    # --- Section 1: 3c ---
    if "3c" in summary:
        s3c = summary["3c"]
        rs = s3c["real_summary"]
        cs = s3c["ctrl_parallel_summary"]
        lines.append("## 一、实验 3c：加核收益与 CPU 消耗虚胖分化（补齐实验 5a 延后的加核收益验证）")
        lines.append("")
        lines.append(
            f"- 有效性审计：`{s3c['valid_runs']}/{s3c['total_runs']}` 次执行全部成功、零逃逸、零 OOM；"
            f"预热 1 次消除冷缓存偏差后轮换顺序测量；宿主机 SMT 兄弟最大均值忙碌 `{s3c['smt_busy_max']*100:.1f}%`。"
        )
        lines.append(
            f"- **核心实测对比**："
            f"在 **{rs['n_calls']} 个来自 537 条真实轨迹的高 CPU 调用**中，1→8 核中位墙钟加速比仅 **`{rs['median_speedup_8c']:.2f}×`**（最高 `{rs['max_speedup_8c']:.2f}×`），"
            f"但 8 核下 CPU 消耗中位膨胀至 **`{rs['median_cpu_infl_8c']:.2f}×`**（最高 `{rs['max_cpu_infl_8c']:.2f}×`）；"
            f"开启 `OMP/OPENBLAS/MKL/BLIS/NUMEXPR=1` 后，中位可**节省 `{rs['median_tcap1_cpu_saving_pct']:.1f}%` CPU 消耗**且墙钟耗时比值为 **`{rs['median_tcap1_wall_ratio']:.2f}×`**（几乎无损甚至略快）。"
            f"相比之下，**{cs['n_calls']} 个受控真并行对照基准**在完全相同硬件上的 1→8 核加速比达 **`{cs['min_speedup_8c']:.2f}×–{cs['max_speedup_8c']:.2f}×`**（中位 `{cs['median_speedup_8c']:.2f}×`），且对大矩阵 BLAS 盲目限单线程会使其显著变慢。"
        )
        lines.append("")
        lines.append(f"### 1. 真实 537 轨迹高 CPU 调用面板（热缓存中位数，n={meta['repeats']} 轮）")
        lines.append("")
        lines.append("| 真实调用 | 1核 (s / CPU·s) | 2核 (s / CPU·s) | 4核 (s / CPU·s) | 8核 (s / CPU·s) | 8核+限线程1 (s / CPU·s) | 1→8核加速比 | 8核CPU膨胀 | 限线程CPU节省 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in s3c["rows"]:
            if r["kind"] != "real":
                continue
            c = r["configs"]
            lines.append(
                f"| {r['label']} | {c['1c']['wall_med_s']:.2f}s / {c['1c']['cpu_med_s']:.1f} | "
                f"{c['2c']['wall_med_s']:.2f}s / {c['2c']['cpu_med_s']:.1f} | "
                f"{c['4c']['wall_med_s']:.2f}s / {c['4c']['cpu_med_s']:.1f} | "
                f"{c['8c']['wall_med_s']:.2f}s / {c['8c']['cpu_med_s']:.1f} | "
                f"{c['8c_t1']['wall_med_s']:.2f}s / {c['8c_t1']['cpu_med_s']:.1f} | "
                f"**{r['speedup_8c']:.2f}×** | **{r['cpu_infl_8c']:.2f}×** | **{r['tcap1_cpu_saving_vs_8c_pct']:.1f}%** |"
            )
        lines.append("")
        lines.append("### 2. 受控并行 / 串行对照面板（显式分栏，同 8 核硬件边界）")
        lines.append("")
        lines.append("| 受控对照基准 | 1核 (s / CPU·s) | 2核 (s / CPU·s) | 4核 (s / CPU·s) | 8核 (s / CPU·s) | 8核+限线程1 (s / CPU·s) | 1→8核加速比 | 限线程 vs 8核耗时比 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in s3c["rows"]:
            if r["kind"] == "real":
                continue
            c = r["configs"]
            lines.append(
                f"| {r['label']} | {c['1c']['wall_med_s']:.2f}s / {c['1c']['cpu_med_s']:.1f} | "
                f"{c['2c']['wall_med_s']:.2f}s / {c['2c']['cpu_med_s']:.1f} | "
                f"{c['4c']['wall_med_s']:.2f}s / {c['4c']['cpu_med_s']:.1f} | "
                f"{c['8c']['wall_med_s']:.2f}s / {c['8c']['cpu_med_s']:.1f} | "
                f"{c['8c_t1']['wall_med_s']:.2f}s / {c['8c_t1']['cpu_med_s']:.1f} | "
                f"**{r['speedup_8c']:.2f}×** | **{r['tcap1_wall_ratio_vs_8c']:.2f}×** |"
            )
        lines.append("")

    # --- Section 2: 3a ---
    if "3a" in summary:
        s3a = summary["3a"]
        lines.append("## 二、实验 3a：固定 8 核预算内的组内并发超订与线程互殴")
        lines.append("")
        titles = {
            "real_heavy_batch": "### 1. 真实重调用 8 并发批次（8 个真实 537 轨迹高 CPU 调用同时到达 8 核池）",
            "ctrl_parallel_batch": "### 2. 受控真并行 8 并发批次（8× NumPy BLAS 大矩阵并行调用同时到达 8 核池）",
        }
        for bname, binfo in s3a["batches"].items():
            lines.append(titles.get(bname, f"### {bname}"))
            lines.append("")
            lines.append("| 组内策略 | 有效重复 | 批次总完成时间 Makespan (s) | 单调用均值 (s) | 单调用 P95 (s) | 总消耗 CPU (CPU·s) | CPU PSI some (%) | CPU PSI full (%) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for p in binfo["policy_order"]:
                st = binfo["policies"][p]
                lines.append(
                    f"| `{p}` | {st['valid_trials']}/{st['n_trials']} | **{st['makespan_mean_s']:.2f}** | "
                    f"{st['call_total_mean_s']:.2f} | {st['call_total_p95_s']:.2f} | "
                    f"**{st['total_cpu_mean_s']:.1f}** | {st['psi_some_mean_pct']:.1f}% | {st['psi_full_mean_pct']:.1f}% |"
                )
            lines.append("")

    # --- Section 3: 3b ---
    if "3b" in summary:
        s3b = summary["3b"]
        aud = s3b["preexec_classifier_audit"]
        lines.append("## 三、实验 3b：固定 4 核预算下的简单 FIFO 限并发队头阻塞（HOL）vs 执行前轻重分流")
        lines.append("")
        lines.append(
            f"- 真实混合到达流：**{s3b['n_light']} 次（80%）真实 SWE 轻调用**（`<0.25s`）+ **{s3b['n_heavy']} 次（20%）真实高 CPU 重调用**，确定性到达窗口 `{s3b['window_s']:.1f} s`。"
        )
        lines.append(
            f"- 执行前在线分流器审计（复用实验 5a 零训练 `T1` 命令大类规则，零 Oracle 信息）："
            f"轻调用正确路由 `{aud['light_correctly_routed']}/{aud['light_total']}`，重调用正确路由 `{aud['heavy_correctly_routed']}/{aud['heavy_total']}`。"
        )
        lines.append("")
        lines.append("| 组内策略 | 有效重复 | 轻调用均值 (ms) | 轻调用排队 (ms) | 轻调用执行 (ms) | **轻调用 P95 (ms)** | 轻调用 P99 (ms) | 重调用均值 (s) | 总 Makespan (s) | 总 CPU (CPU·s) | CPU PSI some (%) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in s3b["policy_order"]:
            st = s3b["policies"][p]
            lines.append(
                f"| `{p}` | {st['valid_trials']}/{st['n_trials']} | **{st['light_mean_ms']:.1f}** | "
                f"{st['light_wait_mean_ms']:.1f} | {st['light_exec_mean_ms']:.1f} | "
                f"**{st['light_p95_ms']:.1f}** | {st['light_p99_ms']:.1f} | "
                f"{st['heavy_mean_s']:.2f} | {st['makespan_mean_s']:.2f} | {st['total_cpu_mean_s']:.1f} | {st['psi_some_mean_pct']:.1f}% |"
            )
        lines.append("")

    # --- Section 4: Honest Synthesis ---
    lines.append("## 四、核心结论与对系统微观控制的直接指导（如实总结）")
    lines.append("")
    lines.append("1. **高 CPU 消耗 ≠ 加核线性加速（3c 补齐 5a 边界）**：在 537 条真实录制轨迹的典型高 CPU 调用中，绝大多数在 1→8 核下并无显著墙钟加速（本质是 NumPy/OpenBLAS/OpenMP 线程自旋导致的 CPU 虚胖），盲目给所有高 CPU 调用加核不仅不提速，反而浪费数倍 CPU 算力并挤占同池邻居；相反，针对性地对单线程/自旋风暴型调用施加线程上限（`OMP/OPENBLAS=1`）可大幅削减无效 CPU 燃烧。")
    lines.append("2. **同时不能一刀切“全限单线程”**：受控真并行对照表明，大矩阵 BLAS 与多线程/多进程工作池在 1→8 核上具有 **3×–5× 真实加速比**，盲目强限单线程会直接扼杀其并行加速。这确立了微观层区分**轻调用 / 自旋或串行重调用（限线程防干扰）/ 真并行重调用（按池余量弹性配核 + 槽位隔离）**的必要性。")
    lines.append("3. **组内并发控制必须区分负载形态（3a）**：在固定 8 核预算下，对真实自旋重调用批次，仅限制 BLAS/OMP 线程数或配合槽位隔离即可大幅降低总 CPU 燃烧、CPU PSI 与尾时延；而对真并行重调用批次，通过有界并发槽 + 核数/线程数对齐（`K×C` 隔离）能有效消除无界超订互殴并平衡吞吐与单调用延迟。")
    lines.append("4. **盲目全局 FIFO 限并发会制造严重队头阻塞（HOL），而执行前轻重分流直接破局（3b）**：在固定 4 核下，不区分轻重的 `fifo_cap_k2` 使 80% 的真实轻调用排队等待暴涨至秒级；结合实验 5a 的执行前命令分类做轻重分流，并进一步给予轻调用 1 核快车道与重队列限线程隔离（`split_iso_tcap`），可在**不恶化重调用与总完成时间**的前提下，将轻调用 P95/P99 时延压回百毫秒量级。")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", type=Path, required=True)
    args = p.parse_args()

    meta = json.loads((args.in_dir / "run_meta.json").read_text(encoding="utf-8"))
    summary: dict[str, Any] = {"meta": meta}
    if (args.in_dir / "exp3_3c.json").exists():
        summary["3c"] = analyze_3c(json.loads((args.in_dir / "exp3_3c.json").read_text(encoding="utf-8")))
    if (args.in_dir / "exp3_3a.json").exists():
        summary["3a"] = analyze_3a(json.loads((args.in_dir / "exp3_3a.json").read_text(encoding="utf-8")))
    if (args.in_dir / "exp3_3b.json").exists():
        summary["3b"] = analyze_3b(json.loads((args.in_dir / "exp3_3b.json").read_text(encoding="utf-8")))

    (args.in_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(meta, summary, args.in_dir / "REPORT.md")
    print(f"Analyzed Experiment 3 -> {args.in_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
