#!/usr/bin/env python3
"""Generate publication-grade Chinese figures (PNG 300 dpi + PDF) for Experiment 4 + 5b."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "gray": "#7F8C8D",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "blue": "#0072B2",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
}


def setup_style() -> None:
    font_candidates: list[str] = []
    for ttc in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        p = Path(ttc)
        if p.exists():
            fm.fontManager.addfont(str(p))
            name = fm.FontProperties(fname=str(p)).get_name()
            if name not in font_candidates:
                font_candidates.append(name)
    font_candidates.extend(["AR PL SungtiL GB", "DejaVu Sans"])

    plt.rcParams.update({
        "font.sans-serif": font_candidates,
        "axes.unicode_minus": False,
        "font.size": 9.8,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_exp4_comparison(meta: dict[str, Any], pols: dict[str, Any], fig_dir: Path) -> None:
    """Fig 1: Exp 4 overall local-tool Mean/P95 and per-family (QA/BCB/SWE) breakdown."""
    n_cpus = meta.get("n_cpus", len(meta["cpus"]))
    fifo_cap = meta.get("fifo_cap", 4)
    order = ["os_shared", "static_fifo_cap4", "macro_only", "reactive_only", "two_tier_oracle", "two_tier_real_t1"]
    order = [k for k in order if k in pols]
    short = {
        "os_shared": f"OS 共享\n({n_cpus}核无控)",
        "static_fifo_cap4": f"全局 FIFO\n限并发 K={fifo_cap}",
        "macro_only": "仅宏观围栏\n(QA/Code)",
        "reactive_only": "纯事后反馈\nReactive",
        "two_tier_oracle": "两级 Oracle\n(理论参考)",
        "two_tier_real_t1": "两级实用版\n(5a T1规则)",
    }
    x = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9))

    # Panel (a): Overall local tool mean & P95
    tm = [pols[k]["tool_mean_s"] for k in order]
    tp95 = [pols[k]["tool_p95_s"] for k in order]
    w = 0.35
    ax1.bar(x - w / 2, tm, width=w, color=PALETTE["blue"], label="整体本地工具均值 (s)")
    ax1.bar(x + w / 2, tp95, width=w, color=PALETTE["red"], alpha=0.88, label="整体本地工具 P95 (s)")
    ymax1 = max(max(tp95), max(tm)) * 1.24
    for i in range(len(order)):
        ax1.text(i - w / 2, tm[i] + ymax1 * 0.015, f"{tm[i]:.2f}s", ha="center", va="bottom", fontsize=7.6)
        ax1.text(i + w / 2, tp95[i] + ymax1 * 0.015, f"{tp95[i]:.2f}s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([short[k] for k in order], fontsize=8.2)
    ax1.set_ylabel("每任务本地工具总耗时 (s，越低越好)")
    ax1.set_ylim(0, ymax1)
    ax1.set_title(f"(a) 固定 {n_cpus} 核异构持续到达：整体本地工具均值与 P95 对比")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel (b): Per-family local tool mean (QA / BCB / SWE)
    qa = [pols[k]["by_family"]["qa"]["tool_mean_s"] for k in order]
    bcb = [pols[k]["by_family"]["bcb"]["tool_mean_s"] for k in order]
    swe = [pols[k]["by_family"]["swe"]["tool_mean_s"] for k in order]
    wb = 0.26
    ax2.bar(x - wb, qa, width=wb, color=PALETTE["sky"], label="HotpotQA 工具均值 (s)")
    ax2.bar(x, bcb, width=wb, color=PALETTE["orange"], label="BigCodeBench 工具均值 (s)")
    ax2.bar(x + wb, swe, width=wb, color=PALETTE["green"], label="SWE-rebench 工具均值 (s)")
    ymax2 = max(max(qa), max(bcb), max(swe)) * 1.26
    for i in range(len(order)):
        ax2.text(i - wb, qa[i] + ymax2 * 0.015, f"{qa[i]:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax2.text(i, bcb[i] + ymax2 * 0.015, f"{bcb[i]:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax2.text(i + wb, swe[i] + ymax2 * 0.015, f"{swe[i]:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short[k] for k in order], fontsize=8.2)
    ax2.set_ylabel("各任务家族本地工具均值 (s)")
    ax2.set_ylim(0, ymax2)
    ax2.set_title("(b) 三类真实 Agent 家族工具耗时拆解")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_exp4_end2end_comparison")


def plot_fig2_exp4_light_and_cpu(meta: dict[str, Any], pols: dict[str, Any], fig_dir: Path) -> None:
    """Fig 2: Code light-tool P95 latency AND Total CPU burned + CPU PSI across Exp 4 lines."""
    fifo_cap = meta.get("fifo_cap", 4)
    order = ["os_shared", "static_fifo_cap4", "macro_only", "reactive_only", "two_tier_oracle", "two_tier_real_t1"]
    order = [k for k in order if k in pols]
    short = {
        "os_shared": "OS 共享",
        "static_fifo_cap4": f"全局FIFO\n(K={fifo_cap})",
        "macro_only": "仅宏观\n围栏",
        "reactive_only": "纯事后\nReactive",
        "two_tier_oracle": "两级\nOracle",
        "two_tier_real_t1": "两级\n(5a T1)",
    }
    x = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8))

    # Panel (a): Light tool P95 latency (ms) & Retrieval P95 (ms)
    lp95 = [pols[k]["code_light_p95_ms"] for k in order]
    rp95 = [pols[k]["retrieval_p95_s"] * 1000.0 for k in order]
    w = 0.35
    ax1.bar(x - w / 2, lp95, width=w, color=PALETTE["blue"], label="代码轻工具 P95 (ms)")
    ax1.bar(x + w / 2, rp95, width=w, color=PALETTE["purple"], label="共享检索服务 P95 (ms)")
    ymax1 = max(max(lp95), max(rp95)) * 1.24
    for i in range(len(order)):
        ax1.text(i - w / 2, lp95[i] + ymax1 * 0.015, f"{lp95[i]:.0f}", ha="center", va="bottom", fontsize=7.6)
        ax1.text(i + w / 2, rp95[i] + ymax1 * 0.015, f"{rp95[i]:.0f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short[k] for k in order], fontsize=8.4)
    ax1.set_ylabel("延迟敏感负载 P95 (ms，越低越好)")
    ax1.set_ylim(0, ymax1)
    ax1.set_title("(a) 延迟敏感负载保护：轻工具 P95 与共享检索 P95")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel (b): Total CPU burned (CPU·s) & CPU PSI some (%) on twin axis
    cpus = [pols[k]["total_cpu_mean_s"] for k in order]
    psis = [pols[k]["psi_some_mean_pct"] for k in order]
    b1 = ax2.bar(x - 0.18, cpus, width=0.36, color=PALETTE["green"], alpha=0.88, label="单轮总 CPU 消耗 (CPU·s)")
    ax2.set_ylabel("单轮总 CPU 消耗 (CPU·s)", color="#006b4f")
    ax2.set_ylim(0, max(cpus) * 1.28)
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(cpus) * 0.018, f"{h:.0f}s", ha="center", va="bottom", fontsize=7.6, color="#00553f")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(x + 0.12, psis, color=PALETTE["red"], marker="o", linewidth=2.2, markersize=6.5, label="CPU 争抢压力 PSI some (%)")
    ax2_r.set_ylabel("CPU 压力 PSI some (%)", color=PALETTE["red"])
    ax2_r.set_ylim(0, max(max(psis) * 1.32, 15.0))
    for i, v in enumerate(psis):
        y_off = -4.2 if v < 15.0 else max(max(psis), 10.0) * 0.04
        va = "top" if v < 15.0 else "bottom"
        ax2_r.text(i + 0.12, v + y_off, f"{v:.1f}%", ha="center", va=va, fontsize=7.6, color=PALETTE["red"], fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([short[k] for k in order], fontsize=8.4)
    ax2.set_title("(b) 算力浪费与内核争抢压力：总 CPU 消耗 vs CPU PSI")
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper right", frameon=True, framealpha=0.95, fontsize=7.9)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_exp4_light_and_psi")


def plot_fig3_exp5b_tolerance(pols: dict[str, Any], fig_dir: Path) -> None:
    """Fig 3: Exp 5b Prediction Error-Tolerance Curve (0/10/20/30% + no-fallback ablation)."""
    xs = [0, 10, 20, 30]
    keys = ["two_tier_oracle", "two_tier_err10_fb", "two_tier_err20_fb", "two_tier_err30_fb"]
    tm = [pols[k]["tool_mean_s"] for k in keys]
    tp95 = [pols[k]["tool_p95_s"] for k in keys]
    lp95 = [pols[k]["code_light_p95_ms"] for k in keys]
    cpus = [pols[k]["total_cpu_mean_s"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))

    # Panel (a): Overall Tool P95 & QA Tool Mean vs Prediction Error Rate
    qa_m = [pols[k]["by_family"]["qa"]["tool_mean_s"] for k in keys]
    ax1.plot(xs, tp95, color=PALETTE["green"], marker="s", linewidth=2.2, markersize=6.5, label="两级 + 兜底：整体工具 P95 (s)")
    ax1.plot(xs, qa_m, color=PALETTE["blue"], marker="o", linewidth=2.2, markersize=6.5, label="两级 + 兜底：QA 工具均值 (s)")
    for xi, yp, yq in zip(xs, tp95, qa_m):
        ax1.annotate(f"{yp:.2f}s", (xi, yp), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, color=PALETTE["green"], fontweight="bold")
        ax1.annotate(f"{yq:.2f}s", (xi, yq), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, color=PALETTE["blue"])

    if "two_tier_err20_nofb" in pols:
        nf = pols["two_tier_err20_nofb"]
        ax1.scatter([20], [nf["tool_p95_s"]], color=PALETTE["red"], marker="X", s=110, zorder=6, edgecolor="black", label=f"20%无兜底：工具 P95 ({nf['tool_p95_s']:.2f}s)")
        ax1.scatter([20], [nf["by_family"]["qa"]["tool_mean_s"]], color=PALETTE["red"], marker="^", s=95, zorder=6, edgecolor="black", label=f"20%无兜底：QA均值 ({nf['by_family']['qa']['tool_mean_s']:.2f}s)")
    if "reactive_only" in pols:
        ax1.axhline(pols["reactive_only"]["tool_p95_s"], color=PALETTE["orange"], linestyle=":", linewidth=1.6, label=f"纯事后 Reactive P95 ({pols['reactive_only']['tool_p95_s']:.2f}s)")
    if "os_shared" in pols:
        ax1.axhline(pols["os_shared"]["tool_p95_s"], color=PALETTE["gray"], linestyle="-.", linewidth=1.4, label=f"OS 共享 P95 ({pols['os_shared']['tool_p95_s']:.2f}s)")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(["0%\n(Oracle)", "10%\n(≈5a实测区)", "20%\n(高噪声)", "30%\n(极端噪声)"])
    ax1.set_xlabel("注入的双向预测错判率 (%)")
    ax1.set_ylabel("耗时 (s，越低越好)")
    ymax1 = max(max(tp95), pols["os_shared"]["tool_p95_s"]) * 1.24
    ax1.set_ylim(0, ymax1)
    ax1.set_title("(a) 实验 5b：尾时延 P95 与 QA 保护随错判率的变化")
    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.96, fontsize=7.2)

    # Panel (b): Total CPU Burned vs Prediction Error Rate
    ax2.plot(xs, cpus, color=PALETTE["blue"], marker="o", linewidth=2.3, markersize=7, label="两级 + Reactive兜底：总 CPU 消耗 (CPU·s)")
    for xi, c in zip(xs, cpus):
        ax2.annotate(f"{c:.0f}s", (xi, c), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.1, color=PALETTE["blue"], fontweight="bold")
    if "two_tier_err20_nofb" in pols:
        nf = pols["two_tier_err20_nofb"]
        ax2.scatter([20], [nf["total_cpu_mean_s"]], color=PALETTE["red"], marker="X", s=110, zorder=6, edgecolor="black", label=f"20%错判无兜底 ({nf['total_cpu_mean_s']:.0f} CPU·s)")
    if "reactive_only" in pols:
        ax2.axhline(pols["reactive_only"]["total_cpu_mean_s"], color=PALETTE["orange"], linestyle=":", linewidth=1.6, label=f"纯事后 Reactive ({pols['reactive_only']['total_cpu_mean_s']:.0f} CPU·s)")
    if "os_shared" in pols:
        ax2.axhline(pols["os_shared"]["total_cpu_mean_s"], color=PALETTE["gray"], linestyle="-.", linewidth=1.4, label=f"OS 共享 ({pols['os_shared']['total_cpu_mean_s']:.0f} CPU·s)")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(["0%\n(Oracle)", "10%\n(≈5a实测区)", "20%\n(高噪声)", "30%\n(极端噪声)"])
    ax2.set_xlabel("注入的双向预测错判率 (%)")
    ax2.set_ylabel("单轮总 CPU 消耗 (CPU·s，越低越省)")
    ymax2 = max(max(cpus), pols["os_shared"]["total_cpu_mean_s"], pols["reactive_only"]["total_cpu_mean_s"]) * 1.18
    ax2.set_ylim(140, ymax2)
    ax2.set_title("(b) 预测误差对总算力消耗的影响（与无控/纯反馈对比）")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_exp5b_noise_tolerance")


def plot_fig4_tool_cdf(meta: dict[str, Any], pols: dict[str, Any], fig_dir: Path) -> None:
    """Fig 4: Full ECDF of per-task local tool execution time across canonical Exp 4 policies."""
    n_cpus = meta.get("n_cpus", len(meta["cpus"]))
    fifo_cap = meta.get("fifo_cap", 4)
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    styles = [
        ("os_shared", f"OS 共享 ({n_cpus}核无控)", PALETTE["gray"], "--", 2.0),
        ("static_fifo_cap4", f"全局 FIFO 限并发 (K={fifo_cap})", PALETTE["red"], "-.", 2.1),
        ("macro_only", "仅宏观围栏 (QA/Code)", PALETTE["purple"], ":", 2.1),
        ("reactive_only", "纯事后反馈 Reactive (250ms)", PALETTE["orange"], "--", 2.1),
        ("two_tier_oracle", "两级 Oracle (理论参考)", PALETTE["blue"], "-", 2.3),
        ("two_tier_real_t1", "两级实用版 (5a T1 规则)", PALETTE["green"], "-", 2.1),
    ]
    for k, lbl, col, ls, lw in styles:
        if k not in pols:
            continue
        vals = np.sort(np.array(pols[k]["tool_all_s"], dtype=float))
        ys = np.arange(1, len(vals) + 1) / len(vals) * 100.0
        ax.plot(vals, ys, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (均值={pols[k]['tool_mean_s']:.2f}s, P95={pols[k]['tool_p95_s']:.2f}s)")

    ax.axhline(95.0, color="#444444", linestyle=":", linewidth=1.0)
    ax.set_xlabel("单任务累计本地工具耗时 (s)")
    ax.set_ylabel("累计分布百分比 ECDF (%)")
    ax.set_ylim(0, 103)
    ax.set_title(f"实验 4：固定 {n_cpus} 核异构持续到达下每任务本地工具耗时分布")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_exp4_tool_latency_cdf")


def plot_fig5_multidim_audit(meta: dict[str, Any], pols: dict[str, Any], fig_dir: Path) -> None:
    """Fig 5: 5-Dimensional Resource Bottleneck Audit (CPU PSI, Mem/IO PSI, Peak PIDs, Peak Mem)."""
    order = [k for k in ("os_shared", "static_fifo_cap4", "macro_only", "reactive_only", "two_tier_oracle", "two_tier_real_t1") if k in pols]
    if not order or pols[order[0]].get("peak_mem_mib", 0.0) <= 0.0:
        return
    n_cpus = meta.get("n_cpus", len(meta["cpus"]))
    fifo_cap = meta.get("fifo_cap", 4)
    short = {
        "os_shared": "OS 共享",
        "static_fifo_cap4": f"全局FIFO\n(K={fifo_cap})",
        "macro_only": "仅宏观",
        "reactive_only": "纯事后\nReactive",
        "two_tier_oracle": "两级\nOracle",
        "two_tier_real_t1": "两级\n(5a T1)",
    }
    x = np.arange(len(order))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))

    # Panel (a): PSI comparison across 3 kernel pressure dimensions (CPU vs Memory vs Disk I/O)
    cpu_psi = [pols[k]["psi_some_mean_pct"] for k in order]
    mem_psi = [pols[k]["mem_psi_some_pct"] for k in order]
    io_psi = [pols[k]["io_psi_some_pct"] for k in order]
    w = 0.26
    ax1.bar(x - w, cpu_psi, width=w, color=PALETTE["red"], label="CPU PSI some (%)")
    ax1.bar(x, io_psi, width=w, color=PALETTE["orange"], label="磁盘 I/O PSI some (%)")
    ax1.bar(x + w, mem_psi, width=w, color=PALETTE["purple"], label="内存 PSI some (%)")
    ymax1 = max(max(cpu_psi), max(io_psi), max(mem_psi), 10.0) * 1.24
    for i in range(len(order)):
        ax1.text(i - w, cpu_psi[i] + ymax1 * 0.015, f"{cpu_psi[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["red"])
        ax1.text(i, io_psi[i] + ymax1 * 0.015, f"{io_psi[i]:.1f}%", ha="center", va="bottom", fontsize=7.2)
        ax1.text(i + w, mem_psi[i] + ymax1 * 0.015, f"{mem_psi[i]:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short[k] for k in order], fontsize=8.4)
    ax1.set_ylabel("Linux cgroup v2 PSI 压力占比 (%)")
    ax1.set_ylim(0, ymax1)
    ax1.set_title(f"(a) {n_cpus} 核多维压力排序：CPU 争抢远高于内存与磁盘 I/O")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel (b): Peak Memory (GiB) & Peak PIDs (twin axis)
    pmem = [pols[k]["peak_mem_mib"] / 1024.0 for k in order]
    ppids = [pols[k]["peak_pids"] for k in order]
    b1 = ax2.bar(x - 0.18, pmem, width=0.35, color=PALETTE["blue"], alpha=0.88, label="峰值内存占用 (GiB)")
    ax2.set_ylabel("峰值内存占用 (GiB)", color=PALETTE["blue"])
    ax2.set_ylim(0, max(pmem) * 1.28)
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(pmem) * 0.02, f"{h:.1f}G", ha="center", va="bottom", fontsize=7.6, color=PALETTE["blue"])

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(x + 0.14, ppids, color=PALETTE["green"], marker="s", linewidth=2.2, markersize=6.5, label="峰值并发 PIDs")
    ax2_r.set_ylabel("峰值并发 PIDs", color="#006b4f")
    ax2_r.set_ylim(0, max(ppids) * 1.28)
    for i, v in enumerate(ppids):
        ax2_r.text(i + 0.14, v + max(ppids) * 0.03, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#006b4f")

    ax2.set_xticks(x)
    ax2.set_xticklabels([short[k] for k in order], fontsize=8.4)
    ax2.set_title(f"(b) {n_cpus} 核并发护栏边界：峰值内存与 PIDs 监控")
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig5_multidim_resource_audit")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", type=Path, required=True)
    args = p.parse_args()

    setup_style()
    summary = json.loads((args.in_dir / "summary.json").read_text(encoding="utf-8"))
    meta = summary["meta"]
    pols = summary["policies"]
    fig_dir = args.in_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_exp4_comparison(meta, pols, fig_dir)
    plot_fig2_exp4_light_and_cpu(meta, pols, fig_dir)
    if all(k in pols for k in ("two_tier_oracle", "two_tier_err10_fb", "two_tier_err20_fb", "two_tier_err30_fb")):
        plot_fig3_exp5b_tolerance(pols, fig_dir)
    plot_fig4_tool_cdf(meta, pols, fig_dir)
    plot_fig5_multidim_audit(meta, pols, fig_dir)
    print(f"Generated Experiment 4 + 5b figures (PNG + PDF) in {fig_dir}")


if __name__ == "__main__":
    main()
