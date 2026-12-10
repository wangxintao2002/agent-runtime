#!/usr/bin/env python3
"""Generate crisp, executive-friendly 300-DPI charts for the 2026-12-09 advisor briefing deck.

All values are taken verbatim from verified powerleader1 V6.4 (c310e03) real-hardware runs
documented in powerleader1_optimization_log.md Sections 11.2, 13.2, and 13.3.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "charts"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1B3A5C"
BLUE = "#2B6CB0"
TEAL = "#147A63"
AMBER = "#C87010"
RED = "#C0392B"
SLATE = "#64748B"
LIGHT_GRAY = "#CBD5E1"


def setup_style() -> None:
    fonts = []
    for p in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(p).exists():
            fm.fontManager.addfont(p)
            name = fm.FontProperties(fname=p).get_name()
            if name not in fonts:
                fonts.append(name)
    fonts.extend(["AR PL SungtiL GB", "DejaVu Sans"])
    plt.rcParams.update({
        "font.sans-serif": fonts,
        "axes.unicode_minus": False,
        "font.size": 11.0,
        "axes.titlesize": 13.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.0,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def make_chart_predictor() -> None:
    """Slide 3 right-side compact chart: online predictor relative error vs simple historical mean."""
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    cats = ["全量命令\n(n = 2,791)", "重编译 / 并行命令\n(n = 524)"]
    ema_vals = [2.93, 8.54]
    ridge_vals = [1.53, 4.18]
    drops = ["-47.7%", "-51.1%"]

    x = np.arange(len(cats))
    w = 0.32
    b1 = ax.bar(x - w / 2, ema_vals, width=w, color=SLATE, alpha=0.75, label="普通历史均值 (EMA)")
    b2 = ax.bar(x + w / 2, ridge_vals, width=w, color=TEAL, label="在线对数回归 (当前实现)")

    ymax = 10.4
    ax.set_ylim(0, ymax)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color=SLATE)
    for bar, drop in zip(b2, drops):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}\n({drop})", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=10.8, fontweight="bold")
    ax.set_ylabel("时长预测平均相对误差 (越低越好)")
    ax.set_title("公开真实命令流式预测误差（零离线训练，P95 = 92.6 µs）", fontsize=11.5, pad=10, color=NAVY)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "chart_predictor.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart_4mix_matrix() -> None:
    """Slide 6 main chart: 4 official public workload mixtures labeled by OS resource profile (V6.4 vs Linux)."""
    mixes = [
        "均衡混合型\n(110 路)",
        "高频短突发并行\n(96 路)",
        "轻交互/数据分析\n(96 路)",
        "重计算/高内存\n(96 路)",
    ]

    # Positive percentages representing reduction vs Linux Unmanaged (higher bar = larger improvement)
    makespan_red = [7.5, 8.7, 5.1, 9.2]
    mean_red = [11.9, 8.7, 4.4, 8.6]
    p95_red = [9.6, 13.6, 8.2, 15.1]

    light_p95_red = [53.2, 73.1, 31.3, 57.4]
    ram_red = [18.8, 18.4, 11.5, 21.7]
    pids_red = [60.1, 60.5, 37.8, 35.4]
    psi_red = [35.2, 35.1, 43.1, 27.3]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.12, 1.22]})

    # Left panel: End-to-end completion & latency reductions
    x = np.arange(len(mixes)) * 1.18
    w = 0.30
    b1 = ax1.bar(x - w, makespan_red, width=w, color=NAVY, label="整批总耗时降幅")
    b2 = ax1.bar(x, mean_red, width=w, color=BLUE, label="任务平均耗时降幅")
    b3 = ax1.bar(x + w, p95_red, width=w, color=TEAL, label="长尾耗时 (P95) 降幅")

    ax1.set_ylim(0, 19.6)
    for bars, col in ((b1, NAVY), (b2, BLUE), (b3, TEAL)):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.32, f"-{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mixes, fontsize=9.6, fontweight="bold")
    ax1.set_ylabel("相对 Linux 降低幅度 (%)")
    ax1.set_title("端到端完工与长尾耗时改善（越高越好）", fontsize=12.0, pad=10, color=NAVY)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.2, ncol=1)

    # Right panel: Interactive responsiveness & system resource reductions
    x2 = np.arange(len(mixes)) * 1.16
    w2 = 0.22
    r1 = ax2.bar(x2 - 1.5 * w2, light_p95_red, width=w2, color=TEAL, label="轻命令 P95 延迟")
    r2 = ax2.bar(x2 - 0.5 * w2, pids_red, width=w2, color=NAVY, label="峰值进程数")
    r3 = ax2.bar(x2 + 0.5 * w2, psi_red, width=w2, color=BLUE, label="CPU 争抢压力 (PSI)")
    r4 = ax2.bar(x2 + 1.5 * w2, ram_red, width=w2, color=AMBER, label="峰值内存")

    ax2.set_ylim(0, 88.0)
    for bars, col in ((r1, TEAL), (r2, NAVY), (r3, BLUE), (r4, AMBER)):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"-{h:.0f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mixes, fontsize=9.6, fontweight="bold")
    ax2.set_ylabel("相对 Linux 降低幅度 (%)")
    ax2.set_title("交互响应与系统资源全面收敛（越高越好）", fontsize=12.0, pad=10, color=NAVY)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.0, ncol=2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "chart_4mix_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart_20g_tight_mem() -> None:
    """Slide 5 Left chart: 110 public tasks constrained to 20 GiB RAM (swap=0), V6.4 vs Linux."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(5.85, 4.45), gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    # Top: Completion time comparison (seconds)
    metrics = ["整批总耗时\n(Makespan)", "单任务平均耗时\n(Mean)", "重命令 P95\n(Heavy P95)"]
    linux_s = [1805.7, 1122.7, 321.6]
    agent_s = [787.4, 304.9, 54.8]
    tags = ["快 2.3×\n(-56.4%)", "快 3.7×\n(-72.8%)", "快 5.9×\n(-83.0%)"]

    x = np.arange(len(metrics)) * 1.12
    w = 0.36
    b1 = ax_top.bar(x - w / 2 - 0.02, linux_s, width=w, color=RED, alpha=0.82, label="Linux 默认 (28/110 失败, 16 OOM)")
    b2 = ax_top.bar(x + w / 2 + 0.02, agent_s, width=w, color=TEAL, label="我们的系统 (0/110 失败, 0 OOM)")

    ax_top.set_ylim(0, 2260)
    for bar in b1:
        h = bar.get_height()
        ax_top.text(bar.get_x() + bar.get_width() / 2, h + 38, f"{h:.0f}s",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=RED)
    for bar, tag in zip(b2, tags):
        h = bar.get_height()
        ax_top.text(bar.get_x() + bar.get_width() / 2 + 0.02, h + 38, f"{h:.0f}s\n{tag}",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(metrics, fontsize=9.8, fontweight="bold")
    ax_top.set_ylabel("耗时 (秒，越低越好)")
    ax_top.set_title("110 路公开任务 · 20GB 紧内存硬顶 (无 swap)", fontsize=11.8, pad=8, color=NAVY)
    ax_top.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.8)

    # Bottom: Horizontal bar showing reliability & system pressure contrast
    p_labels = ["CPU 争抢压力 (%)", "任务失败率 (%)"]
    lin_p = [65.1, 25.5]
    agt_p = [8.6, 0.0]
    y = np.arange(len(p_labels))
    h_bar = 0.32
    ax_bot.barh(y + h_bar / 2, lin_p, height=h_bar, color=RED, alpha=0.82)
    ax_bot.barh(y - h_bar / 2, agt_p, height=h_bar, color=TEAL)
    ax_bot.set_xlim(0, 84)
    for yi, (lv, av) in enumerate(zip(lin_p, agt_p)):
        ax_bot.text(lv + 1.5, yi + h_bar / 2, f"Linux: {lv:.1f}%", va="center", ha="left",
                    fontsize=9.2, fontweight="bold", color=RED)
        lbl = f"我们: {av:.1f}% (0 失败 / 0 OOM)" if yi == 1 else f"我们: {av:.1f}% (-86.8%)"
        ax_bot.text(av + 1.5, yi - h_bar / 2, lbl, va="center", ha="left",
                    fontsize=9.2, fontweight="bold", color=TEAL)
    ax_bot.set_yticks(y)
    ax_bot.set_yticklabels(p_labels, fontsize=9.8, fontweight="bold")
    ax_bot.set_xlabel("百分比 (%)")

    fig.tight_layout(h_pad=1.3)
    fig.savefig(OUT / "chart_20g_tight_mem.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart_sustained96() -> None:
    """Slide 5 Right chart: 96-way sustained engineering stream (360 tasks/arm), V6.4 vs Linux."""
    fig, ax = plt.subplots(figsize=(5.85, 4.45))

    labels = [
        "整批吞吐\n(任务/分钟)",
        "整批总耗时\n(秒)",
        "长尾耗时 P95\n(秒)",
        "峰值进程数\n(个)",
        "峰值内存\n(GB)",
    ]
    linux_raw = [57.18, 374.6, 95.3, 4297, 19.50]
    agent_raw = [71.19, 300.9, 46.2, 2146, 16.71]
    linux_idx = [100.0] * len(labels)
    agent_idx = [a / l * 100.0 for a, l in zip(agent_raw, linux_raw)]
    lin_txt = ["57.2/min", "374.6s", "95.3s", "4,297", "19.5 GB"]
    agt_txt = ["71.2/min (+24.5%)", "300.9s (-19.7%)", "46.2s (-51.5%)", "2,146 (-50.1%)", "16.7 GB (-14.3%)"]

    y = np.arange(len(labels))[::-1]
    h = 0.34
    ax.barh(y + h / 2, linux_idx, height=h, color=SLATE, alpha=0.65, label="Linux 默认运行 (基准 100%)")
    colors_agt = [BLUE, TEAL, TEAL, TEAL, TEAL]
    ax.barh(y - h / 2, agent_idx, height=h, color=colors_agt, label="我们的系统 (吞吐越高越好 / 其余越低越好)")
    ax.axvline(100.0, color=SLATE, linestyle=":", linewidth=1.1, alpha=0.7)

    ax.set_xlim(0, 178)
    for yi, lv, av, lt, at, col in zip(y, linux_idx, agent_idx, lin_txt, agt_txt, colors_agt):
        ax.text(lv + 2.2, yi + h / 2, lt, va="center", ha="left", fontsize=9.2, color=SLATE, fontweight="bold")
        ax.text(av + 2.2, yi - h / 2, at, va="center", ha="left", fontsize=9.3, color=col, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.9, fontweight="bold")
    ax.set_xlabel("相对 Linux 基准比例 (%)")
    ax.set_title("96 路满载持续流（360 次任务闭环实测）", fontsize=11.8, pad=28, color=NAVY)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), frameon=False, fontsize=8.6, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "chart_sustained96.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    make_chart_predictor()
    make_chart_4mix_matrix()
    make_chart_20g_tight_mem()
    make_chart_sustained96()
    print("Generated 4 charts in", OUT)


if __name__ == "__main__":
    main()
