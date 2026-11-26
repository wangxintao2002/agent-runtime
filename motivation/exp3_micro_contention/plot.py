#!/usr/bin/env python3
"""Generate publication-grade Chinese figures (PNG 300 dpi + PDF) for Experiment 3."""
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
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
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


def plot_fig1_3c_scaling(summary: dict[str, Any], fig_dir: Path) -> None:
    """Fig 1: 3c Core Scaling Speedup (1->8c) vs CPU Consumption Inflation (Real 537 calls vs Controlled Parallel)."""
    rows = summary["3c"]["rows"]
    real_rows = [r for r in rows if r["kind"] == "real"]
    ctrl_rows = [r for r in rows if r["kind"] != "real"]
    ordered = real_rows + ctrl_rows
    y_pos = np.arange(len(ordered))
    labels = [r["label"] for r in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.2), sharey=True)
    h = 0.36

    # Panel (a): 1->8c Wall-Clock Speedup (uncapped 8c vs 8c_t1)
    sp_8c = [r["speedup_8c"] for r in ordered]
    sp_t1 = [r["speedup_8c_t1"] for r in ordered]
    cols_8c = [PALETTE["blue"] if r["kind"] == "real" else PALETTE["green"] for r in ordered]

    ax1.barh(y_pos - h / 2, sp_8c, height=h, color=cols_8c, alpha=0.92, label="8 核不限线程（蓝=真实轨迹 / 绿=受控对照）")
    ax1.barh(y_pos + h / 2, sp_t1, height=h, color=PALETTE["orange"], alpha=0.88, label="8 核 + 限 BLAS/OMP 线程=1")
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1, label="无加速参考线 (1.0×)")
    if real_rows and ctrl_rows:
        sep_y = len(real_rows) - 0.5
        ax1.axhline(sep_y, color="#555555", linestyle=":", linewidth=1.2)
        ax2.axhline(sep_y, color="#555555", linestyle=":", linewidth=1.2)

    xmax1 = max(max(sp_8c), max(sp_t1), 1.5) * 1.22
    for idx, (v8, vt) in enumerate(zip(sp_8c, sp_t1)):
        ax1.text(v8 + xmax1 * 0.012, idx - h / 2, f"{v8:.2f}×", va="center", ha="left", fontsize=7.6)
        ax1.text(vt + xmax1 * 0.012, idx + h / 2, f"{vt:.2f}×", va="center", ha="left", fontsize=7.6, color="#7a4f00")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, xmax1)
    ax1.set_xlabel("相对 1 核墙钟加速比 T(1核) / T(配置)（越高越快）")
    ax1.set_title("(a) 1→8 核墙钟加速比：真实高 CPU 调用 vs 受控并行对照")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel (b): CPU Consumption Inflation Ratio CPU(cfg) / CPU(1c)
    inf_8c = [r["cpu_infl_8c"] for r in ordered]
    inf_t1 = [r["cpu_infl_8c_t1"] for r in ordered]

    ax2.barh(y_pos - h / 2, inf_8c, height=h, color=PALETTE["red"], alpha=0.88, label="8 核不限线程 CPU 膨胀倍数")
    ax2.barh(y_pos + h / 2, inf_t1, height=h, color=PALETTE["sky"], alpha=0.92, label="8 核 + 限线程=1 CPU 膨胀倍数")
    ax2.axvline(1.0, color="#333333", linestyle="--", linewidth=1.1, label="零额外 CPU 开销 (1.0×)")

    xmax2 = max(max(inf_8c), max(inf_t1), 1.5) * 1.22
    for idx, (v8, vt) in enumerate(zip(inf_8c, inf_t1)):
        ax2.text(v8 + xmax2 * 0.012, idx - h / 2, f"{v8:.2f}×", va="center", ha="left", fontsize=7.6, color="#8a2c00")
        ax2.text(vt + xmax2 * 0.012, idx + h / 2, f"{vt:.2f}×", va="center", ha="left", fontsize=7.6, color="#1a5c85")

    ax2.set_xlim(0, xmax2)
    ax2.set_xlabel("相对 1 核总 CPU 消耗倍数 CPU(配置) / CPU(1核)（越低越省算力）")
    ax2.set_title("(b) 8 核下的 CPU 消耗膨胀与限线程节流效果")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_3c_core_scaling_and_cpu_inflation")


def plot_fig2_3a_contention(summary: dict[str, Any], fig_dir: Path) -> None:
    """Fig 2: 3a Fixed 8-Core Concurrent Heavy Contention (Real Heavy Batch & True-Parallel Batch)."""
    batches = summary["3a"]["batches"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    pol_labels = {
        "os_shared_uncapped": "OS 共享\n(不限线程)",
        "shared_tcap1": "8核共享\n(限线程=1)",
        "cap_k2_uncapped": "限并发 K=2\n(不限线程)",
        "slot_k4_iso_tcap1": "4槽×2核隔离\n(限线程=1)",
        "slot_k2_c4_t4": "2槽×4核隔离\n(线程=4)",
        "slot_k4_c2_t2": "4槽×2核隔离\n(线程=2)",
    }

    for ax, bkey, title in [
        (ax1, "real_heavy_batch", "(a) 真实重调用 8 并发批次（固定 8 物理核）"),
        (ax2, "ctrl_parallel_batch", "(b) 受控真并行 8 并发批次（固定 8 物理核）"),
    ]:
        b = batches[bkey]
        pols = b["policy_order"]
        x = np.arange(len(pols))
        w = 0.26
        ms = [b["policies"][p]["makespan_mean_s"] for p in pols]
        cm = [b["policies"][p]["call_total_mean_s"] for p in pols]
        p95 = [b["policies"][p]["call_total_p95_s"] for p in pols]
        cpus = [b["policies"][p]["total_cpu_mean_s"] for p in pols]

        ax.bar(x - w, ms, width=w, color=PALETTE["blue"], label="批次总完成 Makespan (s)")
        ax.bar(x, cm, width=w, color=PALETTE["sky"], label="单调用均值耗时 (s)")
        ax.bar(x + w, p95, width=w, color=PALETTE["red"], alpha=0.88, label="单调用 P95 耗时 (s)")

        ymax = max(max(ms), max(p95)) * 1.44
        for i in range(len(pols)):
            ax.text(i - w, ms[i] + ymax * 0.014, f"{ms[i]:.1f}s", ha="center", va="bottom", fontsize=7.6)
            ax.text(i, cm[i] + ymax * 0.014, f"{cm[i]:.1f}s", ha="center", va="bottom", fontsize=7.6)
            ax.text(i + w, p95[i] + ymax * 0.014, f"{p95[i]:.1f}s", ha="center", va="bottom", fontsize=7.6)
            # Annotate total CPU burned cleanly below the top-center horizontal legend
            ax.text(
                i, ymax * 0.81, f"总CPU\n{cpus[i]:.0f}s",
                ha="center", va="center", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.22", fc="#f7f9fb", ec="#b0bec5", alpha=0.94),
            )

        ax.set_xticks(x)
        ax.set_xticklabels([pol_labels.get(p, p) for p in pols], fontsize=8.4)
        ax.set_ylabel("时间 (s)")
        ax.set_ylim(0, ymax)
        ax.set_title(title)
        ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=7.7)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_3a_concurrent_contention")


def plot_fig3_3b_hol(summary: dict[str, Any], fig_dir: Path) -> None:
    """Fig 3: 3b Fixed 4-Core Head-of-Line Blocking vs Pre-Exec Light/Heavy Split."""
    s3b = summary["3b"]
    pols = s3b["policy_order"]
    p_lbls = {
        "os_shared": "OS 共享\n(4核无控)",
        "fifo_cap_k2": "全局 FIFO\n限并发 K=2",
        "split_cap_shared": "执行前分流\n(重K=2/4核共享)",
        "split_iso_tcap": "执行前分流+隔离\n(1轻+3重t=1)",
    }

    x = np.arange(len(pols))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Panel (a): Light-call mean (stacked Wait + Exec) and P95 latency (ms)
    l_wait = [s3b["policies"][p]["light_wait_mean_ms"] for p in pols]
    l_exec = [s3b["policies"][p]["light_exec_mean_ms"] for p in pols]
    l_mean = [s3b["policies"][p]["light_mean_ms"] for p in pols]
    l_p95 = [s3b["policies"][p]["light_p95_ms"] for p in pols]

    w = 0.34
    ax1.bar(x - w / 2, l_exec, width=w, color=PALETTE["blue"], label="轻调用均值：执行时间 (ms)")
    ax1.bar(x - w / 2, l_wait, bottom=l_exec, width=w, color=PALETTE["orange"], label="轻调用均值：排队等待 (ms)")
    ax1.bar(x + w / 2, l_p95, width=w, color=PALETTE["red"], alpha=0.88, label="轻调用 P95 端到端时延 (ms)")

    ymax1 = max(max(l_p95), max(l_mean)) * 1.24
    for i in range(len(pols)):
        ax1.text(i - w / 2, l_mean[i] + ymax1 * 0.018, f"{l_mean[i]:.0f}", ha="center", va="bottom", fontsize=7.8)
        ax1.text(i + w / 2, l_p95[i] + ymax1 * 0.018, f"{l_p95[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([p_lbls.get(p, p) for p in pols], fontsize=8.4)
    ax1.set_ylabel("轻调用时延 (ms，越低越好)")
    ax1.set_ylim(0, ymax1)
    ax1.set_title("(a) 固定 4 核混合流：80% 真实轻调用时延与队头阻塞")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.9)

    # Panel (b): Heavy-call mean/P95 and total makespan (s)
    h_mean = [s3b["policies"][p]["heavy_mean_s"] for p in pols]
    h_p95 = [s3b["policies"][p]["heavy_p95_s"] for p in pols]
    mspan = [s3b["policies"][p]["makespan_mean_s"] for p in pols]
    wb = 0.26

    ax2.bar(x - wb, h_mean, width=wb, color=PALETTE["sky"], label="重调用均值耗时 (s)")
    ax2.bar(x, h_p95, width=wb, color=PALETTE["purple"], label="重调用 P95 耗时 (s)")
    ax2.bar(x + wb, mspan, width=wb, color=PALETTE["green"], label="整体批次 Makespan (s)")

    ymax2 = max(max(mspan), max(h_p95)) * 1.26
    for i in range(len(pols)):
        ax2.text(i - wb, h_mean[i] + ymax2 * 0.015, f"{h_mean[i]:.1f}s", ha="center", va="bottom", fontsize=7.6)
        ax2.text(i, h_p95[i] + ymax2 * 0.015, f"{h_p95[i]:.1f}s", ha="center", va="bottom", fontsize=7.6)
        ax2.text(i + wb, mspan[i] + ymax2 * 0.015, f"{mspan[i]:.1f}s", ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels([p_lbls.get(p, p) for p in pols], fontsize=8.4)
    ax2.set_ylabel("时间 (s)")
    ax2.set_ylim(0, ymax2)
    ax2.set_title("(b) 重调用时延与整体 Makespan（验证轻调用保护无损吞吐）")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.9)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_3b_hol_blocking_and_split")


def plot_fig4_3b_cdf(summary: dict[str, Any], fig_dir: Path) -> None:
    """Fig 4: Full ECDF of real light-call end-to-end latencies across the 4 policies (log x-axis)."""
    s3b = summary["3b"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))

    styles = {
        "os_shared": ("OS 共享 (4核无控)", PALETTE["gray"], "--", 2.0),
        "fifo_cap_k2": ("全局 FIFO 限并发 K=2 (严重 HOL 阻塞)", PALETTE["red"], "-.", 2.2),
        "split_cap_shared": ("执行前轻重分流 (4核共享)", PALETTE["blue"], "-", 2.1),
        "split_iso_tcap": ("执行前分流 + 1核快车道 + 重队限线程", PALETTE["green"], "-", 2.4),
    }

    for p in s3b["policy_order"]:
        vals = np.sort(np.array(s3b["policies"][p]["light_totals_ms"], dtype=float))
        ys = np.arange(1, len(vals) + 1) / len(vals) * 100.0
        lbl, col, ls, lw = styles[p]
        p95 = s3b["policies"][p]["light_p95_ms"]
        ax.plot(vals, ys, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (P95={p95:.0f} ms)")

    ax.axhline(95.0, color="#444444", linestyle=":", linewidth=1.1, label="P95 参考线")
    ax.set_xscale("log")
    ax.set_xlabel("真实轻调用端到端时延（排队 + 执行，ms，对数刻度）")
    ax.set_ylabel("累计分布百分比 ECDF (%)")
    ax.set_ylim(0, 103)
    ax.set_title("固定 4 核混合到达流：40 次真实轻调用端到端时延分布（3 轮聚合）")
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.48), frameon=True, framealpha=0.96, fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_3b_light_latency_cdf")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", type=Path, required=True)
    args = p.parse_args()

    setup_style()
    summary = json.loads((args.in_dir / "summary.json").read_text(encoding="utf-8"))
    fig_dir = args.in_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if "3c" in summary:
        plot_fig1_3c_scaling(summary, fig_dir)
    if "3a" in summary:
        plot_fig2_3a_contention(summary, fig_dir)
    if "3b" in summary:
        plot_fig3_3b_hol(summary, fig_dir)
        plot_fig4_3b_cdf(summary, fig_dir)
    print(f"Generated Experiment 3 figures (PNG + PDF) in {fig_dir}")


if __name__ == "__main__":
    main()
