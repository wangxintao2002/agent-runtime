#!/usr/bin/env python3
"""Generate publication-grade figures (PNG 300 dpi + PDF) for Experiment 2."""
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
    "qa": "#E69F00",
    "bcb": "#009E73",
    "swe": "#0072B2",
    "shared": "#5D6D7E",
    "cap": "#8E44AD",
    "accent": "#D55E00",
}

REGIME_SHORT = {
    "qa_dominant": "场景 A: 检索主导\n(70% QA / 15% BCB / 15% SWE)",
    "balanced": "场景 B: 均衡混合\n(35% QA / 35% BCB / 30% SWE)",
    "code_dominant": "场景 C: 代码主导\n(5% QA / 60% BCB / 35% SWE)",
}

POLICY_SHORT = {
    "shared_6": "OS共享\n6核",
    "shared_6_cap3": "共享+全局\n限并发K=3",
    "shared_6_cap4": "共享+全局\n限并发K=4",
    "shared_6_cap6": "共享+全局\n限并发K=6",
    "equal_2_2_2": "静态均分\n2:2:2",
    "qa_heavy_4_1_1": "偏检索\n4:1:1",
    "bcb_heavy_1_4_1": "偏BCB\n1:4:1",
    "swe_heavy_1_1_4": "偏SWE\n1:1:4",
    "code_heavy_1_3_2": "偏双代码\n1:3:2",
    "shared_12": "OS共享\n12核",
    "shared_12_cap4": "共享+全局\n限并发K=4",
    "shared_12_cap8": "共享+全局\n限并发K=8",
    "equal_4_4_4": "静态均分\n4:4:4",
    "qa_heavy_8_2_2": "偏检索\n8:2:2",
    "bcb_heavy_2_8_2": "偏BCB\n2:8:2",
    "swe_heavy_2_2_8": "偏SWE\n2:2:8",
    "code_heavy_2_5_5": "偏双代码\n2:5:5",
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
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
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


def plot_fig1_drift_heatmap(summary: dict[str, Any], fig_dir: Path) -> None:
    """Fig 1: Static Allocation Drift Matrix (relative overhead vs regime-optimal static partition)."""
    regimes = summary["regimes"]
    policies = summary["policies"]
    cells = summary["cells"]

    mat_tool = np.zeros((len(regimes), len(policies)))
    mat_rel = np.zeros((len(regimes), len(policies)))
    mat_resp = np.zeros((len(regimes), len(policies)))

    for ri, r in enumerate(regimes):
        static_vals = [
            cells[r][p]["overall"]["mean_tool_total_s"]["mean"]
            for p in summary["static_policies"]
            if cells[r][p]["overall"]["mean_tool_total_s"]["mean"] is not None
        ]
        best_static = min(static_vals) if static_vals else 1.0
        for pi, pol in enumerate(policies):
            tv = cells[r][pol]["overall"]["mean_tool_total_s"]["mean"] or 0.0
            rv = cells[r][pol]["overall"]["mean_response_s"]["mean"] or 0.0
            mat_tool[ri, pi] = tv
            mat_resp[ri, pi] = rv
            mat_rel[ri, pi] = (tv / best_static - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Heatmap of relative local tool latency overhead vs per-regime best static partition
    vmax = max(35.0, float(np.percentile(mat_rel, 95)))
    im = ax1.imshow(mat_rel, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=vmax)
    for ri in range(len(regimes)):
        best_pol = summary["drift_analysis"]["mean_tool_total_s"]["best_per_regime"].get(regimes[ri], {}).get("policy")
        for pi, pol in enumerate(policies):
            val = mat_tool[ri, pi]
            rel = mat_rel[ri, pi]
            is_star = (pol == best_pol)
            txt = f"{val:.1f}s\n({'★最优' if is_star else f'{rel:+.0f}%'})"
            color = "white" if rel > vmax * 0.58 else "#111111"
            ax1.text(pi, ri, txt, ha="center", va="center", fontsize=8.3,
                     fontweight="bold" if is_star else "normal", color=color)
            if is_star:
                rect = plt.Rectangle((pi - 0.48, ri - 0.48), 0.96, 0.96, fill=False, edgecolor="#0055A4", linewidth=2.4)
                ax1.add_patch(rect)

    ax1.set_xticks(np.arange(len(policies)))
    ax1.set_xticklabels([POLICY_SHORT.get(p, p) for p in policies], fontsize=8.5)
    ax1.set_yticks(np.arange(len(regimes)))
    ax1.set_yticklabels([REGIME_SHORT.get(r, r) for r in regimes], fontsize=8.6)
    ax1.grid(False)
    ncores = len(summary["cpus"])
    cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cbar.set_label("相对本场景最优静态配比的本地工具耗时增量 (%)")
    ax1.set_title(f"(a) {ncores} 核受限场景下的最优静态分配漂移矩阵（★ 为场景最优静态）")

    # Panel (b): Overall End-to-End Mean Response comparison across key strategies
    preferred = (
        "shared_6", "shared_6_cap4", "equal_2_2_2", "qa_heavy_4_1_1", "bcb_heavy_1_4_1", "code_heavy_1_3_2",
        "shared_12", "shared_12_cap4", "equal_4_4_4", "qa_heavy_8_2_2", "bcb_heavy_2_8_2", "code_heavy_2_5_5",
    )
    show_pols = [p for p in preferred if p in policies][:6]
    x = np.arange(len(regimes))
    w = 0.8 / max(1, len(show_pols))
    colors = ["#5D6D7E", "#8E44AD", "#2E86C1", "#E69F00", "#009E73", "#D55E00"]
    for idx, pol in enumerate(show_pols):
        means = [cells[r][pol]["overall"]["mean_response_s"]["mean"] or 0.0 for r in regimes]
        stds = [cells[r][pol]["overall"]["mean_response_s"]["std"] or 0.0 for r in regimes]
        offset = (idx - (len(show_pols) - 1) / 2.0) * w
        ax2.bar(x + offset, means, width=w * 0.92, yerr=stds, capsize=2, color=colors[idx % len(colors)],
                alpha=0.9, label=POLICY_SHORT.get(pol, pol).replace("\n", " "))

    ax2.set_xticks(x)
    ax2.set_xticklabels([r.replace("_", "\n") for r in regimes], fontsize=9.0)
    ax2.set_ylabel("整体平均端到端响应时间 (s)")
    ymax_b = max(
        (cells[r][pol]["overall"]["mean_response_s"]["mean"] or 0.0) + (cells[r][pol]["overall"]["mean_response_s"]["std"] or 0.0)
        for r in regimes for pol in show_pols
    )
    ax2.set_ylim(0, ymax_b * 1.18)
    ax2.set_title("(b) 不同策略在三类负载配比下的端到端均值对比")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.8, ncol=2)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_static_allocation_drift")


def plot_fig2_family_tradeoff(summary: dict[str, Any], fig_dir: Path) -> None:
    """Fig 2: Per-family local tool latency across policies in each regime (showing zero-sum trade-off)."""
    regimes = summary["regimes"]
    policies = summary["policies"]
    cells = summary["cells"]

    fig, axes = plt.subplots(1, len(regimes), figsize=(14.0, 4.5), sharey=False)
    if len(regimes) == 1:
        axes = [axes]

    x = np.arange(len(policies))
    w = 0.26
    for ax, r in zip(axes, regimes):
        qa_v = [cells[r][p]["by_family"]["qa"]["mean_tool_total_s"]["mean"] or 0.0 for p in policies]
        bcb_v = [cells[r][p]["by_family"]["bcb"]["mean_tool_total_s"]["mean"] or 0.0 for p in policies]
        swe_v = [cells[r][p]["by_family"]["swe"]["mean_tool_total_s"]["mean"] or 0.0 for p in policies]

        ax.bar(x - w, qa_v, width=w, color=PALETTE["qa"], label="HotpotQA (检索)")
        ax.bar(x, bcb_v, width=w, color=PALETTE["bcb"], label="BigCodeBench (计算)")
        ax.bar(x + w, swe_v, width=w, color=PALETTE["swe"], label="SWE-rebench (修复)")

        ax.set_xticks(x)
        ax.set_xticklabels([POLICY_SHORT.get(p, p) for p in policies], fontsize=7.6)
        ax.set_title(REGIME_SHORT.get(r, r), fontsize=9.8)
        ax.set_ylabel("单任务本地工具总耗时 (排队+执行, s)")
        if ax is axes[0]:
            ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.2)

    ncores = len(summary["cpus"])
    fig.suptitle(f"图 2：{ncores} 核受限混跑下各任务家族本地工具耗时对比（单规则与静态偏斜配比均存在“顾此失彼”）", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_per_family_tradeoff")


def plot_fig3_mechanism_psi_and_retrieval(summary: dict[str, Any], fig_dir: Path) -> None:
    """Fig 3: Root cause evidence — Per-group CPU PSI pressure & Retrieval service P95 latency."""
    regimes = summary["regimes"]
    policies = summary["policies"]
    cells = summary["cells"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5))

    # Panel (a): Shared retrieval service P95 latency across policies & regimes
    x = np.arange(len(policies))
    w = 0.25
    r_colors = {"qa_dominant": "#E69F00", "balanced": "#0072B2", "code_dominant": "#009E73"}
    for idx, r in enumerate(regimes):
        vals = [cells[r][p]["retrieval_p95_s"]["mean"] or 0.0 for p in policies]
        offset = (idx - (len(regimes) - 1) / 2.0) * w
        ax1.bar(x + offset, vals, width=w * 0.92, color=r_colors.get(r, "#555555"), alpha=0.9, label=r)
    ax1.set_xticks(x)
    ax1.set_xticklabels([POLICY_SHORT.get(p, p) for p in policies], fontsize=8.0)
    ax1.set_ylabel("共享检索服务 P95 单次查询时延 (s)")
    ax1.set_title("(a) 共享 BM25/FAISS 检索服务 P95 时延随配比剧烈变化")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.5)

    # Panel (b): Per-group CPU PSI (some fraction) in balanced regime across policies
    target_r = "balanced" if "balanced" in regimes else regimes[0]
    qa_psi = [(cells[target_r][p]["cgroup_groups"]["qa"]["cpu_psi_some_frac"]["mean"] or 0.0) * 100 for p in policies]
    bcb_psi = [(cells[target_r][p]["cgroup_groups"]["bcb"]["cpu_psi_some_frac"]["mean"] or 0.0) * 100 for p in policies]
    swe_psi = [(cells[target_r][p]["cgroup_groups"]["swe"]["cpu_psi_some_frac"]["mean"] or 0.0) * 100 for p in policies]

    ax2.bar(x - w, qa_psi, width=w, color=PALETTE["qa"], label="QA 组 CPU PSI")
    ax2.bar(x, bcb_psi, width=w, color=PALETTE["bcb"], label="BCB 组 CPU PSI")
    ax2.bar(x + w, swe_psi, width=w, color=PALETTE["swe"], label="SWE 组 CPU PSI")
    ax2.set_xticks(x)
    ax2.set_xticklabels([POLICY_SHORT.get(p, p) for p in policies], fontsize=8.0)
    ax2.set_ylabel("任务组 CPU PSI (some) 占执行窗口比例 (%)")
    ax2.set_title(f"(b) 场景 {target_r} 下各任务组 cgroup CPU 争抢压力信号")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_psi_and_retrieval_bottleneck")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep-dir", type=Path, required=True)
    args = p.parse_args()

    setup_style()
    summary = json.loads((args.sweep_dir / "summary.json").read_text(encoding="utf-8"))
    fig_dir = args.sweep_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_drift_heatmap(summary, fig_dir)
    plot_fig2_family_tradeoff(summary, fig_dir)
    plot_fig3_mechanism_psi_and_retrieval(summary, fig_dir)
    print(f"Generated 3 figures (PNG + PDF) in {fig_dir}")


if __name__ == "__main__":
    main()
