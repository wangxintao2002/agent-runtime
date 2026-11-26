#!/usr/bin/env python3
"""Generate publication-grade figures (PNG 300 dpi + vector PDF) for Experiment 1."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# Colorblind-safe academic palette (Okabe-Ito inspired)
PALETTE = {
    "swe": "#0072B2",          # Deep blue
    "hotpotqa": "#E69F00",     # Amber orange
    "bigcodebench": "#009E73", # Teal green
    "all": "#222222",          # Charcoal
    "accent": "#D55E00",       # Vermilion
    "purple": "#CC79A7",       # Muted purple
    "gray": "#7F8C8D",
    "light_gray": "#D5DBDB",
}

CMD_LABELS_ZH = {
    "test_runner": "Bash:测试/校验",
    "search_service": "Bash:共享检索",
    "python_exec": "Bash:Python计算",
    "shell_inspect": "Bash:轻量检查",
    "shell_other": "Bash:其他",
    "read": "Read",
    "write": "Write",
    "edit": "Edit",
    "grep": "Grep",
    "glob": "Glob",
}

FAMILY_SHORT = {
    "swe": "SWE-rebench\n(代码修复)",
    "hotpotqa": "HotpotQA\n(检索问答)",
    "bigcodebench": "BigCodeBench\n(代码生成)",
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
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(v: str | None) -> float | None:
    if v is None or v == "":
        return None
    return float(v)


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_macro(summary: dict[str, Any], series_path: Path, fig_dir: Path) -> None:
    """Fig 1: Macro burstiness (537-task 1s CPU timeline) + Per-family phase breakdown."""
    has_macro = summary.get("macro_burst") is not None and series_path.exists()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.48, 1.0]})

    # Panel (a): 537-task 1-second CPU timeline & active agents
    if has_macro:
        mb = summary["macro_burst"]
        series = json.loads(series_path.read_text(encoding="utf-8"))
        t = np.array([float(s["t_s"]) for s in series])
        agent_cpu = np.array([float(s["agent_tools_cpu_s"]) for s in series])
        ret_cpu = np.array([float(s["retrieval_cpu_s"]) for s in series])
        total_cpu = np.array([float(s["experiment_cpu_s"]) for s in series])
        active = np.array([float(s["active_agent_s"]) for s in series])

        ax1.fill_between(t, 0, agent_cpu, color=PALETTE["swe"], alpha=0.68, label="Agent与工具进程 CPU")
        ax1.fill_between(t, agent_cpu, agent_cpu + ret_cpu, color=PALETTE["hotpotqa"], alpha=0.88, label="共享检索服务 CPU")
        ax1.fill_between(
            t, agent_cpu + ret_cpu, total_cpu, color=PALETTE["light_gray"], alpha=0.92, label="回放/框架/观测开销"
        )
        mean_cpu = float(mb["mean_cpu_cores"])
        peak_cpu = float(mb["peak_1s_cpu_cores"])
        ax1.axhline(mean_cpu, color=PALETTE["accent"], linestyle="--", linewidth=1.6, label=f"全程均值 ({mean_cpu:.1f} 核)")
        ax1.axhline(128, color="#444444", linestyle=":", linewidth=1.2, label="宿主机上限 (128 核)")

        peak_idx = int(np.argmax(total_cpu))
        ax1.annotate(
            f"1s 峰值 {peak_cpu:.1f} 核 (峰均比 {peak_cpu/mean_cpu:.2f}×)\n>115 核持续 {mb['full_seconds_above_cpu_cores'].get('115', 0)}s",
            xy=(t[peak_idx], total_cpu[peak_idx]),
            xytext=(92, 86),
            arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.3, connectionstyle="arc3,rad=-0.12"),
            fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=PALETTE["accent"], alpha=0.95),
        )

        ax1_r = ax1.twinx()
        ax1_r.plot(t, active, color="#111111", linewidth=1.35, alpha=0.85, linestyle="-.", label="活跃 Agent 数")
        ax1_r.set_ylabel("同时活跃 Agent 数 (个)", color="#222222")
        ax1_r.set_ylim(0, 560)
        ax1_r.spines["top"].set_visible(False)
        ax1_r.grid(False)

        ax1.set_xlabel("实验执行窗口时间 (s)")
        ax1.set_ylabel("每秒 CPU 消耗 (逻辑核)")
        ax1.set_ylim(0, 144)
        ax1.set_xlim(0, max(t) if len(t) else 370)
        ax1.set_title("(a) 537 任务并发窗口：平均占用低、瞬时满载突发")

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)
    else:
        ax1.text(0.5, 0.5, "未提供宏观并发窗口数据", ha="center", va="center")
        ax1.set_title("(a) 宏观并发 CPU 时间线")

    # Panel (b): Per-family phase wall-time breakdown
    bf = summary["by_family"]
    fams = [f for f in ("swe", "hotpotqa", "bigcodebench") if f in bf]
    x = np.arange(len(fams))
    model_pct = np.array([bf[f]["phase_wall_share_pct"]["model_only"] for f in fams])
    tool_pct = np.array([bf[f]["phase_wall_share_pct"]["tool_only"] for f in fams])
    ov_other_pct = np.array([
        bf[f]["phase_wall_share_pct"]["overlap"] + bf[f]["phase_wall_share_pct"]["other"] for f in fams
    ])

    w = 0.50
    ax2.bar(x, model_pct, width=w, color="#5DADE2", label="等待远端模型 (Model)")
    ax2.bar(x, tool_pct, width=w, bottom=model_pct, color=PALETTE["accent"], label="本地工具执行 (Tool)")
    ax2.bar(x, ov_other_pct, width=w, bottom=model_pct + tool_pct, color="#BDC3C7", label="重叠与其他")

    for i, f in enumerate(fams):
        ax2.text(i, model_pct[i] / 2, f"{model_pct[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax2.text(
            i,
            model_pct[i] + tool_pct[i] / 2,
            f"{tool_pct[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.8,
        )
        med_wall = bf[f]["wall_s"]["p50"]
        med_cpu = bf[f]["mean_cpu_cores_per_task"]["p50"]
        ax2.text(
            i, 102.2, f"P50={med_wall:.1f}s\n均耗{med_cpu:.2f}核",
            ha="center", va="bottom", fontsize=8.4, color="#333333"
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{FAMILY_SHORT.get(f, f)}\nn={bf[f]['task_count']}" for f in fams], fontsize=8.8)
    ax2.set_ylabel("单任务墙钟时间占比 (%)")
    ax2.set_ylim(0, 120)
    ax2.set_title("(b) 三类真实负载阶段占比（长等待+短突发）")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_macro_burst_and_phases")


def plot_fig2_duration_cdf_and_pareto(summary: dict[str, Any], calls: list[dict[str, str]], fig_dir: Path) -> None:
    """Fig 2: Log-scale ECDF of tool call duration + Pareto concentration across tiers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"width_ratios": [1.1, 1.05]})

    # Panel (a): ECDF of tool call duration
    ax1.axvspan(0.1, 0.5, color="#FDEBD0", alpha=0.62, label="典型反馈采样/收敛窗口 (0.1–0.5s)")
    for t_mark in (0.5, 1.0, 5.0):
        ax1.axvline(t_mark, color="#888888", linestyle=":", linewidth=1.0)

    order = [
        ("all", f"全部调用 (N={len(calls)})", PALETTE["all"], 2.3, "-"),
        ("swe", "SWE-rebench", PALETTE["swe"], 1.8, "--"),
        ("hotpotqa", "HotpotQA", PALETTE["hotpotqa"], 1.8, "-."),
        ("bigcodebench", "BigCodeBench", PALETTE["bigcodebench"], 1.8, ":"),
    ]
    for fam, label, color, lw, ls in order:
        durs = np.array(
            sorted(
                max(float(c["duration_s"]), 1e-3)
                for c in calls
                if fam == "all" or c["family"] == fam
            )
        )
        if len(durs) == 0:
            continue
        y = np.arange(1, len(durs) + 1) / len(durs) * 100.0
        ax1.plot(durs, y, label=label, color=color, linewidth=lw, linestyle=ls)

    rcdf = summary["reactive_duration_cdf"]["all"]
    ax1.annotate(
        f"{rcdf['lt_0.5s_pct']:.1f}% 调用 < 0.5s\n{rcdf['lt_1s_pct']:.1f}% 调用 < 1.0s",
        xy=(0.5, rcdf["lt_0.5s_pct"]),
        xytext=(0.006, 85),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.15, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#444444", alpha=0.94),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(0.004, max(float(c["duration_s"]) for c in calls) * 1.6)
    ax1.set_ylim(0, 104)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}s"))
    ax1.set_xlabel("单次工具调用执行时长（对数坐标）")
    ax1.set_ylabel("累计分布百分比 CDF (%)")
    ax1.set_title("(a) 6,069 次真实工具调用时长分布（重尾且短调用占主导）")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.1)

    # Panel (b): Pareto concentration across 5 duration tiers
    pf = summary["pareto_fine"]
    tiers = [r["tier"] for r in pf]
    call_sh = np.array([r["call_share_pct"] for r in pf])
    wall_sh = np.array([r["wall_share_pct"] for r in pf])
    cpu_sh = np.array([r["cpu_share_pct"] for r in pf])

    x = np.arange(len(tiers))
    w = 0.27
    b1 = ax2.bar(x - w, call_sh, width=w, color="#5DADE2", label="调用次数占比 (%)")
    b2 = ax2.bar(x, wall_sh, width=w, color=PALETTE["hotpotqa"], label="总工具墙钟耗时占比 (%)")
    b3 = ax2.bar(x + w, cpu_sh, width=w, color=PALETTE["accent"], label="可归因总 CPU 消耗占比 (%)")

    for bi, bars in enumerate((b1, b2, b3)):
        for ti, bar in enumerate(bars):
            h = bar.get_height()
            if h >= 0.3:
                # Slight vertical stagger on tight middle tier 0.5-1s so labels never collide
                dy = 0.9 if not (ti == 2 and bi == 1) else 3.2
                lbl = f"{h:.1f}" if h >= 1.0 else f"{h:.1f}"
                ax2.text(
                    bar.get_x() + bar.get_width() / 2, h + dy, f"{lbl}%",
                    ha="center", va="bottom", fontsize=7.4, color="#222222"
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers, fontsize=9.2)
    ax2.set_xlabel("单次工具调用时长分档")
    ax2.set_ylabel("占全量工具百分比 (%)")
    ax2.set_ylim(0, max(max(call_sh), max(wall_sh), max(cpu_sh)) * 1.32)
    ax2.set_title("(b) 帕累托集中度：22.4% 中重调用占 73.6% 耗时与 82.7% CPU")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_tool_duration_cdf_and_pareto")


def plot_fig3_heterogeneity(summary: dict[str, Any], tasks: list[dict[str, str]], calls: list[dict[str, str]], fig_dir: Path) -> None:
    """Fig 3: Within-tool / Bash-subcommand duration spread + Within-session span ratio."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel (a): Horizontal log-scale boxplot for Bash overall + Bash subcommands + other tools
    groups: list[tuple[str, list[float], str]] = []
    bash_all = [max(float(c["duration_s"]), 1e-3) for c in calls if c["tool_name"] == "Bash"]
    groups.append((f"Bash 全量 (n={len(bash_all)})", bash_all, "#34495E"))

    sub_order = ["test_runner", "python_exec", "search_service", "shell_inspect", "read", "write", "edit", "grep"]
    for cc in sub_order:
        vals = [max(float(c["duration_s"]), 1e-3) for c in calls if c["cmd_class"] == cc]
        if len(vals) < 10:
            continue
        col = PALETTE["accent"] if cc in ("test_runner", "python_exec") else (
            PALETTE["hotpotqa"] if cc == "search_service" else (
                PALETTE["swe"] if cc == "shell_inspect" else PALETTE["bigcodebench"]
            )
        )
        groups.append((f"{CMD_LABELS_ZH.get(cc, cc)} (n={len(vals)})", vals, col))

    groups.reverse()
    y_pos = np.arange(len(groups))
    bp = ax1.boxplot(
        [g[1] for g in groups],
        positions=y_pos,
        orientation="horizontal",
        widths=0.58,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="white", linewidth=1.8),
        whiskerprops=dict(color="#444444", linewidth=1.1),
        capprops=dict(color="#444444", linewidth=1.1),
    )
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.84)
        patch.set_edgecolor("#222222")

    for idx, (_, vals, col) in enumerate(groups):
        p99 = float(np.percentile(vals, 99))
        mx = float(np.max(vals))
        ax1.scatter([p99], [idx], color=col, edgecolor="#111111", marker="D", s=26, zorder=5,
                    label="P99 尾时延" if idx == len(groups) - 1 else None)
        ax1.scatter([mx], [idx], color="#111111", marker="x", s=24, zorder=5,
                    label="最大值 Max" if idx == len(groups) - 1 else None)

    ax1.axhline(len(groups) - 1.5, color="#888888", linestyle="--", linewidth=1.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([g[0] for g in groups], fontsize=8.8)
    ax1.set_xscale("log")
    ax1.set_xlim(0.005, max(bash_all) * 2.5)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}s"))
    ax1.set_xlabel("单次调用执行时长（对数坐标；箱体 P25–P75，须 P5–P95）")
    ax1.set_title("(a) 同工具名跨 3 个数量级 vs 执行前子命令区分力")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.4)

    # Panel (b): Within-session max/min duration span ratio CDF by family
    for fam, label, color, lw, ls in [
        ("all", "全部会话 (n=537)", PALETTE["all"], 2.3, "-"),
        ("swe", "SWE-rebench", PALETTE["swe"], 1.8, "--"),
        ("hotpotqa", "HotpotQA", PALETTE["hotpotqa"], 1.8, "-."),
        ("bigcodebench", "BigCodeBench", PALETTE["bigcodebench"], 1.8, ":"),
    ]:
        ratios = sorted(
            float(t["tool_duration_span_ratio"])
            for t in tasks
            if t["tool_duration_span_ratio"] != "" and (fam == "all" or t["family"] == fam)
        )
        if not ratios:
            continue
        arr = np.array(ratios)
        y = np.arange(1, len(arr) + 1) / len(arr) * 100.0
        ax2.plot(arr, y, label=label, color=color, linewidth=lw, linestyle=ls)

    all_med = summary["by_family"]["all"]["within_session_span_ratio"]["p50"]
    all_p90 = summary["by_family"]["all"]["within_session_span_ratio"]["p90"]
    ax2.axvline(all_med, color=PALETTE["accent"], linestyle=":", linewidth=1.2)
    ax2.annotate(
        f"单会话内工具跨度\nP50 = {all_med:.1f}×\nP90 = {all_p90:.1f}×",
        xy=(all_med, 50),
        xytext=(2.2, 68),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.2, connectionstyle="arc3,rad=0.12"),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=PALETTE["accent"], alpha=0.94),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(1, 5000)
    ax2.set_ylim(0, 103)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}×" if v >= 1 else f"{v:g}×"))
    ax2.set_xlabel("同一 Agent 会话内 最长/最短 工具耗时倍率（对数坐标）")
    ax2.set_ylabel("会话累计百分比 CDF (%)")
    ax2.set_title("(b) 单会话内部剧烈轻重切换（不能按 Agent 静态配额）")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.4)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_within_tool_and_session_heterogeneity")


def plot_fig4_resource_footprint(summary: dict[str, Any], calls: list[dict[str, str]], fig_dir: Path) -> None:
    """Fig 4: Multi-dimensional resource footprint (duration vs peak cores + PIDs/memory burst by class)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.12, 1.05]})

    # Panel (a): Scatter duration vs peak_50ms_cores for non-overlapping sampled calls
    for fam, color, marker, alpha in [
        ("hotpotqa", PALETTE["hotpotqa"], "o", 0.38),
        ("bigcodebench", PALETTE["bigcodebench"], "^", 0.50),
        ("swe", PALETTE["swe"], "s", 0.58),
    ]:
        xs, ys = [], []
        for c in calls:
            if c["family"] != fam or c["overlapping_sibling_tool"] == "True":
                continue
            pk = to_float(c["peak_50ms_cores"])
            dur = to_float(c["duration_s"])
            if pk is None or dur is None or dur <= 0:
                continue
            xs.append(dur)
            ys.append(pk)
        if xs:
            ax1.scatter(xs, ys, s=16, color=color, marker=marker, alpha=alpha, edgecolors="none",
                        label=f"{fam.upper()} (n={len(xs)})")

    eb = summary.get("extreme_multicore_burst") or {}
    ax1.axhline(64.0, color="#666666", linestyle=":", linewidth=1.1, label="64 物理核线 (单次多线程突发带)")
    ax1.axhline(1.5, color=PALETTE["accent"], linestyle="--", linewidth=1.2, label="多核突发阈值 (1.5 核)")
    ax1.axvline(0.5, color="#7F8C8D", linestyle=":", linewidth=1.0)

    ax1.annotate(
        f"无约束多线程突发带\n({eb.get('peak_gt_10_cores_count', 0)} 次 >10核,\n{eb.get('pids_delta_ge_32_count', 0)} 次 ≥32线程)",
        xy=(1.5, 65.0),
        xytext=(12.0, 88.0),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.1, connectionstyle="arc3,rad=0.15"),
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#444444", alpha=0.94),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(0.03, 550)
    ax1.set_ylim(-3, 126)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}s"))
    ax1.set_xlabel("非重叠且被采样覆盖调用的执行时长（对数坐标）")
    ax1.set_ylabel("窗口内 50ms 瞬时 CPU 峰值速率 (核)")
    ax1.set_title("(a) 执行时长 vs 瞬时多核突发（跨负载形态剧烈分化）")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=8.0)

    # Panel (b): P95 of Peak CPU cores and PIDs delta across key pre-exec command classes
    bc = summary["by_cmd_class"]
    classes = [c for c in ("test_runner", "python_exec", "search_service", "shell_inspect", "read") if c in bc]
    y = np.arange(len(classes))
    cpu_p95 = [bc[c]["peak_50ms_cores_non_ov"]["p95"] or 0.0 for c in classes]
    mem_p95 = [bc[c]["mem_delta_mib_non_ov"]["p95"] or 0.0 for c in classes]
    pids_p95 = [bc[c]["pids_delta_non_ov"]["p95"] or 0.0 for c in classes]

    h = 0.35
    ax2.barh(y - h / 2, cpu_p95, height=h, color=PALETTE["swe"], alpha=0.90, label="50ms 峰值 CPU 核数 P95 (核)")
    ax2.barh(y + h / 2, pids_p95, height=h, color=PALETTE["accent"], alpha=0.86, label="进程/线程数增量 P95 (个)")

    for idx, c in enumerate(classes):
        ax2.text(cpu_p95[idx] + 2.5, idx - h / 2, f"{cpu_p95[idx]:.1f} 核", va="center", fontsize=8.3, color=PALETTE["swe"], fontweight="bold")
        ax2.text(
            pids_p95[idx] + 2.5,
            idx + h / 2,
            f"+{pids_p95[idx]:.0f} 线程 (内存增量 P95={mem_p95[idx]:.0f} MiB)",
            va="center",
            fontsize=8.0,
            color="#333333",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([CMD_LABELS_ZH.get(c, c) for c in classes], fontsize=9.0)
    ax2.invert_yaxis()
    max_x = max(max(cpu_p95), max(pids_p95))
    ax2.set_xlim(0, max_x * 2.15)
    ax2.set_ylim(len(classes) - 0.3, -0.85)
    ax2.set_xlabel("P95 瞬时 CPU 核数 / 进程线程数增量（非重叠覆盖样本）")
    ax2.set_title("(b) 不同执行前命令大类的资源爆发特征")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_resource_footprint_scatter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, required=True, help="Directory produced by analyze.py")
    args = parser.parse_args()

    setup_style()
    summary = json.loads((args.in_dir / "summary.json").read_text(encoding="utf-8"))
    tasks = load_csv(args.in_dir / "tasks.csv")
    calls = load_csv(args.in_dir / "tool_calls.csv")
    fig_dir = args.in_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_macro(summary, args.in_dir / "macro_1s_series.json", fig_dir)
    plot_fig2_duration_cdf_and_pareto(summary, calls, fig_dir)
    plot_fig3_heterogeneity(summary, tasks, calls, fig_dir)
    plot_fig4_resource_footprint(summary, calls, fig_dir)

    print(f"Generated 4 figures (PNG + PDF) in {fig_dir}")


if __name__ == "__main__":
    main()
