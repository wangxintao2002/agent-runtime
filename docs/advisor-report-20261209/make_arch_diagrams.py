#!/usr/bin/env python3
"""Generate 4 crisp, publication-grade architectural & mechanism diagrams for Slides 2-4.

Pure present-tense, low-text, visual-first diagrams using Noto Sans CJK SC at 300 DPI.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "charts"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1B3A5C"
BLUE = "#2B6CB0"
TEAL = "#147A63"
AMBER = "#C87010"
RED = "#C0392B"
INK = "#1E293B"
MUTED = "#526071"
SLATE = "#64748B"
BG_BLUE = "#EDF4FC"
BG_TEAL = "#EBF7F4"
BG_AMBER = "#FDF5EC"
BG_GRAY = "#F6F8FB"
BG_RED = "#FDECEC"
BORDER = "#CBD5E1"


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
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def draw_box(
    ax, x, y, w, h, *, fc="white", ec=NAVY, lw=1.6, rad=0.18,
    title="", sub="", title_color=NAVY, sub_color=INK,
    title_size=11.5, sub_size=9.5, header_h=0.0, header_fc=None,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(box)
    if header_h > 0 and header_fc:
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle=f"round,pad=0.02,rounding_size={rad * 0.8}",
            facecolor=header_fc, edgecolor=header_fc, linewidth=0.5, zorder=3,
        )
        ax.add_patch(hdr)
        # Square off bottom corners of header strip
        rect = patches.Rectangle((x - 0.02, y + h - header_h - 0.02), w + 0.04, header_h * 0.45,
                                 facecolor=header_fc, edgecolor="none", zorder=3)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="white", zorder=4)
        if sub:
            ax.text(x + w / 2, y + (h - header_h) / 2, sub, ha="center", va="center",
                    fontsize=sub_size, color=sub_color, linespacing=1.35, zorder=4)
    else:
        if title and sub:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                    fontsize=sub_size, color=sub_color, linespacing=1.3, zorder=4)
        elif title:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.25, zorder=4)


def draw_arrow(ax, p1, p2, color=NAVY, lw=1.8, rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)


def make_arch_overview() -> None:
    """Slide 2 hero diagram: clean full-width end-to-end runtime architecture closed loop."""
    fig, ax = plt.subplots(figsize=(12.2, 4.75))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    # Top layer: Concurrent Agents + LLM Gateway
    draw_box(
        ax, 0.25, 3.88, 7.60, 0.72, fc=BG_GRAY, ec=NAVY, lw=1.5, rad=0.14,
        title="多路并发 Agent 进程（96–110 路真实 Claude Code）",
        sub="同时发起文件读写、数据分析、系统工具、多核构建与自动化验证",
        title_color=NAVY, sub_color=MUTED, title_size=11.8, sub_size=9.5,
    )
    draw_box(
        ax, 8.35, 3.88, 3.60, 0.72, fc=BG_AMBER, ec=AMBER, lw=1.5, rad=0.14,
        title="LLM 代理状态感知",
        sub="Agent 等待大模型回复时零延迟让核",
        title_color=AMBER, sub_color=INK, title_size=11.0, sub_size=9.2,
    )
    draw_arrow(ax, (7.88, 4.24), (8.32, 4.24), color=AMBER, lw=1.6)

    # Middle core runtime container
    outer = FancyBboxPatch(
        (0.25, 0.92), 11.70, 2.58,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor="#FAFCFF", edgecolor=BLUE, linewidth=1.3, linestyle="--", zorder=1,
    )
    ax.add_patch(outer)
    ax.text(2.58, 3.32, "并发资源调度运行时（AgentOS Runtime）", fontsize=10.4, fontweight="bold", color=BLUE, va="center")

    # Step 1: Hook Intercept
    draw_box(
        ax, 0.45, 1.55, 1.75, 1.42, fc="white", ec=NAVY, lw=1.6, rad=0.12,
        header_h=0.40, header_fc=NAVY,
        title="1. 执行前拦截",
        sub="PreToolUse 钩子\n捕获待执行命令\n与工作区上下文",
        title_size=10.5, sub_size=9.1,
    )
    draw_arrow(ax, (1.32, 3.86), (1.32, 3.01), color=NAVY, lw=1.9)

    # Step 2: Online 5D Predictor
    draw_box(
        ax, 2.58, 1.55, 2.15, 1.42, fc=BG_BLUE, ec=BLUE, lw=1.6, rad=0.12,
        header_h=0.40, header_fc=BLUE,
        title="2. 在线 5 维预测",
        sub="耗时 < 0.1ms · 零离线训练\n预测 CPU / 耗时 / 核数\n峰值内存 / 峰值进程数",
        title_size=10.5, sub_size=9.0,
    )
    draw_arrow(ax, (2.22, 2.26), (2.56, 2.26), color=NAVY, lw=1.8)

    # Step 3: Dual Lanes (Top: Fast, Bottom: Heavy)
    draw_box(
        ax, 5.18, 2.38, 3.45, 0.80, fc=BG_TEAL, ec=TEAL, lw=1.6, rad=0.12,
        title="3a. 轻交互通道（Fast Lane）",
        sub="直接放行 · 零排队 · 科学计算库限单线程",
        title_color=TEAL, sub_color=INK, title_size=10.4, sub_size=8.9,
    )
    draw_box(
        ax, 5.18, 1.12, 3.45, 1.06, fc="white", ec=NAVY, lw=1.6, rad=0.12,
        header_h=0.34, header_fc=NAVY,
        title="3b. 重计算池（Heavy Pool · 准入控制）",
        sub="短作业优先 + 防饥饿 · 事前内存预留\n按 CPU PSI 伸缩并发 · 自动对齐 -j / 环境变量",
        title_size=9.7, sub_size=8.7,
    )
    draw_arrow(ax, (4.75, 2.48), (5.16, 2.76), color=TEAL, lw=1.7)
    draw_arrow(ax, (4.75, 2.02), (5.16, 1.66), color=NAVY, lw=1.7)
    ax.text(4.84, 2.77, "轻", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.text(4.84, 1.62, "重", fontsize=8.8, fontweight="bold", color=NAVY)

    # Step 4: Shared Physical Cores + 50ms Controller
    draw_box(
        ax, 9.10, 1.12, 2.65, 2.06, fc=BG_GRAY, ec=NAVY, lw=1.6, rad=0.12,
        header_h=0.40, header_fc=NAVY,
        title="4. 共享物理核执行",
        sub="Linux cgroup v2 托管\n\n每 50ms 动态调 cpu.weight\n每 50ms 监控轻通道异常\n发现隐性重任务即时降级",
        title_size=10.4, sub_size=8.9,
    )
    draw_arrow(ax, (8.65, 2.78), (9.08, 2.55), color=TEAL, lw=1.7)
    draw_arrow(ax, (8.65, 1.66), (9.08, 1.85), color=NAVY, lw=1.7)
    # LLM wait reclaim arrow into shared core controller
    draw_arrow(ax, (10.42, 3.86), (10.42, 3.22), color=AMBER, lw=1.7)
    ax.text(10.52, 3.58, "算力回收", fontsize=8.6, fontweight="bold", color=AMBER, va="center")

    # Bottom Feedback Loop Bar
    draw_box(
        ax, 2.58, 0.10, 9.17, 0.56, fc=BG_AMBER, ec=AMBER, lw=1.4, rad=0.12,
        title="闭环反馈：命令结束回传实测耗时 / CPU / 内存 / 进程数，实时更新在线回归模型与 PSI 压力控制",
        title_color=AMBER, title_size=9.8,
    )
    draw_arrow(ax, (10.42, 1.10), (10.42, 0.68), color=AMBER, lw=1.7, ls="--")
    draw_arrow(ax, (3.65, 0.68), (3.65, 1.53), color=AMBER, lw=1.7, ls="--")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "chart_arch_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_mech_predictor() -> None:
    """Slide 3 Left diagram: visual flow of the online 5D resource predictor."""
    fig, ax = plt.subplots(figsize=(5.8, 4.35))
    ax.set_xlim(0, 5.8)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Top title pill
    ax.text(2.9, 4.14, "在线 5 维资源预测（零离线训练）", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=NAVY)

    # Row 1: 3 input feature blocks
    feats = [
        ("主干命令签名", "复合命令拆段取重\n解释器按脚本拆开"),
        ("构建阶段识别", "自动区分\n冷构建 / 增量阶段"),
        ("规模微秒扫描", "目录规模 + 输入大小\n常见并发标志"),
    ]
    fw = 1.72
    fgap = 0.18
    for i, (ft, fb) in enumerate(feats):
        x = 0.14 + i * (fw + fgap)
        draw_box(ax, x, 3.00, fw, 0.86, fc=BG_GRAY, ec=SLATE, lw=1.2, rad=0.10,
                 title=ft, sub=fb, title_color=NAVY, sub_color=MUTED, title_size=9.8, sub_size=8.2)
        draw_arrow(ax, (x + fw / 2, 2.98), (x + fw / 2, 2.54), color=BLUE, lw=1.5)

    # Row 2: 5 Online Log-Ridge Models Box
    draw_box(ax, 0.14, 1.48, 5.52, 1.02, fc=BG_BLUE, ec=BLUE, lw=1.7, rad=0.12,
             header_h=0.34, header_fc=BLUE,
             title="5 个并行在线对数回归模型（单次决策 P95 = 92.6 µs）")
    pills = ["CPU 时间", "实际耗时", "平均核数", "峰值内存", "峰值进程"]
    pw = 0.96
    pgap = 0.11
    for i, ptxt in enumerate(pills):
        px = 0.28 + i * (pw + pgap)
        draw_box(ax, px, 1.62, pw, 0.40, fc="white", ec=BLUE, lw=1.2, rad=0.08,
                 title=ptxt, title_color=NAVY, title_size=9.0)

    # Row 3: 3 self-correction / anti-drift guards
    guards = [
        ("遗忘因子", "负载变化时自动\n忘旧学新", TEAL, BG_TEAL),
        ("拥堵期降权", "系统卡顿时降权\n防止模型学歪", AMBER, BG_AMBER),
        ("50ms 监控回传", "隐性重任务降级\n下次直接判重", NAVY, BG_GRAY),
    ]
    for i, (gt, gb, gc, gbg) in enumerate(guards):
        x = 0.14 + i * (fw + fgap)
        draw_box(ax, x, 0.18, fw, 0.86, fc=gbg, ec=gc, lw=1.3, rad=0.10,
                 title=gt, sub=gb, title_color=gc, sub_color=INK, title_size=9.6, sub_size=8.3)
        draw_arrow(ax, (x + fw / 2, 1.06), (x + fw / 2, 1.46), color=gc, lw=1.5, ls="--")

    ax.text(2.9, 1.24, "执行结束自动回传实测值更新", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=MUTED,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BORDER, lw=0.8), zorder=7)

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / "chart_mech_predictor.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_mech_cpu_sched() -> None:
    """Slide 3 Right diagram: dynamic cpu.weight sharing + heavy admission & thread alignment."""
    fig, ax = plt.subplots(figsize=(5.8, 4.35))
    ax.set_xlim(0, 5.8)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    ax.text(2.9, 4.14, "动态算力分配与并发对齐", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=NAVY)

    # Top panel: Shared 16 cores dynamic weight visualization (two states)
    panel = FancyBboxPatch((0.14, 2.24), 5.52, 1.62, boxstyle="round,pad=0.02,rounding_size=0.12",
                           facecolor=BG_GRAY, edgecolor=BORDER, linewidth=1.2, zorder=1)
    ax.add_patch(panel)
    ax.text(0.32, 3.65, "共享全部物理核 · 每 50ms 动态调整 cpu.weight（核重建 = 0）",
            fontsize=9.4, fontweight="bold", color=NAVY, va="center")

    # State 1 bar: Light active + Heavy active
    ax.text(0.32, 3.28, "轻任务活跃期", fontsize=8.8, fontweight="bold", color=INK, va="center")
    draw_box(ax, 1.50, 3.08, 1.40, 0.38, fc=TEAL, ec=TEAL, lw=1, rad=0.06,
             title="轻通道优先", title_color="white", title_size=8.8)
    draw_box(ax, 2.94, 3.08, 2.54, 0.38, fc=NAVY, ec=NAVY, lw=1, rad=0.06,
             title="重计算池（动态保底）", title_color="white", title_size=8.8)

    # State 2 bar: Light idle / LLM wait -> Heavy gets 100%
    ax.text(0.32, 2.66, "轻空闲/等 LLM", fontsize=8.8, fontweight="bold", color=INK, va="center")
    draw_box(ax, 1.50, 2.46, 3.98, 0.38, fc=BLUE, ec=BLUE, lw=1, rad=0.06,
             title="重计算池全额使用 100% 物理核（零空闲浪费）", title_color="white", title_size=8.8)

    # Bottom panel: 3-stage heavy admission & thread alignment pipeline
    panel2 = FancyBboxPatch((0.14, 0.16), 5.52, 1.88, boxstyle="round,pad=0.02,rounding_size=0.12",
                            facecolor="#FAFCFF", edgecolor=TEAL, linewidth=1.3, zorder=1)
    ax.add_patch(panel2)
    ax.text(0.32, 1.82, "重任务入口三步控制", fontsize=9.8, fontweight="bold", color=TEAL, va="center")

    steps = [
        ("① 短作业优先", "按预测耗时排序\n等待加速加分防饥饿", NAVY, "white"),
        ("② PSI 伸缩并发", "每 250ms 读压力\n空闲扩容 / 饱和收缩", BLUE, BG_BLUE),
        ("③ 线程数对齐", "改写 -j / -T 及\nOMP / GO / CARGO", TEAL, BG_TEAL),
    ]
    sw = 1.54
    sgap = 0.30
    for i, (st, sb, sc, sbg) in enumerate(steps):
        x = 0.28 + i * (sw + sgap)
        draw_box(ax, x, 0.34, sw, 1.24, fc=sbg, ec=sc, lw=1.4, rad=0.10,
                 header_h=0.34, header_fc=sc, title=st, sub=sb,
                 title_size=9.3, sub_size=8.3)
        if i < 2:
            draw_arrow(ax, (x + sw + 0.03, 0.94), (x + sw + sgap - 0.03, 0.94), color=sc, lw=1.8)

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / "chart_mech_cpu_sched.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_mech_memory() -> None:
    """Slide 4 Left diagram: scale-invariant stacked memory reservation & 3-zone admission gauge."""
    fig, ax = plt.subplots(figsize=(6.1, 4.45))

    # Show 3 representative operating states as stacked bars (% of total M_max)
    states = ["充裕区\n(< 65%)", "预警区\n(65% ~ 88%)", "应急红线\n(>= 88%)"]
    used = np.array([34.0, 52.0, 74.0])
    inflight = np.array([14.0, 18.0, 14.0])
    new_req = np.array([6.0, 8.0, 6.0])

    x = np.arange(len(states))
    w = 0.44

    # Soft zone background bands
    ax.axhspan(0, 65, facecolor="#EBF7F4", alpha=0.55, zorder=0)
    ax.axhspan(65, 88, facecolor="#FDF5EC", alpha=0.65, zorder=0)
    ax.axhspan(88, 105, facecolor="#FDECEC", alpha=0.75, zorder=0)

    ax.axhline(65, color=TEAL, linestyle="--", linewidth=1.4, zorder=2)
    ax.axhline(88, color=RED, linestyle="--", linewidth=1.6, zorder=2)
    ax.axhline(100, color=RED, linestyle="-", linewidth=1.2, alpha=0.7, zorder=2)

    ax.bar(x, used, width=w, color=NAVY, label="实时已用内存", zorder=3)
    ax.bar(x, inflight, width=w, bottom=used, color=BLUE, label="在途任务预留内存", zorder=3)
    ax.bar(x, new_req, width=w, bottom=used + inflight, color=AMBER, label="新申请任务预估内存", zorder=3)

    # Zone action labels on right margin / above bars
    actions = [
        (0, 56, "按余量比例扩容\n自动提升并发度", TEAL),
        (1, 80, "压低并发槽位\n与单任务线程数", AMBER),
        (2, 95.5, "收紧至单任务限流\n守住 0 OOM 底线", RED),
    ]
    for xi, yi, txt, col in actions:
        ax.text(xi, yi + 1.5, txt, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=0.9, alpha=0.92), zorder=5)

    ax.text(3.16, 65.5, "65% 健康水位", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.text(3.16, 88.8, "88% 应急水位", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color=RED)
    ax.text(3.16, 100.8, "100% 物理上限", ha="right", va="bottom", fontsize=8.6, fontweight="bold", color=RED)

    ax.set_xlim(-0.55, 3.24)
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=10.2, fontweight="bold", color=INK)
    ax.set_ylabel("占总内存比例 (%)", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_title("事前在途内存预留与按比例三段准入（零固定 GB 阈值）", fontsize=11.4, fontweight="bold", color=NAVY, pad=26)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=3, frameon=False, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(OUT / "chart_mech_memory.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    make_arch_overview()
    make_mech_predictor()
    make_mech_cpu_sched()
    make_mech_memory()
    print("Generated 4 architecture/mechanism diagrams in", OUT)


if __name__ == "__main__":
    main()
