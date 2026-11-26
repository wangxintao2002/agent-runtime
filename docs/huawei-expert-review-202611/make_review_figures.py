#!/usr/bin/env python3
"""Generate 3 publication/review-grade figures for the Huawei Expert Technical Review from verified JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for fp in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
):
    if Path(fp).exists():
        fm.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_NAVY = "#1B365D"
C_TEAL = "#0F766E"
C_RED = "#C0392B"
C_AMBER = "#D97706"
C_GRAY = "#64748B"
C_BLUE = "#2563EB"


def make_fig1_scaling_ladder() -> None:
    d = json.loads((ROOT / "runtime/out/scaling_ladder_16c/ladder_summary.json").read_text(encoding="utf-8"))
    agg = d["aggregate"]
    ecos = [("cpp", "C++ ninja"), ("go", "Go test"), ("node", "Node --test"), ("zstd", "zstd -T0")]
    levels = [1, 2, 4, 8]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    # Left: Mean latency ratio (ADAPT / BASE) across c=1,2,4,8 (<=1.0 means equal or faster!)
    ax = axes[0]
    x = np.arange(len(levels))
    w = 0.19
    colors = [C_NAVY, C_BLUE, C_TEAL, C_AMBER]
    for i, (ek, elabel) in enumerate(ecos):
        ratios = [agg[f"{ek}_c{c}"]["agentos_adaptive"]["mean_s"] / agg[f"{ek}_c{c}"]["os_unmanaged"]["mean_s"] for c in levels]
        bars = ax.bar(x + (i - 1.5) * w, ratios, width=w, label=elabel, color=colors[i], edgecolor="white", linewidth=0.6)
        for b, val in zip(bars, ratios):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}×", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(1.0, color=C_RED, linestyle="--", linewidth=1.2, label="裸跑基线 (1.0×)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} 并发\n(p={16//c if c<=8 else 2})" for c in levels], fontsize=9.5)
    ax.set_ylabel("平均耗时比（AgentOS / 裸跑，越低越好）", fontsize=10)
    ax.set_title("1→8 并发阶梯：单任务零负优化，高并发全生态提速", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.26)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    # Right: Peak RAM reduction (%) at c=1,2,4,8 for C++ & zstd & Go
    ax2 = axes[1]
    for (ek, elabel), col in zip(ecos, colors):
        base_r = [agg[f"{ek}_c{c}"]["os_unmanaged"]["peak_ram_gib"] for c in levels]
        adp_r = [agg[f"{ek}_c{c}"]["agentos_adaptive"]["peak_ram_gib"] for c in levels]
        if ek in ("cpp", "zstd", "go"):
            ax2.plot(levels, base_r, linestyle="--", marker="o", color=col, alpha=0.55, label=f"{elabel} 裸跑")
            ax2.plot(levels, adp_r, linestyle="-", marker="s", linewidth=2.2, color=col, label=f"{elabel} AgentOS")
    ax2.annotate("C++ 8并发\n11.5→3.7 GiB (-68%)", xy=(8, 3.73), xytext=(4.8, 7.6),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2), fontsize=8.5, fontweight="bold", color=C_NAVY)
    ax2.annotate("zstd 8并发\n5.7→1.9 GiB (-67%)", xy=(8, 1.86), xytext=(4.6, 4.4),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.2), fontsize=8.5, fontweight="bold", color=C_AMBER)
    ax2.set_xticks(levels)
    ax2.set_xlabel("并发 Agent 数（16 物理核）", fontsize=10)
    ax2.set_ylabel("峰值内存 (GiB，越低越好)", fontsize=10)
    ax2.set_title("同核预算自适应对齐：峰值内存随并发大幅收敛", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.8, ncol=2, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_scaling_ladder.png", dpi=180)
    plt.close(fig)


def make_fig2_memory_density() -> None:
    d = json.loads((ROOT / "runtime/out/memory_density_16c/memory_density_summary.json").read_text(encoding="utf-8"))
    cl = d["claude"]
    levels = sorted(set(x["concurrency"] for x in cl))
    b_map = {x["concurrency"]: x for x in cl if x["mode"] == "baseline_claude_unmanaged"}
    m_map = {x["concurrency"]: x for x in cl if x["mode"] == "agentos_claude_managed"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    # Left: Survival rate (%) + OOM kill annotations
    ax = axes[0]
    b_sr = [b_map[c]["success_rate_pct"] for c in levels]
    m_sr = [m_map[c]["success_rate_pct"] for c in levels]
    ax.plot(levels, b_sr, marker="o", linewidth=2.4, color=C_RED, linestyle="--", label="Linux 裸跑 (OOM 崩溃)")
    ax.plot(levels, m_sr, marker="s", linewidth=2.6, color=C_TEAL, label="AgentOS (并行度对齐 + 内存背压)")
    offsets = {20: (-1.4, -14), 24: (-2.5, -13), 28: (-2.4, 9), 32: (-2.2, 9)}
    for c in levels:
        oom = b_map[c]["oom_kills"]
        if oom > 0:
            dx, dy = offsets.get(c, (-1.0, 10))
            ax.annotate(f"OOM×{oom}", xy=(c, b_map[c]["success_rate_pct"]),
                        xytext=(c + dx, b_map[c]["success_rate_pct"] + dy),
                        fontsize=8.2, fontweight="bold", color=C_RED)
    ax.axvline(16, color=C_RED, linestyle=":", alpha=0.7)
    ax.text(16.3, 35, "裸跑安全上限\n(16 路)", fontsize=8.5, color=C_RED, fontweight="bold")
    ax.annotate("实测 >= 2.0×\n无 OOM 并发密度\n(32/32 全活)", xy=(32, 100), xytext=(24.6, 56),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=8.8, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=C_TEAL))
    ax.set_xticks(levels)
    ax.set_ylim(-5, 115)
    ax.set_xlabel("真实并发 Claude Code (v2.1.310) 进程数", fontsize=10)
    ax.set_ylabel("完整无错任务存活率 (%)", fontsize=10)
    ax.set_title("固定 8.0 GiB 内存 (swap=0)：真实 Claude Code 存活率与 OOM", fontsize=10.8, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="lower left")

    # Right: Peak RAM & Makespan at 20..32
    ax2 = axes[1]
    b_ram = [b_map[c]["peak_ram_gib"] for c in levels]
    m_ram = [m_map[c]["peak_ram_gib"] for c in levels]
    ax2.plot(levels, b_ram, marker="o", linewidth=2.4, color=C_RED, linestyle="--", label="裸跑峰值内存 (GiB)")
    ax2.plot(levels, m_ram, marker="s", linewidth=2.6, color=C_NAVY, label="AgentOS 峰值内存 (GiB)")
    ax2.axhline(8.0, color=C_RED, linestyle=":", linewidth=1.4, label="硬上限 memory.max = 8.0 GiB")
    for c in (24, 28, 32):
        bp = m_map[c]["backpressure_events"]
        ax2.annotate(f"BP={bp}", xy=(c, m_map[c]["peak_ram_gib"]), xytext=(c - 1.1, m_map[c]["peak_ram_gib"] - 0.9),
                     fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax2.set_xticks(levels)
    ax2.set_ylim(0, 9.2)
    ax2.set_xlabel("真实并发 Claude Code (v2.1.310) 进程数", fontsize=10)
    ax2.set_ylabel("整机 cgroup 峰值内存 (GiB)", fontsize=10)
    ax2.set_title("32 路真实 Claude Code 峰值稳压 5.88 GiB（背压自动介入）", fontsize=10.8, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_memory_density_oom.png", dpi=180)
    plt.close(fig)


def make_fig3_phase_shift_rubik() -> None:
    d = json.loads((ROOT / "runtime/out/phase_shift_36claude_16c/phase_shift_summary.json").read_text(encoding="utf-8"))
    by_id = {x["policy"]: x for x in d["results"]}
    order = [
        ("os_shared", "OS 裸跑"),
        ("static_qa_heavy", "静态 8:8"),
        ("static_code_heavy", "静态 2:14"),
        ("global_fifo_k8", "全局 FIFO"),
        ("rubik_style_reactive", "类Rubik\n无语义"),
        ("agentos_full", "AgentOS\n完整版"),
        ("ablation_no_align", "消融:\n去对齐"),
        ("ablation_no_macro", "消融:\n去宏观"),
    ]
    labels = [lbl for _, lbl in order]
    ret_p95 = [by_id[k]["ret_http_p95_ms"] for k, _ in order]
    cpu_psi = [by_id[k]["cpu_psi_pct"] for k, _ in order]
    ram_g = [by_id[k]["peak_ram_gib"] for k, _ in order]
    bar_cols = [C_GRAY, C_GRAY, C_GRAY, C_GRAY, C_RED, C_TEAL, C_AMBER, C_AMBER]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=180)
    x = np.arange(len(order))

    ax = axes[0]
    bars = ax.bar(x, ret_p95, color=bar_cols, width=0.62, edgecolor="white")
    for b, v in zip(bars, ret_p95):
        ax.text(b.get_x() + b.get_width() / 2, v + 30, f"{v:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("真实 BM25+FAISS 检索 HTTP P95 (ms)", fontsize=9.8)
    ax.set_title("36 路真实 Claude Code 动态突变：检索尾时延（比类 Rubik 再降 55%）", fontsize=10.3, fontweight="bold")
    ax.set_ylim(0, max(ret_p95) * 1.18)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax2 = axes[1]
    bars2 = ax2.bar(x, cpu_psi, color=bar_cols, width=0.62, edgecolor="white")
    for b, v, rg in zip(bars2, cpu_psi, ram_g):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%\n({rg:.1f}G)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("CPU 排队压力 PSI some (%)（柱顶附峰值内存）", fontsize=9.6)
    ax2.set_title("CPU 排队压力 & 峰值内存（比类 Rubik PSI 降 57%、省 1.8 GiB）", fontsize=10.3, fontweight="bold")
    ax2.set_ylim(0, max(cpu_psi) * 1.24)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_phase_shift_rubik_ablation.png", dpi=180)
    plt.close(fig)


def make_fig4_dsv41_and_96corpus() -> None:
    d96 = json.loads((ROOT / "runtime/out/claude_corpus_96_16c/formal_summary.json").read_text(encoding="utf-8"))["suites"]["corpus"]["aggregate"]
    b96, m96 = d96["baseline_claude_unmanaged"], d96["agentos_claude_managed"]

    d9g = json.loads((ROOT / "runtime/out/multilang_recorded_28claude_9g_oom/summary.json").read_text(encoding="utf-8"))["aggregate"]
    b9, r9, a9 = d9g["baseline_claude_unmanaged"], d9g["rubik_style_reactive"], d9g["agentos_claude_managed"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=180)

    # Left: 96-Agent Real Claude Code 537-Corpus Scaling (relative change % vs Bare OS)
    ax = axes[0]
    metrics = [
        ("重工具\nP95耗时", b96["heavy_bash_p95_s"], m96["heavy_bash_p95_s"], "s"),
        ("重工具\n均耗", b96["heavy_bash_mean_s"], m96["heavy_bash_mean_s"], "s"),
        ("I/O 排队\n压力 PSI", b96["io_psi_some_pct"], m96["io_psi_some_pct"], "%"),
        ("检索HTTP\nP95", b96["retrieval_http_p95_ms"], m96["retrieval_http_p95_ms"], "ms"),
        ("峰值\nPIDs", b96["peak_pids"], m96["peak_pids"], ""),
        ("整机Agent\n均耗", (b96["agent_wall_mean_s"]), (m96["agent_wall_mean_s"]), "s"),
    ]
    labels = [x[0] for x in metrics]
    drops = [-(x[2] - x[1]) / x[1] * 100.0 for x in metrics]  # positive = improvement %
    x = np.arange(len(metrics))
    bars = ax.bar(x, drops, color=[C_TEAL, C_TEAL, C_BLUE, C_NAVY, C_NAVY, C_AMBER], width=0.58, edgecolor="white")
    for b, d_pct, (_, bv, mv, unit) in zip(bars, drops, metrics):
        lbl = f"-{d_pct:.1f}%\n({bv:.1f}→{mv:.1f}{unit})" if unit in ("s", "%") else f"-{d_pct:.1f}%\n({bv:.0f}→{mv:.0f})"
        ax.text(b.get_x() + b.get_width() / 2, d_pct + 0.9, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("相对 Linux 裸跑改善幅度 (%)", fontsize=9.8)
    ax.set_title("96 路真实 Claude Code 537 语料库（384 会话零失败、全指标同步改善）", fontsize=10.0, fontweight="bold")
    ax.set_ylim(0, max(drops) * 1.32)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Right: 28-Agent Real DS v4.1 Flash Multi-Lang + DevOps + QA under 9.0 GiB hard cap (swap=0)
    ax2 = axes[1]
    policies = [("OS 裸跑", b9, C_GRAY), ("类 Rubik\n无语义250ms", r9, C_RED), ("AgentOS\n(背压×46)", a9, C_TEAL)]
    px = np.arange(len(policies))
    w = 0.34
    ret_errs = [p[1]["retrieval_errors_total"] for p in policies]
    ret_p95s = [p[1]["retrieval_http_p95_ms"] / 100.0 for p in policies]  # scale x100ms to share readable bar height or twin axis
    # Use clean twin axis: bars = Retrieval HTTP P95 (ms), callout badges = OOM kills & Failed RAG Queries!
    p95_vals = [p[1]["retrieval_http_p95_ms"] for p in policies]
    cols = [p[2] for p in policies]
    bars2 = ax2.bar(px, p95_vals, color=cols, width=0.52, edgecolor="white")
    for b, (_, st, col) in zip(bars2, policies):
        oom = st["oom_kills_total"]
        rerr = st["retrieval_errors_total"]
        psi = st["cpu_psi_some_pct"]
        p95v = st["retrieval_http_p95_ms"]
        badge = f"OOM×{oom}\n检索报错 {rerr}/157" if oom > 0 else "0 OOM\n0/157 报错 (100%活)"
        badge_fc = "#FEF2F2" if oom > 0 else "#ECFDF5"
        badge_ec = C_RED if oom > 0 else C_TEAL
        ax2.text(b.get_x() + b.get_width() / 2, p95v + 28, f"{p95v:.0f} ms\n(PSI {psi:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax2.text(b.get_x() + b.get_width() / 2, p95v * 0.48, badge, ha="center", va="center", fontsize=8.0, fontweight="bold",
                 color=badge_ec, bbox=dict(boxstyle="round,pad=0.3", fc=badge_fc, ec=badge_ec, lw=1.1))
    ax2.set_xticks(px)
    ax2.set_xticklabels([p[0] for p in policies], fontsize=9.2)
    ax2.set_ylabel("真实 BM25+FAISS 检索 HTTP P95 (ms)", fontsize=9.8)
    ax2.set_title("全新 DS v4.1 Flash 28 路（5 生态+QA）9 GiB 硬顶：零 OOM 保活实测", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0, max(p95_vals) * 1.28)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_dsv41_multilang_and_96corpus.png", dpi=180)
    plt.close(fig)


def make_fig5_96agent_dsv41_multilang() -> None:
    d96 = json.loads((ROOT / "runtime/out/multilang_recorded_96claude_16c/summary.json").read_text(encoding="utf-8"))["aggregate"]
    b96, r96, a96 = d96["baseline_claude_unmanaged"], d96["rubik_style_reactive"], d96["agentos_claude_managed"]

    d20 = json.loads((ROOT / "runtime/out/multilang_recorded_96claude_20g_oom/summary.json").read_text(encoding="utf-8"))["aggregate"]
    b20, r20, a20 = d20["baseline_claude_unmanaged"], d20["rubik_style_reactive"], d20["agentos_claude_managed"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=180)

    # Left: 96-Agent Zero-Duplicate DS v4.1 Flash (96 GiB, 2 alternating repeats = 576 real Claude Code sessions)
    # Show normalized ratio vs Bare OS (100%) across 5 headline metrics for Bare OS / Rubik / AgentOS
    ax = axes[0]
    cats = [
        ("检索HTTP\nP95", "retrieval_http_p95_ms", "ms"),
        ("QA端到端\n均耗", None, "s"),
        ("峰值内存\nRAM", "peak_memory_gib", "G"),
        ("峰值\nPIDs", "peak_pids", ""),
        ("总CPU\n消耗", "total_cpu_s", "s"),
        ("整机\nMakespan", "makespan_s", "s"),
    ]
    def _val(rec: dict, key: str | None) -> float:
        return rec["agent_wall_by_group_mean_s"]["qa"] if key is None else float(rec[key])

    x = np.arange(len(cats))
    w = 0.25
    for idx, (name, rec, col) in enumerate([("OS 裸跑", b96, C_GRAY), ("类 Rubik (250ms)", r96, C_RED), ("AgentOS", a96, C_TEAL)]):
        ratios = [_val(rec, k) / _val(b96, k) * 100.0 for _, k, _ in cats]
        bars = ax.bar(x + (idx - 1) * w, ratios, width=w, label=name, color=col, edgecolor="white", linewidth=0.6)
        if name == "AgentOS":
            for b, rv, (_, k, unit) in zip(bars, ratios, cats):
                raw = _val(rec, k)
                raw_txt = f"{raw:.0f}" if unit in ("ms", "", "s") and raw >= 100 else f"{raw:.1f}"
                y_lbl = max(rv + 2.2, 102.5) if rv > 86 else rv + 2.2
                ax.text(b.get_x() + b.get_width() / 2 + 0.03, y_lbl, f"-{100 - rv:.0f}%\n{raw_txt}{unit}",
                        ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_TEAL,
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax.axhline(100.0, color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.3)
    ax.set_ylabel("相对裸跑基线百分比（%，越低越好）", fontsize=9.5)
    ax.set_title("96 路零重复 DS v4.1 Flash（576 会话，96 GiB）：全维度同时领先", fontsize=10.0, fontweight="bold")
    ax.set_ylim(0, 122)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="upper left", ncol=3)

    # Right: 96-Agent Zero-Duplicate under 20.0 GiB hard cap (swap=0) — Pressure + Latency + OOM Crash
    ax2 = axes[1]
    pols = [("OS 裸跑", b20, C_GRAY), ("类 Rubik\n无语义250ms", r20, C_RED), ("AgentOS\n(背压×123)", a20, C_TEAL)]
    px = np.arange(len(pols))
    w2 = 0.24
    # Grouped bars of 3 kernel PSI pressures + Agent Mean Wall normalized? Better: grouped bars of Agent Wall Mean (s) & Retrieval P95 (x100ms) + rich OOM/PSI callout!
    # Cleanest for experts: 3 grouped bars per policy = CPU PSI (%), I/O PSI (%), Mem PSI (%) + badge showing OOM / Failed RAG / Agent Wall / Peak RAM!
    cpu_p = [p[1]["cpu_psi_some_pct"] for p in pols]
    io_p = [p[1]["io_psi_some_pct"] for p in pols]
    mem_p = [p[1]["mem_psi_some_pct"] for p in pols]
    b_cpu = ax2.bar(px - w2, cpu_p, width=w2, label="CPU PSI (%)", color=C_NAVY, edgecolor="white")
    b_io = ax2.bar(px, io_p, width=w2, label="I/O PSI (%)", color=C_AMBER, edgecolor="white")
    b_mem = ax2.bar(px + w2, mem_p, width=w2, label="Mem PSI (%)", color=C_RED, edgecolor="white")
    for bars in (b_cpu, b_io, b_mem):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    badges = [
        ("OOM×3 · 检索报错 82/285\n均耗 59.2s · 顶满 20.0G", "#FEF2F2", C_RED, 92),
        ("0 OOM · 顶满 20.0G 抖动\n均耗 52.0s · 检索 3.80s", "#FFFBEB", C_AMBER, 92),
        ("0 OOM · 0/285 报错\n均耗 45.8s (-23%) · 16.8G\n检索 1.58s (-65%)", "#ECFDF5", C_TEAL, 78),
    ]
    for i, (txt, fc, ec, y_pos) in enumerate(badges):
        ax2.text(px[i], y_pos, txt, ha="center", va="center", fontsize=7.4, fontweight="bold",
                 color=ec, bbox=dict(boxstyle="round,pad=0.3", fc=fc, ec=ec, lw=1.1))

    ax2.set_xticks(px)
    ax2.set_xticklabels([p[0] for p in pols], fontsize=9.0)
    ax2.set_ylabel("Linux 内核排队压力 PSI some (%)", fontsize=9.5)
    ax2.set_title("96 路零重复 × 20 GiB 硬顶 (swap=0)：零 OOM、三路 PSI 暴降、均耗再快 23%", fontsize=9.6, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.0, loc="upper right", ncol=3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_96agent_dsv41_multilang.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_scaling_ladder()
    make_fig2_memory_density()
    make_fig3_phase_shift_rubik()
    make_fig4_dsv41_and_96corpus()
    make_fig5_96agent_dsv41_multilang()
    print("Generated 5 figures in", OUT_DIR)
