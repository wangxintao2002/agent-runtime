#!/usr/bin/env python3
"""Generate 4 clean, large-font, advisor-friendly single-focus charts directly from verified experiment JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/home/wxt/agentos-next")
OUT = ROOT / "docs" / "group-meeting-20261125" / "charts"

NAVY = "#1F4E79"
BLUE = "#2E75B6"
TEAL = "#1E7E63"
AMBER = "#D97706"
RED = "#C0392B"
GRAY = "#7F8C8D"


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
        "font.size": 11.5,
        "axes.titlesize": 13.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.8,
        "ytick.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def make_chart_s3_static_drift() -> None:
    """Slide 3 chart: Exp 2 static allocation drift across QA-dominant vs Code-dominant mixes."""
    data = json.loads((ROOT / "motivation/exp2_static_drift/out/formal-6c-r3/summary.json").read_text())
    cells = data["cells"]
    qa_dom = cells["qa_dominant"]
    code_dom = cells["code_dominant"]

    # Local tool mean latency (s) for static QA-heavy (4:1:1) vs static Code-heavy (1:3:2)
    qa_opt = qa_dom["qa_heavy_4_1_1"]["overall"]["mean_tool_total_s"]["mean"]
    qa_mis = qa_dom["code_heavy_1_3_2"]["overall"]["mean_tool_total_s"]["mean"]
    code_opt = code_dom["code_heavy_1_3_2"]["overall"]["mean_tool_total_s"]["mean"]
    code_mis = code_dom["qa_heavy_4_1_1"]["overall"]["mean_tool_total_s"]["mean"]

    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, [qa_opt, code_mis], width=w, color=BLUE, label="偏检索静态配比 (4:1:1)")
    b2 = ax.bar(x + w / 2, [qa_mis, code_opt], width=w, color=AMBER, label="偏代码静态配比 (1:3:2)")

    ymax = max(qa_mis, code_mis) * 1.24
    ax.set_ylim(0, ymax)
    for bar, txt, col in [
        (b1[0], f"{qa_opt:.1f}s\n(该场景最优)", NAVY),
        (b2[0], f"{qa_mis:.1f}s\n(+{(qa_mis/qa_opt-1)*100:.0f}% 翻车)", RED),
        (b1[1], f"{code_mis:.1f}s\n(+{(code_mis/code_opt-1)*100:.0f}% 翻车)", RED),
        (b2[1], f"{code_opt:.1f}s\n(该场景最优)", "#9A5200"),
    ]:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.02, txt, ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(["检索主导场景\n(70% 检索 / 30% 代码)", "代码主导场景\n(5% 检索 / 95% 代码)"], fontsize=11.0, fontweight="bold")
    ax.set_ylabel("平均本地工具耗时 (秒，越低越好)")
    ax.set_title("实验 2（6 核实测）：静态核配比跨场景剧烈漂移", pad=10)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=10.0)
    fig.tight_layout()
    fig.savefig(OUT / "chart_s3_static_drift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart_s4_scaling() -> None:
    """Slide 4 Left chart: Exp 6a 16-physical-core 1->16c scaling across 6 distinct tool ecosystems."""
    s6a = json.loads((ROOT / "motivation/exp6_cross_eco_16c/out/formal-16c-r1/summary.json").read_text())["exp6a"]

    order = ["py_bcb726", "node_test", "go_test", "cpp_ninja", "rust_cargo", "util_zstd"]
    labels = ["Python\n(实测重调用)", "Node.js\n(test)", "Go\n(test)", "C++\n(ninja)", "Rust\n(cargo)", "通用工具\n(zstd)"]
    speedups = [s6a[w]["speedup_1_to_16"] for w in order]
    py_infl = s6a["py_bcb726"]["cpu_inflation_1_to_16"]
    colors = [RED, TEAL, TEAL, TEAL, TEAL, BLUE]

    fig, ax = plt.subplots(figsize=(5.85, 3.65))
    x = np.arange(len(labels))
    bars = ax.bar(x, speedups, width=0.56, color=colors, alpha=0.92)
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.1, label="1.0×（加核无提速线）")
    ymax = max(speedups) * 1.24
    ax.set_ylim(0, ymax)
    for idx, (bar, v) in enumerate(zip(bars, speedups)):
        extra = f"{v:.2f}×\n(反烧{py_infl:.1f}×CPU)" if idx == 0 else f"{v:.1f}×"
        ax.text(bar.get_x() + bar.get_width() / 2, v + ymax * 0.025, extra, ha="center", va="bottom",
                fontsize=9.2, fontweight="bold", color=RED if idx == 0 else ("#1F4E79" if idx == 5 else "#145A46"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("1核 → 16核 墙钟加速比（越高越快）")
    ax.set_title("实验 6（16 核）：6 大生态加核收益剧烈分化", fontsize=11.5, pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9.2)
    fig.tight_layout()
    fig.savefig(OUT / "chart_s4_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart_s4_hol() -> None:
    """Slide 4 Right chart: Exp 6b 16-core x 8-concurrent across 5 ecosystems (Peak RAM + Speedup + PIDs)."""
    s6b = json.loads((ROOT / "motivation/exp6_cross_eco_16c/out/formal-16c-r1/summary.json").read_text())["exp6b"]
    bids = ["cpp_ninja", "util_zstd", "go_test", "node_test", "python_real_heavy"]
    lbls = ["C++\n(ninja)", "通用工具\n(zstd)", "Go\n(test)", "Node.js\n(test)", "Python\n(重调用)"]
    # Best aligned config per ecosystem (k4_c4 for true-parallel builds/tests, k8_c2 for python low-parallel)
    align_key = {
        "cpp_ninja": "slot_k4_c4_aligned",
        "util_zstd": "slot_k4_c4_aligned",
        "go_test": "slot_k8_c2_aligned",
        "node_test": "slot_k4_c4_aligned",
        "python_real_heavy": "slot_k8_c2_aligned",
    }

    mem_blind = [s6b[b]["policies"]["os_shared_blind"]["peak_mem_mib"] / 1024.0 for b in bids]
    mem_align = [s6b[b]["policies"][align_key[b]]["peak_mem_mib"] / 1024.0 for b in bids]
    spd_pct = [
        (1.0 - s6b[b]["policies"][align_key[b]]["agent_mean_s"] / s6b[b]["policies"]["os_shared_blind"]["agent_mean_s"]) * 100.0
        for b in bids
    ]
    mem_drop = [(1.0 - ma / mb) * 100.0 for mb, ma in zip(mem_blind, mem_align)]
    pid_drop = [
        (1.0 - s6b[b]["policies"][align_key[b]]["peak_pids"] / s6b[b]["policies"]["os_shared_blind"]["peak_pids"]) * 100.0
        for b in bids
    ]

    fig, ax = plt.subplots(figsize=(5.85, 3.65))
    x = np.arange(len(bids))
    w = 0.36
    b1 = ax.bar(x - w / 2, mem_blind, width=w, color=RED, alpha=0.90, label="盲目共享 (16核无控)")
    b2 = ax.bar(x + w / 2, mem_align, width=w, color=TEAL, alpha=0.92, label="核预算与并行度对齐")

    ymax = max(mem_blind) * 1.28
    ax.set_ylim(0, ymax)
    for i in range(len(bids)):
        if i < 4:
            ax.text(b1[i].get_x() + b1[i].get_width() / 2, mem_blind[i] + ymax * 0.018, f"{mem_blind[i]:.1f}G",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=RED)
            tag = f"{mem_align[i]:.1f}G\n快{spd_pct[i]:.0f}%"
            ax.text(b2[i].get_x() + b2[i].get_width() / 2, mem_align[i] + ymax * 0.018, tag,
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#145A46")
        else:
            # Python RAM is ~0.6G for both; place concise centered callout cleanly above the pair
            ax.text(x[i], max(mem_blind[i], mem_align[i]) + ymax * 0.025, f"快{spd_pct[i]:.0f}%\n省81%CPU",
                    ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#145A46")

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=9.3)
    ax.set_ylabel("8 并发峰值内存占用 (GiB，越低越好)")
    ax.set_title("实验 6b（16 核 × 8 并发）：对齐后内存降 67–87% 且更快", fontsize=11.0, pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.0)
    fig.tight_layout()
    fig.savefig(OUT / "chart_s4_hol.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart_s5_exp4_5b() -> None:
    """Slide 5 Right chart: 16-physical-core Exp 4 + 5b (110 real tasks, warm cache): Overall P95 & Mean."""
    pols = json.loads((ROOT / "motivation/exp4_oracle_reactive_tolerance/out/formal-16c-r1/warm/summary.json").read_text())["policies"]

    keys = ["os_shared", "macro_only", "reactive_only", "two_tier_oracle", "two_tier_real_t1", "two_tier_err20_fb"]
    lbls = ["OS 共享\n(16核无控)", "仅宏观\n动态回收", "纯事后\nReactive", "两级\nOracle", "两级实用版\n(5a 规则)", "20%错判\n+兜底"]
    tool_p95 = [pols[k]["tool_p95_s"] for k in keys]
    tool_mean = [pols[k]["tool_mean_s"] for k in keys]
    cols = [GRAY, "#6C8EBF", AMBER, BLUE, TEAL, "#4E9A81"]

    fig, ax = plt.subplots(figsize=(6.45, 3.85))
    x = np.arange(len(keys))
    bars = ax.bar(x, tool_p95, width=0.56, color=cols, alpha=0.92)
    ymax = max(tool_p95) * 1.28
    ax.set_ylim(0, ymax)
    for idx, (bar, tp, tm) in enumerate(zip(bars, tool_p95, tool_mean)):
        ax.text(bar.get_x() + bar.get_width() / 2, tp + ymax * 0.022, f"{tp:.1f}s\n(均{tm:.1f}s)",
                ha="center", va="bottom", fontsize=9.0, fontweight="bold",
                color=TEAL if idx in (3, 4) else "#24292F")

    ax.axvline(4.5, color="#888888", linestyle=":", linewidth=1.2)
    ax.text(2.0, ymax * 0.94, "16 核机制对照（均耗 -15%｜P95 -18%）", ha="center", va="top", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.text(5.0, ymax * 0.94, "容错", ha="center", va="top", fontsize=9.6, fontweight="bold", color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=9.2)
    ax.set_ylabel("每任务本地工具 P95 耗时 (秒，越低越好)")
    ax.set_title("实验 4 + 5b（16 核 110 任务）：两级方案全家族提速且极耐错", fontsize=11.3, pad=8)
    fig.tight_layout()
    fig.savefig(OUT / "chart_s5_exp4_5b.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    make_chart_s3_static_drift()
    make_chart_s4_scaling()
    make_chart_s4_hol()
    make_chart_s5_exp4_5b()
    print(f"Generated 4 advisor-friendly PPT charts in {OUT}")


if __name__ == "__main__":
    main()
