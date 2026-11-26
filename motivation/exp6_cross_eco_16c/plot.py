#!/usr/bin/env python3
"""Generate publication-grade PNG+PDF figures for Experiment 6 (16-core cross-ecosystem generality)."""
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

_fonts: list[str] = []
for _ttc in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
):
    if Path(_ttc).exists():
        fm.fontManager.addfont(_ttc)
        _name = fm.FontProperties(fname=_ttc).get_name()
        if _name not in _fonts:
            _fonts.append(_name)
_fonts.extend(["Noto Sans CJK SC", "DejaVu Sans"])
plt.rcParams["font.sans-serif"] = _fonts
plt.rcParams["axes.unicode_minus"] = False

C_GRAY = "#6E7781"
C_RED = "#C0392B"
C_AMBER = "#D68910"
C_BLUE = "#2B5B84"
C_TEAL = "#1B7A5E"
C_NAVY = "#1F4E79"


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig1_scaling(s6a: dict[str, Any], out_dir: Path) -> None:
    order = [w for w in ("py_bcb726", "py_swe_zarr", "node_test", "go_test", "cpp_ninja", "rust_cargo", "util_zstd") if w in s6a]
    labels = [s6a[w]["ecosystem"] + "\n" + w.split("_", 1)[-1] for w in order]
    speedups = [s6a[w]["speedup_1_to_16"] for w in order]
    infls = [s6a[w]["cpu_inflation_1_to_16"] for w in order]
    colors = [C_RED if s6a[w]["scaling_class"] == "low_parallel_oversub" else C_TEAL for w in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)
    x = np.arange(len(order))

    b1 = ax1.bar(x, speedups, color=colors, width=0.58)
    ax1.axhline(1.0, color="#333", linestyle="--", linewidth=1.0, label="1.0× (加核无加速)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("1 核 → 16 物理核墙钟加速比（越高越快）", fontsize=10.5)
    ax1.set_title("(a) 6 大生态 1→16 核真实加速比分化", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(speedups) * 1.24)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=9)
    for bar, v in zip(b1, speedups):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.2f}×", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    b2 = ax2.bar(x, infls, color=[C_RED if v > 1.5 else C_BLUE for v in infls], width=0.58)
    ax2.axhline(1.0, color="#333", linestyle="--", linewidth=1.0, label="1.0× (无额外 CPU 膨胀)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("1 核 → 16 核总 CPU 时间膨胀倍数", fontsize=10.5)
    ax2.set_title("(b) 16 核默认配置下的 CPU 时间膨胀", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, max(infls) * 1.25)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)
    for bar, v in zip(b2, infls):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}×", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    save_fig(fig, out_dir, "fig1_cross_eco_scaling_16c")


def plot_fig2_concurrent(s6b: dict[str, Any], out_dir: Path) -> None:
    bids = [b for b in ("python_real_heavy", "node_test", "go_test", "cpp_ninja", "util_zstd") if b in s6b]
    short = {"python_real_heavy": "Python\n(实测重调用)", "node_test": "Node.js\n(node --test)", "go_test": "Go\n(go test)", "cpp_ninja": "C++\n(ninja+g++)", "util_zstd": "通用工具\n(zstd -T0)"}
    pols = [
        ("os_shared_blind", "盲目共享 (无控)", C_RED),
        ("shared_p1", "一刀切 p=1", C_AMBER),
        ("slot_k4_c4_aligned", "4槽×4核对齐", C_BLUE),
        ("slot_k8_c2_aligned", "8槽×2核对齐", C_TEAL),
    ]
    pols = [p for p in pols if all(p[0] in s6b[b]["policies"] for b in bids)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    x = np.arange(len(bids))
    w = 0.78 / len(pols)

    # Panel (a): Normalized per-agent mean completion latency (os_shared_blind = 1.0)
    all_vals_a: list[float] = []
    for i, (pk, plab, col) in enumerate(pols):
        vals = [s6b[b]["policies"][pk]["agent_mean_s"] / s6b[b]["policies"]["os_shared_blind"]["agent_mean_s"] for b in bids]
        all_vals_a.extend(vals)
        bars = ax1.bar(x + (i - (len(pols) - 1) / 2) * w, vals, width=w * 0.90, color=col, label=plab)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.axhline(1.0, color="#333", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short[b] for b in bids], fontsize=9.5)
    ax1.set_ylabel("单 Agent 平均耗时（相对盲目共享 = 1.0）", fontsize=10)
    ax1.set_title("(a) 16 核 × 8 并发：单 Agent 耗时对比（越低越好）", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(all_vals_a) * 1.18)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): CPU PSI some %
    for i, (pk, plab, col) in enumerate(pols):
        vals = [s6b[b]["policies"][pk]["psi_some_pct"] for b in bids]
        bars = ax2.bar(x + (i - (len(pols) - 1) / 2) * w, vals, width=w * 0.90, color=col, label=plab)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([short[b] for b in bids], fontsize=9.5)
    ax2.set_ylabel("CPU PSI `some` 阻塞占比 (%)", fontsize=10)
    ax2.set_title("(b) 16 核 × 8 并发：CPU 排队争抢压制效果（越低越好）", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=len(pols), frameon=True, framealpha=0.96, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    save_fig(fig, out_dir, "fig2_cross_eco_concurrent_16c")


def plot_fig3_pids_mem(s6b: dict[str, Any], out_dir: Path) -> None:
    bids = [b for b in ("python_real_heavy", "node_test", "go_test", "cpp_ninja", "util_zstd") if b in s6b]
    short = {"python_real_heavy": "Python", "node_test": "Node.js", "go_test": "Go", "cpp_ninja": "C++\n(ninja)", "util_zstd": "zstd"}
    best_align = "slot_k8_c2_aligned" if all("slot_k8_c2_aligned" in s6b[b]["policies"] for b in bids) else "slot_k4_c4_aligned"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)
    x = np.arange(len(bids))
    w = 0.34

    p_blind = [s6b[b]["policies"]["os_shared_blind"]["peak_pids"] for b in bids]
    p_align = [s6b[b]["policies"][best_align]["peak_pids"] for b in bids]
    b1 = ax1.bar(x - w / 2, p_blind, width=w, color=C_RED, label="盲目共享 (无控)")
    b2 = ax1.bar(x + w / 2, p_align, width=w, color=C_TEAL, label="核预算与并行度对齐")
    for bar, v in zip(b1, p_blind):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_RED)
    for bar, v in zip(b2, p_align):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short[b] for b in bids], fontsize=10)
    ax1.set_ylabel("峰值并发进程/线程组数 (PIDs)", fontsize=10)
    ax1.set_title("(a) 跨生态峰值 PIDs 爆炸抑制", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(p_blind) * 1.22)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    m_blind = [s6b[b]["policies"]["os_shared_blind"]["peak_mem_mib"] / 1024.0 for b in bids]
    m_align = [s6b[b]["policies"][best_align]["peak_mem_mib"] / 1024.0 for b in bids]
    b3 = ax2.bar(x - w / 2, m_blind, width=w, color=C_RED, label="盲目共享 (无控)")
    b4 = ax2.bar(x + w / 2, m_align, width=w, color=C_TEAL, label="核预算与并行度对齐")
    for bar, v in zip(b3, m_blind):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_RED)
    for bar, v in zip(b4, m_align):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_TEAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels([short[b] for b in bids], fontsize=10)
    ax2.set_ylabel("cgroup 峰值内存占用 (GiB)", fontsize=10)
    ax2.set_title("(b) 并行度对齐带来的峰值内存连带收益", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, max(m_blind + m_align) * 1.25)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)

    save_fig(fig, out_dir, "fig3_cross_eco_pids_memory")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    args = p.parse_args()
    summary = json.loads((args.dir / "summary.json").read_text(encoding="utf-8"))
    fig_dir = args.dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    plot_fig1_scaling(summary["exp6a"], fig_dir)
    plot_fig2_concurrent(summary["exp6b"], fig_dir)
    plot_fig3_pids_mem(summary["exp6b"], fig_dir)
    print(f"Generated 3 figures -> {fig_dir}")


if __name__ == "__main__":
    main()
