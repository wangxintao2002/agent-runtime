#!/usr/bin/env python3
"""Generate publication-grade Chinese figures (PNG 300 dpi + PDF) for Experiment 5a."""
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
    "t0": "#7F8C8D",
    "t1_rule": "#E69F00",
    "t1a": "#56B4E9",
    "t1b": "#0072B2",
    "t2": "#009E73",
    "accent": "#D55E00",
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
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.4,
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


def plot_fig1_regression_ladder(res: dict[str, Any], fig_dir: Path) -> None:
    """Fig 1: Feature ladder regression performance (Duration & CPU) on Full-Task Holdout."""
    pA = res["protocols"]["full_task_holdout"]
    stages = [
        ("T0_tool_name_median", "T0\n仅工具名\n(中位数)"),
        ("T1_cmd_class_median", "T1\n子命令大类\n(中位数)"),
        ("T1a_cmd_struct__Ridge", "T1a\n结构特征\n(Ridge)"),
        ("T1a_cmd_struct__RandomForest", "T1a\n结构特征\n(RF)"),
        ("T1b_cmd_tfidf__RandomForest", "T1b\n+命令文本\n(RF)"),
        ("T2_causal_hist__RandomForest", "T2\n+因果历史\n(RF)"),
        ("T2_causal_hist__HistGBDT", "T2\n+因果历史\n(GBDT)"),
    ]
    labels = [s[1] for s in stages]
    x = np.arange(len(stages))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.6))

    # Panel (a): Log10-MAE (lower is better) for Duration and CPU
    dur_lmae = [pA["duration_regression"][k]["overall"]["log10_mae"] for k, _ in stages]
    cpu_lmae = [pA["cpu_regression"][k]["overall"]["log10_mae"] for k, _ in stages]

    b1 = ax1.bar(x - w / 2, dur_lmae, width=w, color=PALETTE["t1b"], alpha=0.9, label="工具时长 Log10-MAE (n=6,069)")
    b2 = ax1.bar(x + w / 2, cpu_lmae, width=w, color=PALETTE["accent"], alpha=0.88, label="可归因 CPU Log10-MAE (n=5,977)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Log10-MAE（越低越好）")
    ax1.set_ylim(0, max(max(dur_lmae), max(cpu_lmae)) * 1.24)
    ax1.set_title("(a) 全任务 5 折留出：对数尺度误差阶梯下降")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel (b): Spearman rank correlation (higher is better)
    dur_rho = [pA["duration_regression"][k]["overall"]["spearman_rho"] for k, _ in stages]
    cpu_rho = [pA["cpu_regression"][k]["overall"]["spearman_rho"] for k, _ in stages]

    b3 = ax2.bar(x - w / 2, dur_rho, width=w, color=PALETTE["t1b"], alpha=0.9, label="工具时长 Spearman ρ")
    b4 = ax2.bar(x + w / 2, cpu_rho, width=w, color=PALETTE["t2"], alpha=0.88, label="可归因 CPU Spearman ρ")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Spearman 秩相关系数 ρ（越高越好）")
    ax2.set_ylim(0, 1.12)
    ax2.set_title("(b) 全任务 5 折留出：排序相关性阶梯提升")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_feature_ladder_regression")


def plot_fig2_high_cpu_curves(res: dict[str, Any], fig_dir: Path) -> None:
    """Fig 2: High-CPU (>=2.0 CPU·s) Recall vs FPR AND Captured Total Attributable CPU Share vs FPR."""
    pA = res["protocols"]["full_task_holdout"]["high_cpu_ge2"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))

    curves = [
        ("T0_tool_name__Logistic", "T0 仅工具名 (Logistic)", PALETTE["t0"], "--", 1.8),
        ("T1a_cmd_struct__RandomForest", "T1a +命令结构 (RF)", PALETTE["t1a"], "-.", 2.0),
        ("T1b_cmd_tfidf__RandomForest", "T1b +命令文本 (RF)", PALETTE["t1b"], "-", 2.1),
        ("T2_causal_hist__RandomForest", "T2 +因果历史 (RF)", PALETTE["t2"], "-", 2.3),
    ]
    for key, lbl, col, ls, lw in curves:
        pts = pA[key].get("curve", [])
        if not pts:
            continue
        fprs = [q["fpr_pct"] for q in pts]
        tprs = [q["recall_pct"] for q in pts]
        cpus = [q["tp_cpu_share_pct"] for q in pts]
        auc_v = pA[key]["roc_auc"]
        ax1.plot(fprs, tprs, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC={auc_v:.3f})")
        ax2.plot(fprs, cpus, color=col, linestyle=ls, linewidth=lw, label=lbl)

    # Mark discrete rule baselines explicitly so T0/T1 rules are visible
    bash_op = pA["T0_rule_all_bash"]["op_p05"]
    cmd_op = pA["T1_rule_test_or_py"]["op_p05"]
    rf2_op = pA["T2_causal_hist__RandomForest"]["op_p05"]
    rf2_cal = pA["T2_causal_hist__RandomForest"]["op_train_fpr05"]

    for ax, y_key, y_mult, y_inset in [
        (ax1, "recall_tpr", 100.0, (86.0, 101.2)),
        (ax2, "tp_share_of_total_attributable_cpu_pct", 1.0, (81.5, 92.5)),
    ]:
        bx, by = bash_op["fpr"] * 100.0, bash_op[y_key] * y_mult
        cx, cy = cmd_op["fpr"] * 100.0, cmd_op[y_key] * y_mult
        rx, ry = rf2_op["fpr"] * 100.0, rf2_op[y_key] * y_mult
        kx, ky = rf2_cal["fpr"] * 100.0, rf2_cal[y_key] * y_mult

        ax.scatter([bx], [by], color=PALETTE["t0"], marker="X", s=75, zorder=6, edgecolor="black")
        ax.annotate(
            f"全Bash判高\n(FPR={bx:.1f}%)",
            xy=(bx, by), xytext=(bx + 4, by - 16),
            arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
            fontsize=8.1, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#666666", alpha=0.94),
        )
        ax.scatter([cx], [cy], color=PALETTE["t1_rule"], marker="D", s=65, zorder=6, edgecolor="black", label="T1 简单规则 (test/py, FPR=4.6%)")
        ax.scatter([rx], [ry], color=PALETTE["accent"], marker="*", s=130, zorder=7, edgecolor="black", label="T2 RF (P≥0.5, FPR=0.6%)")
        ax.scatter([kx], [ky], color=PALETTE["purple"], marker="^", s=55, zorder=7, edgecolor="black", label="T2 RF (折内校准 FPR≤5%, 实测4.3%)")

        # Low-FPR zoom inset (0-8%) so curves & operating points are clearly legible
        ins = ax.inset_axes([0.14, 0.36, 0.42, 0.43])
        for key, _, col, ls, lw in curves[1:]:
            pts = pA[key].get("curve", [])
            if not pts:
                continue
            ins.plot(
                [q["fpr_pct"] for q in pts],
                [q["recall_pct"] if y_key == "recall_tpr" else q["tp_cpu_share_pct"] for q in pts],
                color=col, linestyle=ls, linewidth=lw,
            )
        if y_key != "recall_tpr":
            ins.axhline(bash_op["true_high_share_of_total_cpu_pct"], color="#444444", linestyle=":", linewidth=1.0)
        ins.scatter([cx], [cy], color=PALETTE["t1_rule"], marker="D", s=45, zorder=6, edgecolor="black")
        ins.scatter([rx], [ry], color=PALETTE["accent"], marker="*", s=95, zorder=7, edgecolor="black")
        ins.scatter([kx], [ky], color=PALETTE["purple"], marker="^", s=50, zorder=7, edgecolor="black")
        ins.annotate(
            f"T2 P≥0.5\n({rx:.1f}%, {ry:.1f}%)",
            xy=(rx, ry), xytext=(rx + 1.4, ry - (4.2 if y_key == "recall_tpr" else 3.6)),
            arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=0.9),
            fontsize=7.3, color="#222222",
        )
        ins.annotate(
            f"T1 规则\n({cx:.1f}%, {cy:.1f}%)",
            xy=(cx, cy), xytext=(cx + 0.6, cy - (6.8 if y_key == "recall_tpr" else 5.2)),
            arrowprops=dict(arrowstyle="->", color="#9a6700", lw=0.9),
            fontsize=7.3, color="#222222",
        )
        ins.set_xlim(-0.2, 8.2)
        ins.set_ylim(*y_inset)
        ins.set_title("低误报区放大 (FPR 0–8%)", fontsize=8.0, pad=3)
        ins.tick_params(labelsize=7.4)
        ins.grid(True, alpha=0.3, linestyle="--")

    # Reference ceiling: true high-CPU share of total attributable CPU
    ceil_cpu = bash_op["true_high_share_of_total_cpu_pct"]
    ax2.axhline(ceil_cpu, color="#444444", linestyle=":", linewidth=1.3, label=f"理论上限 (真高CPU占总CPU {ceil_cpu:.1f}%)")

    ax1.set_xlim(-2, 102)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("误报率 FPR (%)")
    ax1.set_ylabel("高 CPU 调用识别率 Recall / TPR (%)")
    ax1.set_title("(a) 全任务留出：高 CPU 调用 (≥2.0 CPU·s) ROC 曲线")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.8)

    ax2.set_xlim(-2, 102)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("误报率 FPR (%)")
    ax2.set_ylabel("正确识别高 CPU (TP) 占可归因总 CPU 比例 (%)")
    ax2.set_title("(b) 正确识别的高 CPU 调用捕获的总 CPU 占比 vs 误报率")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_high_cpu_detection_curves")


def plot_fig3_swe_repo_holdout(res: dict[str, Any], fig_dir: Path) -> None:
    """Fig 3: SWE Unseen-Repo Generalization (SWE-only & Full-corpus train) vs Full-Task Holdout."""
    pA_swe_t1a_lr = res["protocols"]["full_task_holdout"]["high_cpu_ge2"]["T1a_cmd_struct__Logistic"]["by_family"]["swe"]["op_p05"]
    pA_swe_t2_p05 = res["protocols"]["full_task_holdout"]["high_cpu_ge2"]["T2_causal_hist__RandomForest"]["by_family"]["swe"]["op_p05"]
    pA_swe_t2_bal = res["protocols"]["full_task_holdout"]["high_cpu_ge2"]["T2_causal_hist__RandomForest"]["by_family"]["swe"]["op_balanced"]
    pB1 = res["protocols"]["swe_repo_holdout_swe_only"]["high_cpu_ge2"]
    pB2 = res["protocols"]["swe_repo_holdout_full_train"]["high_cpu_ge2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    # Panel (a): SWE-only Repo Holdout (21 unseen repos) showing honest ladder including TF-IDF drop & calibrated FPR<=5%
    items = [
        ("T0 全Bash\n规则", pB1["T0_rule_all_bash"]["op_p05"]),
        ("T1 命令规则\n(test/py)", pB1["T1_rule_test_or_py"]["op_p05"]),
        ("T1a 结构\nLogistic", pB1["T1a_cmd_struct__Logistic"]["op_p05"]),
        ("T1a 结构\nRF(校准)", pB1["T1a_cmd_struct__RandomForest"]["op_train_fpr05"]),
        ("T1b +文本\nRF(校准)", pB1["T1b_cmd_tfidf__RandomForest"]["op_train_fpr05"]),
        ("T2 +历史\nRF(校准)", pB1["T2_causal_hist__RandomForest"]["op_train_fpr05"]),
    ]
    x = np.arange(len(items))
    w = 0.27
    rec = [100.0 * (it[1]["recall_tpr"] or 0.0) for it in items]
    fpr = [100.0 * (it[1]["fpr"] or 0.0) for it in items]
    cap = [it[1]["tp_share_of_total_attributable_cpu_pct"] for it in items]

    ax1.bar(x - w, rec, width=w, color=PALETTE["t1b"], label="高 CPU 识别率 Recall (%)")
    ax1.bar(x, fpr, width=w, color=PALETTE["accent"], label="误报率 FPR (%)")
    ax1.bar(x + w, cap, width=w, color=PALETTE["t2"], label="TP 占 SWE 可归因总 CPU (%)")
    for idx in range(len(items)):
        ax1.text(idx - w, rec[idx] + 1.4, f"{rec[idx]:.1f}" if rec[idx] < 99.9 else "100", ha="center", va="bottom", fontsize=7.1)
        ax1.text(idx, fpr[idx] + 1.4, f"{fpr[idx]:.1f}", ha="center", va="bottom", fontsize=7.1)
        ax1.text(idx + w, cap[idx] + 1.4, f"{cap[idx]:.1f}", ha="center", va="bottom", fontsize=7.1)

    swe_ceil = pB1["T0_rule_all_bash"]["op_p05"]["true_high_share_of_total_cpu_pct"]
    ax1.axhline(swe_ceil, color="#444444", linestyle=":", linewidth=1.1, label=f"SWE 真高CPU上限 ({swe_ceil:.1f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=8.0)
    ax1.set_ylabel("百分比 (%)")
    ax1.set_ylim(0, 122)
    ax1.set_title("(a) SWE 21 仓库留出（SWE-only 训练；标注“校准”为折内 FPR≤5%）")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.7, ncol=2)

    # Panel (b): Task Holdout vs Repo Holdout (SWE-only) vs Repo Holdout (Full-corpus train)
    compare = [
        ("SWE 任务留出\n(同仓库可见)", pA_swe_t1a_lr, pA_swe_t2_p05, pA_swe_t2_bal),
        ("SWE 仓库留出\n(B1: SWE-only)", pB1["T1a_cmd_struct__Logistic"]["op_p05"], pB1["T2_causal_hist__RandomForest"]["op_p05"], pB1["T2_causal_hist__RandomForest"]["op_balanced"]),
        ("SWE 仓库留出\n(B2: 全语料训练)", pB2["T1a_cmd_struct__Logistic"]["op_p05"], pB2["T2_causal_hist__RandomForest"]["op_p05"], pB2["T2_causal_hist__RandomForest"]["op_balanced"]),
    ]
    xc = np.arange(len(compare))
    wc = 0.25
    lr_cap = [c[1]["tp_share_of_total_attributable_cpu_pct"] for c in compare]
    t2_p05_cap = [c[2]["tp_share_of_total_attributable_cpu_pct"] for c in compare]
    t2_bal_cap = [c[3]["tp_share_of_total_attributable_cpu_pct"] for c in compare]
    lr_fpr = [100.0 * (c[1]["fpr"] or 0.0) for c in compare]
    t2_p05_fpr = [100.0 * (c[2]["fpr"] or 0.0) for c in compare]
    t2_bal_fpr = [100.0 * (c[3]["fpr"] or 0.0) for c in compare]

    ax2.bar(xc - wc, lr_cap, width=wc, color=PALETTE["t1a"], label="T1a Logistic (P≥0.5): TP 占 SWE 总 CPU")
    ax2.bar(xc, t2_p05_cap, width=wc, color=PALETTE["t1b"], label="T2 RF (P≥0.5): TP 占 SWE 总 CPU")
    ax2.bar(xc + wc, t2_bal_cap, width=wc, color=PALETTE["t2"], label="T2 RF (balanced): TP 占 SWE 总 CPU")
    for idx in range(len(compare)):
        ax2.text(idx - wc, lr_cap[idx] + 1.4, f"{lr_cap[idx]:.1f}%\n(FPR {lr_fpr[idx]:.1f}%)", ha="center", va="bottom", fontsize=7.1, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82))
        ax2.text(idx, t2_p05_cap[idx] + 1.4, f"{t2_p05_cap[idx]:.1f}%\n(FPR {t2_p05_fpr[idx]:.1f}%)", ha="center", va="bottom", fontsize=7.1, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82))
        ax2.text(idx + wc, t2_bal_cap[idx] + 1.4, f"{t2_bal_cap[idx]:.1f}%\n(FPR {t2_bal_fpr[idx]:.1f}%)", ha="center", va="bottom", fontsize=7.1, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82))

    ax2.axhline(swe_ceil, color="#444444", linestyle=":", linewidth=1.1, label=f"SWE 真高CPU上限 ({swe_ceil:.1f}%)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in compare], fontsize=8.6)
    ax2.set_ylabel("TP 占 SWE 可归因总 CPU 比例 (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) SWE 跨任务 vs 跨未见仓库泛化对比（含对应误报率）")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.7)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_swe_repo_holdout")


def plot_fig4_duration_buckets_and_coverage(res: dict[str, Any], fig_dir: Path) -> None:
    """Fig 4: 3-tier duration classification Macro-F1 & Confusion Matrix (Full-Task Holdout)."""
    pA = res["protocols"]["full_task_holdout"]["duration_3tier"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    models = [
        ("T0_tool_name__Logistic", "T0 仅工具名\n(Logistic)"),
        ("T1a_cmd_struct__Logistic", "T1a 结构\n(Logistic)"),
        ("T1a_cmd_struct__RandomForest", "T1a 结构\n(RF)"),
        ("T1b_cmd_tfidf__RandomForest", "T1b +文本\n(RF)"),
        ("T2_causal_hist__RandomForest", "T2 +历史\n(RF)"),
        ("T2_causal_hist__HistGBDT", "T2 +历史\n(GBDT)"),
    ]
    x = np.arange(len(models))
    w = 0.35
    acc = [pA[k]["accuracy"] * 100.0 for k, _ in models]
    mf1 = [pA[k]["macro_f1"] * 100.0 for k, _ in models]

    b1 = ax1.bar(x - w / 2, acc, width=w, color=PALETTE["t1b"], label="总体准确率 Accuracy (%)")
    b2 = ax1.bar(x + w / 2, mf1, width=w, color=PALETTE["t2"], label="三档 Macro-F1 (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in models], fontsize=8.3)
    ax1.set_ylabel("百分比 (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) 轻/中/重三档时长分类（n=6,069；重档仅占 0.3%）")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.4)

    # Panel (b): Row-normalized confusion matrix for T2_causal_hist__RandomForest
    cm = np.array(pA["T2_causal_hist__RandomForest"]["confusion_matrix"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, np.maximum(row_sums, 1.0)) * 100.0
    im = ax2.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    tier_lbls = ["轻 <0.5s", "中 0.5-5s", "重 >=5s"]
    for i in range(3):
        for j in range(3):
            cnt = int(cm[i, j])
            pct = cm_pct[i, j]
            col = "white" if pct > 55 else "#111111"
            ax2.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(tier_lbls)
    ax2.set_yticks(range(3))
    ax2.set_yticklabels(tier_lbls)
    ax2.set_xlabel("预测时长档位")
    ax2.set_ylabel("真实时长档位")
    ax2.grid(False)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("行归一化比例 (%)")
    ax2.set_title("(b) T2 随机森林三档混淆矩阵（全任务留出）")

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_duration_buckets_and_cm")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", type=Path, required=True)
    args = p.parse_args()

    setup_style()
    res = json.loads((args.in_dir / "results.json").read_text(encoding="utf-8"))
    fig_dir = args.in_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_regression_ladder(res, fig_dir)
    plot_fig2_high_cpu_curves(res, fig_dir)
    plot_fig3_swe_repo_holdout(res, fig_dir)
    plot_fig4_duration_buckets_and_coverage(res, fig_dir)
    print(f"Generated 4 figures (PNG + PDF) in {fig_dir}")


if __name__ == "__main__":
    main()
