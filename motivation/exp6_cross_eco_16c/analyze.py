#!/usr/bin/env python3
"""Analyze Experiment 6 (16-core cross-ecosystem scaling & concurrent oversubscription) -> summary.json + REPORT.md."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np


def mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


def analyze_6a(data: dict[str, Any]) -> dict[str, Any]:
    by_wid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in data["records"]:
        by_wid[r["wid"]].append(r)

    out: dict[str, Any] = {}
    for wid, recs in by_wid.items():
        by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_cfg[r["config"]].append(r)
        cfgs: dict[str, Any] = {}
        for cn, rs in by_cfg.items():
            cfgs[cn] = {
                "n": len(rs),
                "ok": sum(1 for r in rs if r["ok"]),
                "wall_mean_s": mean([r["wall_s"] for r in rs]),
                "cpu_mean_s": mean([r["cpu_s"] for r in rs]),
                "peak_mem_mib": mean([r["peak_mem_mib"] for r in rs]),
                "peak_pids": max(r["peak_pids"] for r in rs),
                "psi_some_pct": mean([r["cpu_psi_some_frac"] * 100.0 for r in rs]),
            }
        w1 = cfgs["1c"]["wall_mean_s"]
        c1 = cfgs["1c"]["cpu_mean_s"]
        w16 = cfgs["16c"]["wall_mean_s"]
        c16 = cfgs["16c"]["cpu_mean_s"]
        wp1 = cfgs["16c_p1"]["wall_mean_s"]
        cp1 = cfgs["16c_p1"]["cpu_mean_s"]
        out[wid] = {
            "ecosystem": recs[0]["ecosystem"],
            "label": recs[0]["label"],
            "scaling_class": recs[0]["scaling_class"],
            "configs": cfgs,
            "speedup_1_to_16": (w1 / w16) if w16 > 0 else 0.0,
            "cpu_inflation_1_to_16": (c16 / c1) if c1 > 0 else 0.0,
            "p1_vs_16c_wall_ratio": (wp1 / w16) if w16 > 0 else 0.0,
            "p1_vs_16c_cpu_saving_pct": ((1.0 - cp1 / c16) * 100.0) if c16 > 0 else 0.0,
        }
    return out


def analyze_6b(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bid, binfo in data["batches"].items():
        by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in binfo["trials"]:
            by_pol[tr["policy"]].append(tr)
        pols: dict[str, Any] = {}
        for pname, trs in by_pol.items():
            lats = [c["total_s"] for tr in trs for c in tr["calls"]]
            execs = [c["exec_s"] for tr in trs for c in tr["calls"]]
            waits = [c["wait_s"] for tr in trs for c in tr["calls"]]
            pols[pname] = {
                "n_trials": len(trs),
                "valid_trials": sum(1 for tr in trs if tr["all_ok"]),
                "makespan_mean_s": mean([tr["makespan_s"] for tr in trs]),
                "agent_mean_s": mean(lats),
                "agent_p95_s": pct(lats, 95),
                "exec_mean_s": mean(execs),
                "wait_mean_s": mean(waits),
                "cpu_mean_s": mean([tr["telemetry"]["root"]["cpu_s"] for tr in trs]),
                "psi_some_pct": mean([tr["telemetry"]["root"]["cpu_psi_some_frac"] * 100.0 for tr in trs]),
                "peak_mem_mib": mean([tr["telemetry"]["root"]["peak_mem_mib"] for tr in trs]),
                "peak_pids": mean([float(tr["telemetry"]["root"]["peak_pids"]) for tr in trs]),
                "smt_busy_max": max((tr["telemetry"]["smt_sibling_busy_mean"] or 0.0) for tr in trs),
            }
        out[bid] = {
            "label": binfo["label"],
            "scaling_class": binfo["scaling_class"],
            "n_agents": binfo["n_agents"],
            "policies": pols,
        }
    return out


def write_report(meta: dict[str, Any], vis: dict[str, Any], s6a: dict[str, Any], s6b: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# 实验 6：16 物理核跨生态工具并行超订与核预算对齐验证报告")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：`{meta['generated_utc']}`；总耗时：`{meta['total_elapsed_s']:.1f} s`")
    lines.append(
        f"- 硬件隔离：Linux cgroup v2 委托 `cpuset` 绑定 NUMA {meta['numa_node']} 的 **16 个独立物理核** `{meta['cpus']}`（无 swap，48 GiB）；"
        f"重复 `{meta['repeats']}` 轮（轮换顺序防漂移）；退出后 cgroup 残留：`{meta['cgroup_leftover']}`。"
    )
    lines.append("")
    lines.append("## 1. OS 核数可见性诊断（16 物理核 `cpuset` 内各运行时返回值）")
    lines.append("")
    lines.append("| 探测接口 | 返回核数 | 系统含义 |")
    lines.append("| :--- | :---: | :--- |")
    lines.append(f"| `nproc`（遵循亲和性） | `{vis.get('nproc')}` | 感知到 16 核 `cpuset`（但在 8 并发 Agent 下每个工具仍按 16 核拉满 → 8× 超订） |")
    lines.append(f"| `nproc --all` | `{vis.get('nproc_all')}` | 返回整机 128 逻辑核 |")
    lines.append(f"| Python `os.cpu_count()` | `{vis.get('python_os_cpu_count')}` | **无视 cgroup cpuset，直接返回整机 128 核！** |")
    lines.append(f"| Python `len(os.sched_getaffinity(0))` | `{vis.get('python_sched_getaffinity')}` | 感知到 16 核 `cpuset` |")
    lines.append(f"| Node.js `os.cpus().length` | `{vis.get('node_os_cpus_length')}` | **无视 cgroup cpuset，直接返回整机 128 核！**（大量第三方库以此设 worker 数） |")
    lines.append(f"| Node.js `os.availableParallelism()` | `{vis.get('node_available_parallelism')}` | 感知到 16 核 `cpuset`（默认 `node --test` 起 15 进程） |")
    lines.append("")

    lines.append("## 2. 实验 6a：6 大生态 1→16 物理核单任务扩展分化与算力膨胀")
    lines.append("")
    lines.append("| 生态 / 工作负载 | 类型 | 1 核墙钟 | 4 核墙钟 | 16 核墙钟 | 1→16 核加速比 | 1→16 核 CPU 膨胀 | `16c_p1` 墙钟/16c | `16c_p1` 省 CPU | 16 核峰值 PIDs |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for wid, info in s6a.items():
        c = info["configs"]
        lines.append(
            f"| {info['label']} | `{info['scaling_class']}` | {c['1c']['wall_mean_s']:.2f}s | {c['4c']['wall_mean_s']:.2f}s | "
            f"{c['16c']['wall_mean_s']:.2f}s | **{info['speedup_1_to_16']:.2f}×** | **{info['cpu_inflation_1_to_16']:.2f}×** | "
            f"{info['p1_vs_16c_wall_ratio']:.2f}× | {info['p1_vs_16c_cpu_saving_pct']:+.1f}% | {c['16c']['peak_pids']} |"
        )
    lines.append("")

    lines.append("## 3. 实验 6b：16 物理核 × 8 并发 Agent 跨生态互殴对照（盲目共享 vs 一刀切 p=1 vs 槽位并行度对齐）")
    lines.append("")
    for bid, binfo in s6b.items():
        lines.append(f"### {binfo['label']}")
        lines.append("")
        lines.append("| 策略 | 有效/总 | Makespan | 单 Agent 均耗 | 单 Agent P95 | 总 CPU (s) | CPU PSI (`some`) | 峰值内存 (MiB) | 峰值 PIDs |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for pname in ("os_shared_blind", "shared_p1", "slot_k4_c4_aligned", "slot_k8_c2_aligned"):
            if pname not in binfo["policies"]:
                continue
            p = binfo["policies"][pname]
            lines.append(
                f"| `{pname}` | {p['valid_trials']}/{p['n_trials']} | **{p['makespan_mean_s']:.2f}s** | "
                f"**{p['agent_mean_s']:.2f}s** | {p['agent_p95_s']:.2f}s | {p['cpu_mean_s']:.1f} | "
                f"{p['psi_some_pct']:.1f}% | {p['peak_mem_mib']:.0f} | {p['peak_pids']:.0f} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    args = p.parse_args()

    meta = json.loads((args.dir / "run_meta.json").read_text(encoding="utf-8"))
    vis = json.loads((args.dir / "exp6_visibility.json").read_text(encoding="utf-8"))
    d6a = json.loads((args.dir / "exp6_6a.json").read_text(encoding="utf-8"))
    d6b = json.loads((args.dir / "exp6_6b.json").read_text(encoding="utf-8"))

    s6a = analyze_6a(d6a)
    s6b = analyze_6b(d6b)
    summary = {"meta": meta, "visibility": vis, "exp6a": s6a, "exp6b": s6b}
    (args.dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(meta, vis, s6a, s6b, args.dir / "REPORT.md")
    print(f"Wrote summary.json and REPORT.md -> {args.dir}")


if __name__ == "__main__":
    main()
