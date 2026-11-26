# Step 3 Benchmark Report: 16-Core Real Claude Code (`v2.1.310`) Dynamic Phase-Shift, 6-Baseline Comparison & Ablation

- **Date**: 2026-11-26
- **Hardware**: 16 clean physical cores on NUMA 1 (`35,36,38,39,40,42,43,44,46,48,49,51,53,54,55,58`), delegated Linux cgroup v2 (`cpuset + memory + pids`), `memory.max = 16.0 GiB`, `memory.swap.max = 0`.
- **Workload**: **36 concurrent real `/home/wxt/.local/bin/claude` (`v2.1.310`) CLI sessions** + real 8-worker BM25+FAISS Wikipedia retrieval service spanning 3 continuous dynamic phases:
  - **Phase 1**: 8 real QA retrieval agents + 4 light inspect agents
  - **Phase 2**: QA agents enter 9s remote `LLM_INFLIGHT` thinking while 16 real heavy agents erupt (`4 C++ ninja + 4 Go test + 4 Node --test + 2 zstd -T0 + 2 Unknown ./opaque_eval.sh`)
  - **Phase 3**: QA wakes up from LLM wait simultaneously with 8 fresh heavy agents + repeated `./opaque_eval.sh`
- **Integrity**: Across all `9` policies × `36` real sessions = **`324` real Claude Code sessions**: **`0` CLI failures, `0` tool failures, `0` retrieval errors, `0` OOM kills, `0` cpuset escapes, `0` leftover cgroups**.
- **Raw Data**: [phase_shift_summary.json](file:///home/wxt/agentos-next/runtime/out/phase_shift_36claude_16c/phase_shift_summary.json)

---

## 1. Six-Baseline Comparison (Directly Contrasting OS Sharing, Static Partitioning, Global FIFO, and Rubik-Style Semantic-Blind Colocation)

| Policy | Makespan (s) | QA Agent Mean (s) | Retrieval HTTP P95 (ms) | Light Bash P95 (ms) | Peak RAM (GiB) | Peak PIDs | CPU PSI | Reactive Demotes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `os_shared` (16c bare OS) | 32.16 | 20.61 | 1,431.1 | 1,932.4 | 12.63 | 1,531 | 45.1% | 0 |
| `static_qa_heavy` (8:8) | **39.01 (+25%)** | 20.15 | 909.0 | 2,084.5 | **13.77** | 1,649 | 52.8% | 0 |
| `static_code_heavy` (2:14) | 33.27 | **30.57 (+75%)** | **1,722.6** (QA 8.0s) | 1,843.8 | 11.52 | 1,298 | **69.7%** | 0 |
| `global_fifo_k8` (K=8) | 31.17 | **26.00 (+49%)** | 646.5 | **5,434.5 (2.8× HOL!)** | 10.96 | 1,550 | 37.7% | 0 |
| **`rubik_style_reactive` (类 Rubik 250ms)** | 32.48 | 20.19 | **1,210.8** | 1,937.3 | **12.25** | **1,456** | **45.7%** | **25** |
| **`agentos_full` (完整两级运行时)** | **31.22** | **17.43 (-15.4%)** | **543.9 (-62.0%)** | **1,930.8** | **10.48 (-2.16G)** | **1,013 (-34%)** | **19.8% (-56%)** | **2** |

### Why OS/Rubik-Style Semantic-Blind Colocation Is Insufficient (Row 5 vs Row 6)
- `rubik_style_reactive` uses the exact same Linux cgroup v2 substrate and 250ms post-hoc demotion, but lacks pre-execution Agent tool semantics, cross-ecosystem parallelism alignment, and LLM gateway `LLM_INFLIGHT` reclaim.
- Consequently, heavy tools still burst full thread pools at launch before 250ms demotion triggers (`25` repeated migrations): Retrieval HTTP P95 stays at `1,210.8 ms` (`2.23×` slower than `agentos_full`), CPU PSI stays at `45.7%` (virtually unchanged from bare OS `45.1%`), Peak RAM stays at `12.25 GiB`, and Peak PIDs hits `1,456`.
- **`agentos_full` beats `rubik_style_reactive` simultaneously on EVERY key system dimension**: Retrieval P95 **`-55.1%`**, QA Agent Wall **`-13.6%`**, CPU PSI **`-56.7%`**, Peak RAM **`-1.77 GiB` (`-14.5%`)**, Peak PIDs **`-30.4%`**, and migration churn **`25 -> 2` (`-92%`)** — at only **`0.625 ms` P95 HTTP hook overhead**!

---

## 2. Module Ablation (Each Component Contributes Quantifiable Independent Value)

| Configuration | Retrieval HTTP P95 (ms) | Peak RAM (GiB) | Peak PIDs | CPU PSI | Reactive Demotes | LLM Reclaims | Key Observation |
|---|---:|---:|---:|---:|---:|---:|---|
| **`agentos_full`** | **543.9** | **10.48** | **1,013** | **19.8%** | **2** | **3** | Best overall latency + pressure + RAM balance |
| `ablation_no_align` (去并行度对齐) | **776.5 (+42.8%)** | **12.02 (+1.55G)** | **1,245 (+23%)** | **40.8% (+106%)** | 2 | 3 | Removing parallelism alignment doubles CPU PSI and jumps RAM by +1.55 GiB |
| `ablation_no_macro` (去宏观与LLM回收) | **692.2 (+27.3%)** | 10.21 | 1,024 | 21.3% | 2 | **0** | Removing macro clean-core & LLM reclaim degrades Retrieval P95 by +27.3% |
| `ablation_no_calib` (去在线自校准) | **590.4 (+8.6%)** | 10.15 | 980 | 19.7% | **4 (2×)** | 4 | Unknown `./opaque_eval.sh` hits fast-lane & demotes repeatedly every turn instead of direct heavy placement on Call #2 |
