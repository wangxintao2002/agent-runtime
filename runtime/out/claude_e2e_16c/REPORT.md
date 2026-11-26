# 16-Physical-Core Real Claude Code (`v2.1.310`) End-to-End Evaluation Report

- **Date**: 2026-11-25
- **Hardware**: 16 clean physical cores on NUMA 1 (`32-36,38,40,42,43,45,46,48,49,51,52,55`), delegated Linux cgroup v2 (`cpuset + memory + pids`), `memory.swap.max = 0`, `memory.max = 64 GiB`.
- **Real Agent Binary**: `/home/wxt/.local/bin/claude` (`2.1.310 (Claude Code)`), launched directly inside the measured 16-core cgroup domain (so every byte of Node.js RSS, Node threads, HTTP hook round-trips, and real child tools are included in hardware telemetry).
- **Integration Path**: Native Claude Code HTTP hooks (`type: "http"` `PreToolUse` / `PostToolUse` / `PostToolUseFailure`) + local deterministic Anthropic SSE replay gateway (`runtime/claude_gateway.py`) wired directly to `AgentOSRuntime` (sub-ms dual-target `PreExecPredictor`, work-conserving `MacroBudgetController` with gateway `LLM_INFLIGHT` reclaim, cross-ecosystem `parallelism` alignment, atomic `setsid -w` cgroup v2 lane entry, and 250 ms `ReactiveFallbackMonitor` + online self-calibration).
- **Protocol**: 2 alternating repeats (`rep=0: baseline -> managed`, `rep=1: managed -> baseline`) to eliminate cache/temporal drift bias.
- **Raw Data**: [formal_summary.json](file:///home/wxt/agentos-next/runtime/out/claude_e2e_16c/formal_summary.json)

---

## Integrity Verification (100% Clean Across All 176 Real Claude Code Sessions)

- Total real Claude Code sessions completed: `4 × 24 (corpus) + 4 × 20 (cross_eco) = 176`
- Failed Claude Code sessions: **`0 / 176`**
- Real BM25+FAISS retrieval HTTP errors: **`0 / 692`** (`628` corpus + `64` cross-eco)
- Cgroup cpuset escapes: **`0`** | OOM kills: **`0`** | Leftover `agentos_*` cgroups: **`0`**

---

## Suite 1: 24 Concurrent Real Claude Code Agents on Recorded 537-Corpus Tasks (`8 HotpotQA + 8 BigCodeBench + 8 SWE-rebench`)

| Metric (2-repeat mean) | `baseline_claude_unmanaged` | `agentos_claude_managed` | Delta |
|---|---:|---:|---:|
| End-to-end Makespan | `33.10 s` | **`31.98 s`** | **`-3.4%`** |
| All Agents Wall Mean / P95 | `12.40 s` / `20.92 s` | **`12.01 s` / `20.35 s`** | **`-3.2%` / `-2.7%`** |
| QA / BCB / SWE Agent Wall Mean | `17.00 s` / `7.99 s` / `12.22 s` | **`16.34 s` / `7.73 s` / `11.95 s`** | **All 3 families faster (`-3.9%` / `-3.3%` / `-2.2%`)** |
| Real QA `search.py` Bash P95 | `827.6 ms` | **`707.9 ms`** | **`-14.5%`** |
| Real BM25+FAISS Retrieval HTTP P95 | `514.8 ms` | **`454.6 ms`** | **`-11.7%`** |
| Light Bash Tool P95 | `445.6 ms` | **`278.0 ms`** | **`-37.6%`** |
| Heavy Bash Tool Mean | `0.726 s` | **`0.695 s`** | **`-4.3%`** |
| Total CPU Time (core-s) | `275.3 s` | **`257.9 s`** | **`-6.3%`** |
| CPU PSI (`some` %) | `15.34%` | **`12.93%`** | **`-15.7%`** |
| Peak PIDs | `877` | **`756`** | **`-13.8%`** |
| Real `PreToolUse` HTTP Hook Overhead P50 / P95 | — | **`0.35 ms` / `0.62 ms`** | `< 1 ms` |
| Predictor Hot-Path Decision P95 | — | **`297 µs` (`0.30 ms`)** | Sub-ms |
| Live Control Events (per trial avg) | `0` | **`16` reactive demotes · `177` macro reconfigs · `17` LLM reclaims** | Active end-to-end |

---

## Suite 2: 20 Concurrent Real Claude Code Agents Across 6 Ecosystems (`4 QA + 4 C++ ninja + 4 Go test + 4 Node --test + 2 zstd -T0 + 2 Unknown ./opaque_eval.sh`)

| Metric (2-repeat mean) | `baseline_claude_unmanaged` | `agentos_claude_managed` | Delta |
|---|---:|---:|---:|
| End-to-end Makespan (all 20 Claude sessions) | `15.74 s` | **`14.38 s`** | **`-8.6%`** |
| All Agents Wall Mean / P95 | `9.63 s` / `13.98 s` | **`8.98 s` / `12.98 s`** | **`-6.8%` / `-7.2%`** |
| QA Agent End-to-End Wall Mean | `13.75 s` | **`9.19 s`** | **`-33.2%`** |
| Real QA `search.py` Bash P95 | `7,299.5 ms` | **`2,602.8 ms`** | **`-64.3%` (`2.80×` faster)** |
| Real BM25+FAISS Retrieval HTTP P95 | `438.0 ms` | **`243.0 ms`** | **`-44.5%`** |
| Light Bash Tool P95 (`ls`/`wc`) | `4,490.8 ms` | **`2,361.1 ms`** | **`-47.4%`** |
| `zstd -T0` Agent End-to-End Wall Mean | `6.31 s` | **`4.44 s`** | **`-29.6%`** |
| Unknown `./opaque_eval.sh` Agent Wall Mean | `14.16 s` | **`10.45 s`** | **`-26.2%`** |
| CPU PSI (`some` %) | `44.01%` | **`20.33%`** | **`-53.8%` (halved)** |
| Peak System Memory (incl. 20 real Node `claude` + 8-worker FAISS) | `10.13 GiB` | **`7.96 GiB`** | **`-21.4%` (`-2.17 GiB`)** |
| Peak System PIDs (incl. all Node threads) | `971` | **`761`** | **`-21.6%`** |
| Real `PreToolUse` HTTP Hook Overhead P50 / P95 | — | **`0.33 ms` / `0.50 ms`** | `< 1 ms` |
| Predictor Hot-Path Decision P95 | — | **`175 µs` (`0.17 ms`)** | Sub-ms |

### Live Online Self-Calibration Proof Inside Real Claude Code (`./opaque_eval.sh`)
- **Call #1 (`eco_unk_0`, `eco_unk_1`)**: Unknown black-box script starts optimistically in `fast` (`source="prior"`), exceeds `250 ms`, and is atomically migrated via `setsid -w` process group to `heavy_shared` (`demoted=True`) without affecting the parent `claude` CLI process.
- **Call #2 (next turn in the same real Claude Code sessions)**: `PreExecPredictor` immediately hits `source="online_calibrated"` and routes directly into `heavy_shared` before execution (`demoted=False`, wall time `2.77–2.97 s` vs Call #1 `4.85–6.08 s` and unmanaged `9.38–9.53 s`).

### Honest Trade-Off Observation (Informing Phase 2 Tuning)
- In Suite 2, reserving up to 8 clean cores during simultaneous QA + light bursts caused the 4 concurrent C++ `ninja` agents to see a moderate wall-time increase (`9.79 s -> 13.07 s`) while cutting total batch makespan (`15.74 s -> 14.38 s`), slashing QA P95 by `64.3%`, halving CPU PSI, and saving `2.17 GiB` peak RAM. Tuning the macro clean-core reservation cap & heavy-task fairness floor is directly tracked as the primary Phase 2 refinement item.
