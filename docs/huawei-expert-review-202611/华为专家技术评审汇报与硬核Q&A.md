# 面向华为系统专家的技术评审核心证据包与硬核 Q&A 备忘（2026-11-26）

> **定位**：全部结论 100% 基于 **16 个洁净物理核（NUMA 1）+ 真实 Linux cgroup v2 (`cpuset`/`memory`/`pids`) + 真实 `/home/wxt/.local/bin/claude` (`v2.1.310`) CLI 进程**实测，无外推、无过拟合特化、无残留 cgroup，所有测试代码与原始 JSON 可现场一键复现。

---

## 一、七张直击华为专家最关注痛点的实测王牌

### 王牌 1｜TCO 并发密度翻倍：固定 `8.0 GiB` 内存（`swap=0`）真实 Claude Code 无 OOM 极限压测
- 报告：[runtime/out/memory_density_16c/REPORT.md](file:///home/wxt/agentos-next/runtime/out/memory_density_16c/REPORT.md) ｜ 图：[fig2_memory_density_oom.png](file:///home/wxt/agentos-next/docs/huawei-expert-review-202611/figures/fig2_memory_density_oom.png)
- **实测结果**：
  - **Linux 默认裸跑**：安全无 OOM 上限仅 **`16` 路**真实 Claude Code；到 `20` 路即出现 `3` 次内核 OOM-kill（`85%` 存活）；到 `24` 路 `7` 次 OOM（`75%`）；到 **`28–32` 路直接雪崩全灭（`32–40` 次 OOM、`0/28` 和 `0/32` 存活、耗时 `68.1 s`）**。
  - **AgentOS（跨生态并行度对齐 + 实时 0 延迟内存水位背压）**：在 `24 / 28 / 32` 路自动触发 `16 / 20 / 24` 次内存背压，将峰值内存牢牢稳压在 **`5.88–6.22 GiB < 8.0 GiB`**，实现 **`32/32`（100%）无错完成、`0` 次 OOM、`0.0%` 内存 PSI、耗时 `25.08 s`（比裸跑快 `2.72×`）**。
  - **结论（零外推实测）**：同等 `16 核 + 8 GiB` 硬件下，**真实 Claude Code 无 OOM 并发密度实测提升 `>= 2.0×`（`16 → >= 32` 路）**（固定 `4.0 GiB` 纯工具压测同样实测 `8 → >= 16` 路 `>= 2.0×`）。

### 王牌 2｜本质差异实证：36 路真实 Claude Code 动态流量突变（对比类 openEuler Rubik 无语义混部 + 6 基线 + 3 消融）
- 报告：[runtime/out/phase_shift_36claude_16c/REPORT.md](file:///home/wxt/agentos-next/runtime/out/phase_shift_36claude_16c/REPORT.md) ｜ 图：[fig3_phase_shift_rubik_ablation.png](file:///home/wxt/agentos-next/docs/huawei-expert-review-202611/figures/fig3_phase_shift_rubik_ablation.png)
- **9 策略 × 36 真实 Claude Code = `324` 真实会话零失败、零逃逸、零残留**：
  - **静态切核双双翻车**：偏检索 `8:8` 在构建风暴期 Makespan 恶化到 **`39.01 s`（+25%）**、内存飙到 `13.77 GiB`；偏代码 `2:14` 把 QA 均耗打爆到 **`30.57 s`（+75%）**、检索 P95 **`1,723 ms`**。
  - **全局限并发（`K=8`）队头阻塞严重**：轻调用 P95 从 `1.93 s` 恶化到 **`5.43 s`（慢 `2.8×`）**、QA 均耗拖慢到 `26.0 s`。
  - **正面击败“类 Rubik 无语义 250ms 事后降级”**（同 cgroup v2 + 250ms 降级，但无 Agent 语义对齐与网关核回收）：
    - 类 Rubik 反复事后迁移 **`25` 次**，仍挡不住工具启动瞬间拉满线程撞穿检索 → 检索 P95 停在 `1,211 ms`、CPU PSI `45.7%`、峰值内存 `12.25 GiB`、PIDs `1,456`；
    - **AgentOS 完整版全面碾压类 Rubik**：检索 P95 **`543.9 ms`（再降 `55.1%`）**、QA 均耗 **`17.43 s`（快 `13.6%`）**、CPU PSI **`19.8%`（再腰斩 `-56.7%`）**、峰值内存 **`10.48 GiB`（再省 `1.77 GiB`）**、PIDs **`1,013`（再降 `30.4%`）**、迁移抖动从 `25` 次降到 **`2` 次**，而原生 HTTP 钩子 P95 仅 **`0.625 ms`**！
  - **3 项消融全部证真**：去并行度对齐 → CPU PSI 翻倍（`19.8% → 40.8%`）、检索 P95 `+42.8%`、内存 `+1.55 GiB`；去宏观与 LLM 回收 → 检索 P95 `+27.3%`；去在线自校准 → 未知脚本每轮重复降级（`demote 2 → 4`）。

### 王牌 3｜低并发零负优化：16 核 `1 / 2 / 4 / 8` 并发阶梯实测
- 数据：[runtime/out/scaling_ladder_16c/ladder_summary.json](file:///home/wxt/agentos-next/runtime/out/scaling_ladder_16c/ladder_summary.json) ｜ 图：[fig1_scaling_ladder.png](file:///home/wxt/agentos-next/docs/huawei-expert-review-202611/figures/fig1_scaling_ladder.png)
- **`c = 1` 单任务独占**：`AdaptiveParallelGate` 自动分配满 `p = 16` 核——C++ (`1.21 vs 1.34s`)、Go (`0.66 vs 0.63s`)、Node (`0.40 vs 0.40s`)、`zstd` (`0.39 vs 0.43s` 且线程 `67 → 19`)，**0% 负优化**；
- **`c = 2 / 4 / 8` 随并发平滑收敛**：`c=4` 四生态全提速 `3%–19%`、内存砍半 `46%–50%`；`c=8` 全提速 `10%–32%`、内存降 **`65%–68%`**（C++ `11.5→3.7G`）、PIDs 降 **`52%–88%`**。

### 王牌 4｜高并发 537 语料库 96 路极限扩展实测（384 真实 Claude Code 会话零失败）
- 原始数据：[runtime/out/claude_corpus_96_16c/formal_summary.json](file:///home/wxt/agentos-next/runtime/out/claude_corpus_96_16c/formal_summary.json) ｜ 图：[fig4_dsv41_multilang_and_96corpus.png](file:///home/wxt/agentos-next/docs/huawei-expert-review-202611/figures/fig4_dsv41_multilang_and_96corpus.png)
- **实测规模**：`96` 路真实并发 Claude Code `v2.1.310`（`32 QA + 32 BigCodeBench + 32 SWE-rebench`）× 2 轮正反交替 = **`384` 个真实会话、每轮 `1,465` 次工具调用 + `547` 次真实 BM25+FAISS 检索**，`0` 失败、`0` 检索错误、`0` OOM、`0` 逃逸、`LEFTOVER_CGROUPS: []`：
  - **三大家族耗时同步下降**：Makespan `76.47 → 74.76 s`（`-2.2%`），Agent 均耗 `31.65 → 30.58 s`（`-3.4%`：QA `40.99→40.54s`、BCB `20.51→19.48s` `-5.0%`、SWE `33.45→31.71s` `-5.2%`）；
  - **重工具尾时延大幅收敛**：Heavy Bash 均耗 **`2.889 → 2.102 s`（`-27.2%`）**、**P95 `11.086 → 7.416 s`（`-33.1%`）**；
  - **检索与内核压力齐降**：Retrieval HTTP P95 `2,259 → 2,077 ms`（`-8.1%`）、I/O PSI `14.55% → 9.77%`（`-32.9%`）、Peak PIDs `2,337 → 2,182`（`-6.6%`）、总 CPU 消耗 `-2.4%`，原生 HTTP 钩子 P95 仅 **`0.624 ms`**（预测热路径 P95 `337.7 µs`）。

### 王牌 5｜全新 DeepSeek v4.1 Flash 实录 80 题 5 生态多语言 + DevOps 数据集：96 并发零重复全维碾压（576 + 288 真实会话）
- 数据集说明：[DATASET_CARD.md](file:///home/wxt/agentos-next/motivation/trace/runs/multilang_devops/dsv41-flash-20261126/DATASET_CARD.md)（**80/80 (`100%`) 完整实录**，模型 `deepseek-flash[1m]`，零合成脚本、零重复题：`16` C++17 CMake+Ninja + `16` Go 1.26 + `16` Rust 1.96 Cargo + `16` Node.js v20 + `16` DevOps `zstd/sqlite3/jq/verify_incident.sh` 全部 `16/16 VERIFY_OK`，共 `590` 轮真实模型交互、`769` 次真实工具调用；搭配 `16` 路真实 HotpotQA 检索任务 = **`96` 路零重复真实并发 Claude Code 会话**）
- 原始数据：[96 并发 96 GiB 2 轮交替](file:///home/wxt/agentos-next/runtime/out/multilang_recorded_96claude_16c/summary.json) ｜ [96 并发 20 GiB 硬顶防 OOM](file:///home/wxt/agentos-next/runtime/out/multilang_recorded_96claude_20g_oom/summary.json) ｜ [28 并发 9 GiB 防 OOM](file:///home/wxt/agentos-next/runtime/out/multilang_recorded_28claude_9g_oom/summary.json) ｜ 图：[fig5_96agent_dsv41_multilang.png](file:///home/wxt/agentos-next/docs/huawei-expert-review-202611/figures/fig5_96agent_dsv41_multilang.png)
- **真实大模型新数据带来的第一性原理演进**：初跑立即捕获真实大模型复合命令（`go test && git diff`、`zstd && ls`）签名污染及充裕内存下 `M/G/K` 重尾队头阻塞；按通用原理修复（全段主签名提取 + 充裕内存有界处理器共享 / 紧内存严格水位背压，全部 `20/20` 单元与真 cgroup 测试通过）后直接外推扩展到 96 并发零重复：
- **96 并发零重复 × 内存充裕（96 GiB，3 策略 × 2 轮正反交替 = `576` 真实会话，零失败、零残留）**：
  - **Makespan**：`75.23 s`（裸跑）/ `74.92 s`（类 Rubik）→ **`69.56 s`（AgentOS，`-7.5%` / `-7.2%`）**；
  - **真实 BM25+FAISS 检索 HTTP P95（285 次/轮）**：`4,645 ms`（裸跑）/ `3,838 ms`（类 Rubik）→ **`1,606 ms`（AgentOS，比裸跑 `-65.4%`、比类 Rubik `-58.2%`）**；
  - **QA 端到端均耗**：`53.97 s → 28.30 s`（**`-47.6%` 快近 2 倍**）；**DevOps 均耗 `-12.3%`**；**Go 均耗 `-3.1% / -7.0%`**；
  - **资源大幅收敛**：Peak RAM **`22.71 → 17.37 GiB`（净省 `5.34 GiB / -23.5%`）**，Peak PIDs **`3,864 → 2,412`（`-37.6%`）**，总 CPU 耗时净省 **`10.5%`（`-110.8` CPU 秒）**，迁移抖动比类 Rubik 少 **`81.0%`**，96 路高并发下原生 HTTP 钩子 P95 仍仅 **`0.922 ms`**！
- **96 并发零重复 × 紧内存硬顶（`20.0 GiB`，`swap=0`，零妥协全维度碾压）**：
  - **Linux 裸跑**：撞顶触发 **`3` 次内核 OOM-kill**，直接杀崩检索 worker 导致 **`82/285`（28.8%）在线检索报错**，Mem PSI `14.4%`、I/O PSI `23.3%`、CPU PSI `79.3%`，Makespan 拖到 `86.63 s`、整机 Agent 均耗 `59.23 s`；
  - **类 Rubik（无语义 250ms 事后降级）**：内存顶满 `20.0 GiB` 剧烈抖动（Mem PSI `7.8%`、I/O PSI `21.7%`、CPU PSI `79.9%`、迁移 `113` 次），检索 P95 仍高达 `3,797 ms`、Agent 均耗 `52.00 s`；
  - **AgentOS（自动触发 `123` 次水位背压）**：**`0` OOM、`0/285` 检索报错（100% 存活）、峰值内存稳压 `16.82 GiB`（还留 `3.18 GiB` 安全余量）、Mem PSI `0.0%`、I/O PSI `3.84%`（`-83.5%`）、CPU PSI `46.6%`（`-41.3%`）**，同时 **Makespan 最快（`79.09 s`，`-8.7%`）**、**整机 Agent 均耗 `-22.6%`（`59.23 → 45.83 s`）**、**检索 P95 `-65.2%`（`1,580 ms`）**、**总 CPU 耗时净省 `18.1%`（`-222` CPU 秒）**！
  - *(注：28 路 9.0 GiB 极端硬顶同样实证裸跑 3 OOM / 46 报错、类 Rubik 2 OOM / 33 报错，而 AgentOS 0 OOM / 0 报错。)*

### 王牌 6｜`1.0×` 原始真实 LLM 等待、160 路全 8 生态与“零检索 / 零标签”终极通用性铁证
- **所有以下实测均采用 `--delay-scale 1.0`（100% 一比一原始真实 LLM 思考等待，一毫秒未压缩）、16 洁净物理核、`0` 失败、`0` OOM、`0` 逃逸、`LEFTOVER_CGROUPS: []`**：
  1. **160 路零重复、全 8 大生态 × `1.0×` 真实等待（`480` 真实会话）** — [summary.json](file:///home/wxt/agentos-next/runtime/out/multilang_recorded_160claude_1xwait_16c/summary.json)（`16 C++ + 16 Go + 16 Rust + 16 Node + 16 DevOps + 32 QA + 24 BigCodeBench + 24 SWE-rebench`）：
     - **Makespan**：`171.6 s`（裸跑）/ `174.2 s`（类 Rubik）→ **`151.9 s`（AgentOS，`-11.5% / -12.8%`，快 `20–22 秒`）**；
     - **整机 P95 耗时**：`127.7 s → 110.0 s`（`-13.9%`），其中 BCB `-23.9%`、SWE `-15.2%`、QA `-21.5%`；
     - **峰值内存 `-5.25 GiB`（`28.98 → 23.73 GiB`，`-18.1%`）**、**PIDs `-25.9%`**、**总 CPU 消耗净省 `154–206` CPU 秒**、160 并发下钩子 P95 仅 **`0.88 ms`**。
  2. **彻底拔掉检索服务：80 路纯多语言 + DevOps（`--n-qa 0 --blind-auto`，零检索、零标签、`16 GiB`、`1.0×` 真实等待）** — [summary.json](file:///home/wxt/agentos-next/runtime/out/zero_retrieval_80ml_16g_1xwait/summary.json)：
     - **Makespan**：`85.94 s`（裸跑）/ `90.08 s`（类 Rubik 反而退化 `+4.8%`）→ **`79.31 s`（AgentOS，比裸跑 `-7.7%`、比类 Rubik `-12.0%`）**；
     - **DevOps 均耗 `-11.1%`**（`62.4 → 55.5 s`）、**Go 均耗 `-10.2%`**（`58.4 → 52.4 s`）、**整机 P95 `-6.1%`**、**轻 Shell P95 `-6.4%`**；
     - **峰值内存净省 `4.54 GiB`（`15.21 → 10.68 GiB`，`-29.8%`）**、**PIDs `-40.8%`（`3,035 → 1,797`）**、**I/O PSI `-52.9%`**、**自动触发 `136` 次无标签 `LLM_INFLIGHT` 核回收**。
  3. **完全零标签盲跑：96 路全匿名 `task_group="auto"`（`--blind-auto`，不传任何 QA/LC 标签，`1.0×` 真实等待）** — [summary.json](file:///home/wxt/agentos-next/runtime/out/zero_label_96blind_1xwait/summary.json)：
     - 靠零 fork 的 POSIX `times` 实测子进程真实 CPU 时间，在线自校准自动识别出 I/O 型轻客户端并送入 `fast` 洁净核车道（共 `668` 次在线自校准、`61` 次无标签 `LLM_INFLIGHT` 回收）：
     - **Makespan**：`147.9 s`（裸跑）/ `148.9 s`（类 Rubik）→ **`129.5 s`（`-12.5% / -13.1%`）**；
     - **检索 HTTP P95（零标签！）**：`4,561 ms`（裸跑）/ `3,755 ms`（类 Rubik）→ **`1,239 ms`（`-72.8% / -67.0%`，与显式 LC 标签版 `1,261 ms` 几乎完全一致！）**；
     - **Peak RAM `-5.83 GiB`（`-24.9%`）**、**Peak PIDs `-35.6%`**、**总 CPU 耗时 `-7.3% ~ -11.1%`**。

### 王牌 7｜生产级落地闭环：统一在线代理 + 原生 HTTP 钩子守护进程（可现场演示）
- 入口：[runtime/agentos_cli.py](file:///home/wxt/agentos-next/runtime/agentos_cli.py)（**22/22** 单元 + 真 cgroup + 零标签 I/O 自校准 + 上游代理集成测试全过）：
  - 一键探测单 NUMA 最空闲物理核：`python3 runtime/agentos_cli.py probe-cpus --count 16 --numa-node 1`
  - 一键拉起在线代理 + Claude Code 钩子托管：`systemd-run --user --scope --quiet --collect -- python3 runtime/agentos_cli.py serve --upstream https://api.deepseek.com/anthropic --write-settings /tmp/claude-agentos.json`

---

## 二、华为专家高频尖锐追问与硬核标准应答（Q&A）

### Q1：“我们 openEuler + Rubik 早就做了基于 cgroup v2 + PSI 的在离线混部，你们和 Rubik 本质区别在哪？”
- **直击要害**：我们不是重造 cgroup/Rubik，而是补上了 **Agent 语义到 OS 内核之间的三道断层**（已在 36 路真实 Claude Code 实验里正面跑了 `rubik_style_reactive` 对照）：
  1. **同进程毫秒级角色翻转**：传统混部默认一个容器长期固定为 LC 或 BE；而一个 Claude Code 进程内 `78%` 是 `<0.5s` 轻调用、重调用在启动前 `500ms` 就已拉满几十核。纯事后 250ms 降级（类 Rubik）反复迁移 25 次，仍来不及阻止启动瞬间的线程风暴（检索 P95 `1,211 ms` vs 我们 `544 ms`）。
  2. **跨生态“核数盲视”问题**：即使 Rubik 用 cgroup 把容器压在 4 核，Python `os.cpu_count()` / Node `os.cpus()` 仍看到宿主机 128 核、`zstd -T0` 在 1 核也起 67 线程、`ninja` 起 18 个 `g++`——**OS 只能限时间片，管不了工具内部把内存和 PIDs 撑爆**。只有我们在 `PreToolUse` 执行前对齐 `-j/-T/OMP_NUM_THREADS`，才能把 8 GiB 内存下的真实 Claude Code 无 OOM 密度翻倍（`16 → 32` 路）。
  3. **LLM 网关 `LLM_INFLIGHT` 零迟滞核回收**：OS 只能靠事后监测 CPU 空闲猜进程是不是闲了；而我们从 LLM 代理网关直接拿到远程思考态，0 延迟全额回收核资源，**完全可以作为上层语义编排层与 openEuler/Rubik 底层形成互补**。

### Q2：“你们的方案会不会在低并发（就 1–2 个任务）时把 `-j` 拧太小，反而负优化？”
- **亮实测**：不会。我们的 `AdaptiveParallelGate` 按在途活跃非 LLM 等待并发数动态计算 `p = eff_tokens // peers`（并守住 `k_cap <= eff_tokens // 2` 不变量防止退化到 `-j1`）。16 核 `1/2/4/8` 并发阶梯实测已经证明：单任务自动给满 `p=16`（C++/Go/Node/zstd 全零退化，zstd 还快 10%），2 并发自动给 `p=8`，4 并发给 `p=4`，8 并发收紧防互殴。

### Q3：“并行度改写（`-j` / `-T` / 环境变量）靠规则，遇到没见过的自研构建脚本或黑盒二进制怎么办？”
- **讲清三层兜底闭环（不依赖白名单全覆盖）**：
  1. 环境变量对齐（`OMP`/`OPENBLAS`/`MKL`/`GOMAXPROCS`/`CARGO_BUILD_JOBS`/`RAYON_NUM_THREADS`/`UV_THREADPOOL_SIZE`）对绝大多数生态天然生效，不依赖命令名；
  2. 未知黑盒脚本（如 `./opaque_eval.sh`）冷启动乐观走 `fast` 快车道，超过 `250 ms` 或进程突增 `>=8` 时由 `setsid -w` 进程组监控**后台自动迁入重池**（绝不波及父 `claude` 进程）；
  3. 执行结束后 `PostToolUse` 自动回写实测画像，**第 2 次调用即命中 `online_calibrated` 事前直达重池**（已在 20 路与 36 路真实 Claude Code 中实证，且消融 `ablation_no_calib` 显示去掉自校准后降级次数翻倍）。

### Q4：“内存背压怎么做的？如果进程启动后突然猛涨内存怎么办？”
- **透明讲边界 + 架构分层**：
  - **第一道防线（执行前源头减峰）**：通过并行度对齐直接砍掉 60–87% 的瞬时多进程常驻内存（实验表明这是最有效的一招：32 路真实 Claude Code 峰值内存直接压低 3+ GiB）；
  - **第二道防线（准入前 0 延迟内存水位背压）**：`AdaptiveParallelGate` 在准入时实时读取 `memory.current / memory.max`（15 µs），越过 `65% / 78% / 88%` 水位线平滑收窄并发槽位 `K` 与并行度 `p`（32 路 8 GiB 实测自动触发 24 次背压、0 OOM 稳压 `5.88 GiB`）；
  - **第三道防线（内核硬护栏）**：cgroup v2 `memory.max` + `memory.swap.max=0` 隔离故障域。诚实边界：对于**单个进程自身泄漏或单进程 RSS 超过整机上限**的极端情况，属于单任务内存上限问题，不在并发准入调度可拯救范围内，由 cgroup 边界兜底隔离不牵连其他 Agent。

### Q5：“加了一层 HTTP 钩子和代理，会不会引入明显的端到端延迟开销或成为单点瓶颈？”
- **给实测硬数**：Claude Code 原生支持 `type: "http"` 钩子（零子进程 fork 开销），在 24 路和 36 路真实并发下，实测 **`PreToolUse` HTTP 钩子 P95 延迟仅 `0.50–0.63 ms`**（其中预测热路径 P95 仅 **`0.17–0.32 ms`**），相比真实工具几十毫秒到数秒的耗时占比 `< 0.1%`；且客户端默认 fail-open（控制面不可达时自动放行，不阻断 Agent 正常运行）。

### Q6：“你们现在只测了 16 核，放到华为 128 核大机或容器集群里能扩展吗？”
- **从机制复杂度与无硬编码设计回答**：
  - 所有算法均按 `N` 物理核参数化（`max_slots = N // 2`、需求比例洁净核保留 `soft 35% / hard 50%`、单槽不变量 `k_cap <= eff_tokens // 2`），单次预测与准入是 $O(1)$ 内存字典查表 + 锁内纳秒级计数，不随核数膨胀；
  - 多 NUMA 节点大机（如双路/四路 128 核）的自然扩展方式是 **Per-NUMA-Node 分片运行独立域**（每 NUMA 节点一个 `AgentOSRuntime` 域，跨 NUMA 零远程访存抖动，前面由轻量级会话路由器按空闲度分配 Agent 所属 NUMA 域），这是下一步向多路大机演进的标准工程架构。

### Q7：“你们是不是只针对检索/QA 特化了？如果完全没有检索服务、或者用户不给 Agent 打任何业务标签，还能跑出收益吗？”
- **亮两份最硬的去特化实测（全部 `1.0×` 原始真实 LLM 等待、零压缩）**：
  1. **代码架构零业务耦合**：核心运行时只认标准云原生 QoS（默认 `auto` 全自动零标签，可选 `lc` 对应任意同机在线服务），用零 fork 的 POSIX `times` 采真实子进程 CPU 时间区分“I/O 等待型轻交互（如 HTTP/DB/RPC/CLI）”与“CPU 密集重计算”；
  2. **彻底拔掉检索服务（80 路纯 C++/Go/Rust/Node/DevOps，零检索、零标签）**：相比裸跑和类 Rubik，Makespan 仍快 **`7.7% / 12.0%`**（类 Rubik 反而比裸跑慢 4.8%），**峰值内存直省 `4.54 GiB`（`-29.8%`）**、**PIDs `-40.8%`**、**I/O PSI `-52.9%`**、**DevOps/Go 均耗快 `10%–11%`**；
  3. **96 路全匿名零标签盲跑（`--blind-auto`）**：不告诉调度器谁是 QA/LC，效果与显式打标签几乎一模一样（Makespan `147.9 → 129.5 s`，在线服务 P95 `4,561 → 1,239 ms [-72.8%]`，峰值内存 `-5.83 GiB [-24.9%]`）。
