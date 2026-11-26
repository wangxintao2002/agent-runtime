# 实验 4 + 5b：两级 Oracle 上界 vs 强基线 / 纯事后反馈 Reactive 与预测误差容忍度

本目录落实动机实验 **4（压轴对比）** 与 **5b（预测误差容忍曲线）**，严格在 `/home/wxt/agentos-next` 中执行，只读引用 `/home/wxt/multi-agent` 中的真实录制轨迹与共享 BM25+FAISS 检索引擎。

## 实验设计（固定 6 物理核，真实三类异构 Agent 持续到达）

- **硬件隔离边界**：Linux cgroup v2 委托 `cpuset` + `memory` + `pids` 绑定 Socket 1 的 **6 个独立物理核**（`CPUs 40–45`，NUMA 1，无 swap，32 GiB 内存保护）。
- **真实异构多 Agent 负载**：从实验 2 资格池抽取 **48 个真实多步 Agent 任务**（`8 HotpotQA + 24 BigCodeBench + 16 SWE-rebench`，使共享检索与代码重工具对 6 物理核形成均衡且充分的饱和争抢），在 `4.0 s` 到达窗口内确定性持续到达，模型思考等待按 `delay_scale = 0.15` 压缩，所有本地工具与共享 4-worker BM25+FAISS 检索服务均真实运行在 6 核 cgroup 内。
- **实验 4 核心对比（同一份到达序列，6 条策略线，3 轮轮换重复）**：
  1. `os_shared`：Linux 默认 CFS 共享 6 核，无并发与线程控制。
  2. `static_fifo_cap4`：静态强基线之一——全局 FIFO 限并发 `K=4`（6 核共享，无轻重识别与线程控制）。
  3. `macro_only`：仅宏观动态工作守恒预算（`QA` 活跃时保护 `40–42`、将 `Code(BCB+SWE)` 围栏在 `43–45`，`QA` 空闲时工作守恒回收全部 6 核；组内不做轻重分流与线程控制）。
  4. `reactive_only`：同等宏观动态回收 + 零事前预测；工具默认无约束启动在 6 核池中，后台 **100 ms 轮询监控线程**检测到工具持续运行超 `250 ms` 后，实时将其整个进程组递归迁移至受限 `heavy` cgroup（无法阻止启动瞬间的 OpenBLAS 线程池拉起与首窗口争抢）。
  5. `two_tier_oracle`（理论参考上界）：宏观动态工作守恒预算 + 微观事前已知真实重调用标签（重工具直接进入 `heavy` 围栏并在 `execve` 前施加 `OMP/OPENBLAS/MKL/BLIS/NUMEXPR=1` 消除线程自旋风暴、不设僵硬低并发人为排队瓶颈；轻工具走快车道零排队；同时开启 250 ms Reactive 兜底）。
  6. `two_tier_real_t1`（零 Oracle 实用版）：与 `two_tier_oracle` 架构完全相同，但将 Oracle 标签替换为实验 5a 的零训练 `T1` 执行前命令分类器。
- **实验 5b 误差容忍度扫描（同一到达序列，评估预测不完美时的稳健性）**：
  - 在 `two_tier_oracle` 基础上，分别对工具调用注入 **`10%`、`20%`、`30%` 双向随机错判率**（漏报的重调用按轻调用无约束放行，直到 250 ms Reactive 兜底抓回；误报的轻调用被错送进重队列排队），并单列一条 **`20% 错判但关闭 Reactive 兜底`（`err20_nofb`）** 消融线，定量证明：
    1. 即使轻量预测器仅有 70%–90% 准确率（低于实验 5a 实测精度），配合运行时兜底仍可保留绝大部分 Oracle 收益；
    2. 关闭运行时兜底会令预测错判的代价明显放大，证实“事前预测 + 事后反馈兜底”的协同必要性。

## 复现命令

```bash
# 1. 离线单元测试
.venv-analysis/bin/python -m unittest discover -s motivation/exp4_oracle_reactive_tolerance/tests -v

# 2. 快速冒烟验证
systemd-run --user --scope --quiet --collect \
  .venv-analysis/bin/python motivation/exp4_oracle_reactive_tolerance/run_exp4.py \
  --out motivation/exp4_oracle_reactive_tolerance/out/smoke \
  --cpus 40-45 --repeats 1 --smoke

# 3. 正式 3 轮全量运行（实验 4 + 5b）
systemd-run --user --scope --quiet --collect \
  .venv-analysis/bin/python motivation/exp4_oracle_reactive_tolerance/run_exp4.py \
  --out motivation/exp4_oracle_reactive_tolerance/out/formal-6c-r1 \
  --cpus 40-45 --repeats 3

# 4. 分析与生成论文级图表
.venv-analysis/bin/python motivation/exp4_oracle_reactive_tolerance/analyze.py \
  --in-dir motivation/exp4_oracle_reactive_tolerance/out/formal-6c-r1
.venv-analysis/bin/python motivation/exp4_oracle_reactive_tolerance/plot.py \
  --in-dir motivation/exp4_oracle_reactive_tolerance/out/formal-6c-r1
```
