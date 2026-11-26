# 实验 5a：执行前特征对工具耗时与 CPU 消耗的可预测性验证

本目录落实动机实验 **5a**，严格在现有 537 条真实录制轨迹（只读引用 `/home/wxt/multi-agent` 语料）上，检验**仅依靠执行前可见信息与严格因果历史**，对以下两个独立目标的预测能力：
1. **工具执行时长（`duration_s`）**：回归误差（MAE、Log10-MAE、Median APE、Spearman 秩相关）与调度分档分类（轻 `<0.5s` / 中 `0.5–5s` / 重 `≥5s`）。
2. **工具可归因 CPU 消耗（`cpu_s`）与高 CPU 调用识别**：回归误差，以及在固定物理阈值（主阈值 `cpu_s >= 2.0 CPU·s`，副阈值 `cpu_s >= 5.0 CPU·s`）下的**高 CPU 调用识别率（TPR/Recall）**、**误报率（FPR）**、Precision/F1，以及**正确识别的高 CPU 调用（TP）占可归因总 CPU 消耗的比例**（并单列占真高 CPU 总消耗的比例与多工作点曲线）。

> **范围说明**：本实验仅验证执行前特征对**耗时与 CPU 消耗**的可预测性；**多给 CPU 核能带来多大加速（加核收益）**属于不同标签，另行通过受控配额实验验证，不混入 5a。

## 防泄漏与因果约束

- **零路径/ID 泄漏**：所有命令与参数中的运行目录、工作区路径在特征提取前统一脱敏替换为 `<WORKSPACE>` / `<TMP>`；`instance_id`、GitHub `repo` 名称与负载家族标签（`swe`/`hotpotqa`/`bigcodebench`）**均不作为输入特征**。
- **禁止读取执行后磁盘状态**：不访问录制目录中的最终 `workspace/` 文件大小，全部特征仅来源于 `events.jsonl` 的 `PreToolUse.tool_input` 及已结束前置调用。
- **严格因果会话历史（Tier 2）**：计算第 $i$ 次调用的历史特征时，仅纳入同一会话内满足 `post_ts <= pre_ts_i` 的已完成调用；正在并发重叠执行的兄弟调用与未来调用严格排除；前置 CPU 历史仅纳入非重叠可归因调用。
- **全流程折内拟合**：缺失值填充、编码器、TF-IDF 词表与权重、模型参数、目标 FPR 工作点阈值**全部仅在训练折内拟合**，测试折严格只读评估。
- **两套留出协议**：
  1. **全任务 5 折分层 GroupKFold**：按完整任务 `instance_id` 留出全部 537 条轨迹（按家族分层），同一任务的任何调用绝不同时出现在训练与测试集；
  2. **SWE 按仓库 5 折 GroupKFold**：将 51 个 SWE-rebench 任务按 21 个 GitHub 仓库完整分组留出，分别评估“仅用其他 SWE 仓库训练”与“用全语料（排除目标仓库）训练”在未见仓库上的泛化。

## 分母、覆盖率与归因边界（透明保留）

- **时长目标分母**：全部 6,069 次匹配已执行工具调用（含 230 次 `PostToolUseFailure`，0 次未匹配 hook，0 次事前拒绝无 hook）。
- **CPU 消耗与高 CPU 识别分母**：严格排除 92 次同任务兄弟工具重叠调用（1.52%），仅保留 **5,977 次非重叠可归因调用（98.48%，合计 9,786.00 CPU·s）**；因任务级 cgroup `cpu.stat` 无法拆分两个同时运行的工具进程。
- **50 ms 采样覆盖边界**：5,977 次非重叠调用中，5,348 次（89.48%）至少有 1 个 50 ms 采样点严格落入 `[PreToolUse, PostToolUse]`；其余 629 次（10.52%）短于 50 ms，其 CPU 为跨单个 50 ms 采样间隔的线性插值（含框架胶水开销）。报告中同时给出全量非重叠（n=5,977）与有采样覆盖子集（n=5,348）的对照结果。
- **cgroup 范围限制**：录制期 Agent 框架与工具子进程同处任务 cgroup，CPU 增量包含钩子与框架胶水开销；`memory.peak` 不可读（0/537），`memory.stat` 仅存在于 79/537 个任务。

## 复现命令

从 `/home/wxt/agentos-next` 根目录运行：

```bash
# 1. 运行离线单元测试（合成夹具，不依赖外部语料）
.venv-analysis/bin/python -m unittest discover -s motivation/exp5a_predictability/tests -v

# 2. 从 537 条只读轨迹提取严格执行前 + 因果历史特征表
python3 motivation/exp5a_predictability/extract_dataset.py \
  --corpus /home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/ungated-scale-discovery-20261019-r3/scale537-r1-corpus.json \
  --out motivation/exp5a_predictability/out

# 3. 执行全任务 5 折留出 + SWE 仓库 5 折留出评测并生成 REPORT.md
.venv-analysis/bin/python motivation/exp5a_predictability/evaluate.py \
  --in-dir motivation/exp5a_predictability/out

# 4. 生成论文级图表（PNG 300 dpi + PDF）
.venv-analysis/bin/python motivation/exp5a_predictability/plot.py \
  --in-dir motivation/exp5a_predictability/out
```
