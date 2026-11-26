# 实验 1：大规模多智能体真实负载双层画像（Dual-Level Workload Characterization）

本目录落实“宏观任务组在线预算 + 微观工具级预测控制”两级调度机制的**动机实验 1**，从**宏观（任务级与集群并发突发）**与**微观（单次工具调用的资源形态、轻重分化与同会话波动）**两个层面刻画真实 Agent 负载，为后续实验 2–5 与两级运行时调度机制提供定量依据。

## 数据来源与口径

- 仅**只读**读取录制语料清单（`--corpus`）与可选的大规模并发窗口汇总（`--macro-phase-resources`、`--macro-lifecycle`），不修改任何历史目录。
- 默认基线语料为 537 个真实 Claude Code + DeepSeek 原生录制任务（SWE-rebench 51、HotpotQA 115、BigCodeBench 371），所有任务均按完整轨迹采集口径纳入，不按最终答案或补丁正确率筛选。
- **透明保留观测边界与缺失指标**：
  - 工具执行时长来自 `events.jsonl` 的 `PreToolUse` 至 `PostToolUse`/`PostToolUseFailure` 单调时钟差值，覆盖全部匹配调用；被 Claude 事前拒绝且未触发 hook 的调用单独统计，不混入已执行调用。
  - 资源采样来自 50 ms cgroup v2 `resources.jsonl`。由于录制期工具与 Agent 框架同处任务 cgroup，CPU 增量含钩子与框架胶水开销，内存增量与进程增量均为相对调用前基线的增量；内核 `memory.peak` 与部分批次 `memory.stat` 缺失保持 `None`，绝不用零填补。
  - 持续时间短于采样间隔、无采样点落入执行窗口内的调用，其瞬时峰值/增量显式标记缺失并单列覆盖率；同一任务内并发重叠执行的兄弟工具调用显式标记 `overlapping_sibling_tool=true`，与非重叠可独立归因调用分开汇报。

## 运行方式

所有命令从 `/home/wxt/agentos-next` 根目录执行。分析脚本仅使用 Python 标准库；绘图脚本需要 `matplotlib` 和 `numpy`。

```bash
# 1. 运行离线单元测试（仅使用合成夹具，不依赖外部语料）
python3 -m unittest discover -s motivation/exp1_characterization/tests -v

# 2. 对 537 真实任务语料执行双层画像分析（输出到被 git 忽略的 out/ 目录）
python3 motivation/exp1_characterization/analyze.py \
  --corpus /home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/ungated-scale-discovery-20261019-r3/scale537-r1-corpus.json \
  --macro-phase-resources /home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/ungated-scale-discovery-20261019-r3/scale537-r1-phase-resources.json \
  --macro-lifecycle /home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/ungated-scale-discovery-20261019-r3/scale537-r1-lifecycle-accounting.json \
  --out motivation/exp1_characterization/out

# 3. 安装独立轻量分析环境并生成论文级图表（PNG + PDF）
uv venv .venv-analysis
uv pip install --python .venv-analysis/bin/python matplotlib numpy
.venv-analysis/bin/python motivation/exp1_characterization/plot.py \
  --in-dir motivation/exp1_characterization/out
```

## 产出清单（位于 `out/`，已加入 `.gitignore`）

- `summary.json`：完整可审计的宏观+微观汇总指标、观测覆盖率、异常计数与输入哈希。
- `tasks.csv`：537 个任务的阶段时间分解、资源汇总与会话内波动指标。
- `tool_calls.csv`：全部已执行工具调用（6,069 次）的时长、执行前子命令大类、重叠标记与资源增量明细。
- `REPORT.md`：面向论文第 2 章的定量报告、表格与观测边界说明。
- `figures/`：4 张双栏/论文级图表（`.png` 300 dpi + `.pdf` 矢量图）。
