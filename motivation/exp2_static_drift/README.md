# 实验 2：受限核数下的异构混跑与最优静态分配漂移（Static Allocation Drift）

本目录落实“宏观任务组在线预算 + 微观工具级预测控制”两级调度机制的**动机实验 2**，核心回答两个问题：
1. **跨类型干扰与单规则顾此失彼**：在严格受限的 **6 个独立物理核**（cgroup v2 `cpuset` 绑定 Socket 1 `CPUs 40–45`，NUMA 节点 1，禁止 swap；对齐 Resource Dynamics 6 核设定，也支持 `--budget-cores 12`）下，当三类真实异构负载（**HotpotQA 共享检索问答**、**BigCodeBench 代码生成/数值测试**、**SWE-rebench 仓库修复/pytest**）持续到达并混跑时，Linux 默认共享（`shared_6`）与全局固定工具并发上限（`shared_6_cap4`）如何导致按类型不均的退化与队头阻塞？
2. **最优静态分配随负载比例漂移（Static Allocation Drift）**：固定 6 物理核总预算，在 3 种典型异构负载配比（每试次 40 个不同真实任务、8 s 到达窗口、`delay_scale = 1.0`：`qa_dominant` 28/6/6、`balanced` 14/14/12、`code_dominant` 2/24/14）下扫描预先登记的静态任务组 CPU 配比（`equal_2_2_2`、`qa_heavy_4_1_1`、`code_heavy_1_3_2`），量化**最优静态配比的漂移**以及**“将场景 A 的最优静态配比套用到场景 B 时的错配损失”**。

## 执行路径与测量边界（严格透明）

- **轨迹驱动的真实工具执行器（Trace-Driven Real-Tool Replay）**：
  - 从只读历史 537 任务真实录制轨迹中提取每个任务的真实 `(远端模型思考等待, 本地工具调用)` 交替序列；
  - 远端模型思考阶段严格按录制时长等待（`delay_scale = 1.0`，绝不使用零延迟冒充性能结果）；
  - **所有本地工具均在宿主机真实执行，绝不缓存或模拟工具输出**：HotpotQA 调用运行在 QA 任务组 cgroup 内的真实 4-worker BM25 + BGE-small FAISS 共享检索服务；BigCodeBench 在独立工作区真实执行录制写入的 `solution.py`、`check.py` 及 `python -c` 测试；SWE-rebench 在基于 `base_commit` 克隆的独立工作区真实执行 `git`/`grep`/`python`/`pytest` 命令；
  - 本执行器不包含 Claude Code Node.js 前端进程开销，聚焦验证多任务组间工具与共享服务的 CPU/并发争抢与分配漂移（与 Resource Dynamics 的真实工具回放评测口径一致，单列说明，不冒充完整 Node.js CLI 框架开销）。
- **硬边界与宿主机观测**：
  - 实验驱动与 50 ms 采样器固定在 Socket 0（`CPUs 0–7`），与 12 核被测域（Socket 1 `CPUs 40–51`）完全物理分离；
  - 同时记录宿主机 `CPUs 40–51` 及其 SMT 兄弟核（`104–115`）的背景活跃度，保留共享宿主机环境审计证据，不宣称物理独占机器。

## 运行步骤

所有命令从 `/home/wxt/agentos-next` 根目录运行，生成产物落在被 `.gitignore` 忽略的 `motivation/exp2_static_drift/out/`。

```bash
# 1. 离线单元测试
python3 -m unittest discover -s motivation/exp2_static_drift/tests -v

# 2. 候选任务真实工具资格校验（必须通过 systemd-run 获取委派 cpuset）
taskset -c 0-7 systemd-run --user --scope --quiet --collect \
  python3 -u motivation/exp2_static_drift/qualify.py \
  --corpus /home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/ungated-scale-discovery-20261019-r3/scale537-r1-corpus.json \
  --out motivation/exp2_static_drift/out/qualify-146 \
  --per-family 54 --max-wall-s 120 --workers 10

# 3. 正式 6 核异构漂移扫描（45 试次 = 3 场景 × 5 策略 × 3 随机交错重复）
taskset -c 0-7 systemd-run --user --scope --quiet --collect \
  python3 -u motivation/exp2_static_drift/run_sweep.py \
  --qualification motivation/exp2_static_drift/out/qualify-146/qualified-pool.json \
  --out motivation/exp2_static_drift/out/formal-6c-r3 \
  --budget-cores 6 --repeats 3 --arrival-span-s 8.0 --max-wall-s 75.0 --delay-scale 1.0

# 4. 独立审计分析与论文级图表生成
python3 motivation/exp2_static_drift/analyze.py --sweep-dir motivation/exp2_static_drift/out/formal-6c-r3
.venv-analysis/bin/python motivation/exp2_static_drift/plot.py --sweep-dir motivation/exp2_static_drift/out/formal-6c-r3
```
