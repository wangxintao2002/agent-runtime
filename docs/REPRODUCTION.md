# AgentOS Next 实验与系统全流程复现指南（Reproduction Guide）

本文档提供从**环境检查 → 22 项核心单测与真 cgroup 集成测试 → 动机实验（Exp 1–6）→ 80 题多语言/DevOps 真实大模型轨迹录制 → 7 大核心系统压测（含 `1.0×` 原始 LLM 等待、零检索、零标签盲跑与防 OOM 对决）→ 图表重生与在线托管演示**的完整可复现命令。

> **设计原则**：所有实验均在 **单 NUMA 节点洁净物理核（默认 16 核）+ Linux cgroup v2 (`cpuset`/`memory`/`pids`) + `memory.swap.max = 0` + 真实 Claude Code CLI (`v2.1.310`)** 上执行，零外推、零残留 cgroup、零业务特化硬编码。

---

## 1. 环境与依赖前置检查

### 1.1 系统与权限要求
- **OS / 内核**：Linux with **cgroup v2 unified hierarchy**，且当前用户支持 `systemd-run --user --scope` 委托 `cpuset` / `memory` / `pids` 控制器。
- **文件描述符上限**：高并发（48–160 路真实 Claude Code 进程）运行前务必提高打开文件数上限：`ulimit -n 32768`（160 路建议 `ulimit -n 65536`）。
- **核心工具链**：
  - `claude`（Claude Code CLI `v2.1.310`）
  - Python 3.10+（核心 `runtime/` 零外部依赖；图表脚本 `make_review_figures.py` 需 `matplotlib` / `numpy`；检索服务需现有 `.venv` 中的 `faiss` / `fastembed` / `rank_bm25`）
  - 跨生态真实工具链：`g++`、`cmake`、`ninja`、`go`（1.21+）、`cargo`/`rustc`、`node`（v20+）、`zstd`、`sqlite3`、`jq`、`rg`、`git`

### 1.2 一键检查委托 cgroup 与探测最空闲物理核
```bash
cd /home/wxt/agentos-next

# 1. 验证 cgroup v2 委托控制器可用（需包含 cpuset memory pids）
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers

# 2. 自动探测单 NUMA 节点上最空闲的 16 个物理核（自动排除超线程兄弟核）
python3 runtime/agentos_cli.py probe-cpus --count 16 --numa-node 1
```
记下输出的 `"spec"`（例如 `CPUS="32,33,35,37,38,39,41,42,44,45,46,47,48,51,52,53"`），下方所有 16 核实验均可直接代入 `--cpus "$CPUS"`。

---

## 2. 快速验收：22 项核心单测 + 真 cgroup / 上游代理集成测试（~3 秒）

```bash
cd /home/wxt/agentos-next
systemd-run --user --scope --quiet --collect -- python3 -m unittest discover -s runtime/tests -v

# 验证零 cgroup 残留
ls /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/ | grep agentos_ || echo "LEFTOVER_CGROUPS: []"
```
覆盖范围：
- `test_adaptive_gate.py`：`1/2/4/8` 并发自适配、`p >= 2` 不退化、充裕内存避免 `M/G/K` 重尾 HOL、紧内存 `65%/78%/88%` 背压限流
- `test_macro_controller.py`：按需洁净核预留、最低公平保底、无标签 `fast` 车道等权预留与 `LLM_INFLIGHT` 零迟滞核回收
- `test_predictor.py`：跨生态冷启动先验、复合 Shell 管线主段签名防污染、未知脚本在线自校准、零标签 I/O 客户端真 CPU 时间自校准、亚毫秒热路径
- `test_parallelism.py`：跨生态环境变量与 CLI 并行度对齐
- `test_proxy_cli.py`：在线上游 LLM 反向代理核回收 + 原生 HTTP 钩子联调
- `test_runtime_e2e.py`：真实 Linux cgroup v2 隔离 + 250ms 进程组降级 + 在线自校准 + 零残留

### 30 秒现场演示脚本
```bash
cd /home/wxt/agentos-next
bash runtime/demo_live_huawei.sh
```

---

## 3. 真实大模型多语言 + DevOps 数据集录制（DeepSeek v4.1 Flash）

本仓库仅提交轻量录制器与题库定义（`motivation/trace/workloads/multilang_devops/`），不向 Git 提交 1.5 GiB 的录制原始 trace（已由 `.gitignore` 排除 `motivation/trace/runs/`）。

### 3.1 完整录制 80 道独立题目（5 生态 × 16 题）
```bash
cd /home/wxt/agentos-next
export DS_API_KEY="<你的 DeepSeek API Key>"   # 严禁写入代码或日志

# 录制全部 80 道互不重复的真实多语言 + DevOps 任务（支持 --skip-existing 断点续录）
python3 motivation/trace/workloads/multilang_devops/record_multilang_devops.py \
  --name dsv41-flash-20261126 \
  --skip-existing \
  --workers 8
```
产物位于 `motivation/trace/runs/multilang_devops/dsv41-flash-20261126/`（含 `manifest.json`、每题完整 SSE `requests/0001..NNNN`、`events.jsonl` 与洁净初始快照 `workspace_initial/`），详情见 [multilang_devops/README.md](file:///home/wxt/agentos-next/motivation/trace/workloads/multilang_devops/README.md)。

---

当前调度评测使用五类工程任务。[96 并发复现步骤](../motivation/sustained96/PROTOCOL.md)

旧版混合负载的命令对应历史版本 `ae2d43c`。

## 4. 核心系统压测全集复现命令

运行前先绑定洁净 16 物理核变量与 FD 上限：
```bash
cd /home/wxt/agentos-next
CPUS=$(python3 runtime/agentos_cli.py probe-cpus --count 16 --numa-node 1 | python3 -c "import sys,json; print(json.load(sys.stdin)['spec'])")
ulimit -n 65536
```

### 4.1 1 / 2 / 4 / 8 并发阶梯（验证单任务零负优化 + 高并发全生态提速）
```bash
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_scaling_ladder.py \
  --cpus "$CPUS" --numa-node 1 --repeats 2 \
  --out runtime/out/scaling_ladder_16c
```
预期结果参考：[ladder_summary.json](file:///home/wxt/agentos-next/runtime/out/scaling_ladder_16c/ladder_summary.json)（`c=1` 四生态零负优化，`c=8` 提速 `10%–32%`、峰值内存降 `65%–68%`）。

### 4.2 固定内存硬上限无 OOM 并发密度压测（`4 GiB` 纯工具 + `8 GiB` 真实 Claude Code `8..32` 路）
```bash
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_memory_density.py \
  --cpus "$CPUS" --numa-node 1 \
  --out runtime/out/memory_density_16c
```
预期结果参考：[REPORT.md](file:///home/wxt/agentos-next/runtime/out/memory_density_16c/REPORT.md)（8 GiB `swap=0` 下裸跑上限 `16` 路、28–32 路 `0%` 存活；AgentOS `32/32` 零 OOM、`5.88 GiB` 稳压、并发密度实测 `>= 2.0×`）。

### 4.3 36 路真实 Claude Code 动态流量突变 + 6 基线（含类 Rubik）+ 3 消融
```bash
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_phase_shift_ablation.py \
  --cpus "$CPUS" --numa-node 1 --mem-gib 16.0 \
  --out runtime/out/phase_shift_36claude_16c
```
预期结果参考：[REPORT.md](file:///home/wxt/agentos-next/runtime/out/phase_shift_36claude_16c/REPORT.md)（324 真实会话零失败，对比类 Rubik 检索 P95 `-55.1%`、CPU PSI `-56.7%`、RAM `-1.77 GiB`、迁移次数 `25 → 2`）。

### 4.4 96 路真实 Claude Code 537 语料库压测（384 真实会话，需先有 537 语料库合格池）
```bash
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/claude_e2e_bench.py \
  --suite corpus --cpus "$CPUS" --numa-node 1 \
  --n-per-family 32 --repeats 2 --delay-scale 0.35 \
  --out runtime/out/claude_corpus_96_16c
```
预期结果参考：[formal_summary.json](file:///home/wxt/agentos-next/runtime/out/claude_corpus_96_16c/formal_summary.json)（Heavy Bash 均耗 `-27.2%` / P95 `-33.1%`、I/O PSI `-32.9%`）。

### 4.5 96 路零重复 DS v4.1 Flash 多语言/DevOps 实录回放（96 GiB 性能 + 20 GiB 硬顶防 OOM）
```bash
# (a) 96 路零重复 × 96 GiB 内存充裕（2 轮正反交替 = 576 真实会话）
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_multilang_recorded_16c.py \
  --cpus "$CPUS" --numa-node 1 \
  --modes baseline_claude_unmanaged rubik_style_reactive agentos_claude_managed \
  --repeats 2 --n-qa 16 --copies 1 --delay-scale 0.05 --memory-max-gib 96.0 \
  --out runtime/out/multilang_recorded_96claude_16c

# (b) 96 路零重复 × 20.0 GiB 硬内存上限（swap=0，防 OOM 全维对决）
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_multilang_recorded_16c.py \
  --cpus "$CPUS" --numa-node 1 \
  --modes baseline_claude_unmanaged rubik_style_reactive agentos_claude_managed \
  --repeats 1 --n-qa 16 --copies 1 --delay-scale 0.05 --memory-max-gib 20.0 \
  --out runtime/out/multilang_recorded_96claude_20g_oom
```

### 4.6 100% 原始一比一 LLM 等待（`--delay-scale 1.0`）与零检索 / 零标签终极通用性验证
```bash
# (a) 96 路零重复 × 1.0x 原始真实 LLM 等待
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_multilang_recorded_16c.py \
  --cpus "$CPUS" --numa-node 1 \
  --modes baseline_claude_unmanaged rubik_style_reactive agentos_claude_managed \
  --repeats 1 --n-qa 16 --copies 1 --delay-scale 1.0 --memory-max-gib 96.0 \
  --out runtime/out/multilang_recorded_96claude_1xwait_16c

# (b) 160 路零重复全 8 大生态（80 多语言/DevOps + 32 QA + 24 BCB + 24 SWE）× 1.0x 原始等待
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_multilang_recorded_16c.py \
  --cpus "$CPUS" --numa-node 1 \
  --modes baseline_claude_unmanaged rubik_style_reactive agentos_claude_managed \
  --repeats 1 --n-qa 32 --n-bcb 24 --n-swe 24 --copies 1 --delay-scale 1.0 --memory-max-gib 128.0 \
  --out runtime/out/multilang_recorded_160claude_1xwait_16c

# (c) 彻底无检索、零标签：80 路纯多语言 + DevOps（16 GiB 硬顶，1.0x 原始等待）
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_multilang_recorded_16c.py \
  --cpus "$CPUS" --numa-node 1 \
  --modes baseline_claude_unmanaged rubik_style_reactive agentos_claude_managed \
  --repeats 1 --n-qa 0 --copies 1 --delay-scale 1.0 --blind-auto --memory-max-gib 16.0 \
  --out runtime/out/zero_retrieval_80ml_16g_1xwait

# (d) 完全零标签盲跑：96 路全部匿名 task_group="auto"（1.0x 原始等待）
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/bench_multilang_recorded_16c.py \
  --cpus "$CPUS" --numa-node 1 \
  --modes baseline_claude_unmanaged rubik_style_reactive agentos_claude_managed \
  --repeats 1 --n-qa 16 --copies 1 --delay-scale 1.0 --blind-auto --memory-max-gib 96.0 \
  --out runtime/out/zero_label_96blind_1xwait
```

每次压测后可统一做零残留检查：
```bash
ls /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/ | grep agentos_ || echo "LEFTOVER_CGROUPS: []"
```

---

## 5. 动机实验（Exp 1–6）复现索引

各动机实验子目录均有独立 `README.md` 与单元测试：
- **Exp 1（轨迹画像与 84% 远程等待分析）**：[motivation/exp1_characterization/README.md](file:///home/wxt/agentos-next/motivation/exp1_characterization/README.md)
- **Exp 2（静态切核漂移与 537 语料库真实回放）**：[motivation/exp2_static_drift/README.md](file:///home/wxt/agentos-next/motivation/exp2_static_drift/README.md)
- **Exp 3（微观并发竞争、队列队头阻塞与双区并行度缩放）**：[motivation/exp3_micro_contention/README.md](file:///home/wxt/agentos-next/motivation/exp3_micro_contention/README.md)
- **Exp 4（Oracle 预测收益 vs 250ms 事后降级容忍窗口）**：[motivation/exp4_oracle_reactive_tolerance/README.md](file:///home/wxt/agentos-next/motivation/exp4_oracle_reactive_tolerance/README.md)
- **Exp 5a（执行前双目标预测可行性）**：[motivation/exp5a_predictability/README.md](file:///home/wxt/agentos-next/motivation/exp5a_predictability/README.md)
- **Exp 6（16 核跨生态并行度盲视与对齐验证）**：`motivation/exp6_cross_eco_16c/run_exp6.py`

---

## 6. 一键重绘全部 5 张高清评审图件

```bash
cd /home/wxt/agentos-next
/usr/bin/python3 docs/huawei-expert-review-202611/make_review_figures.py
```
直接从 `runtime/out/*/summary.json`（已随仓库提交的规范化实测结果）无损重生 `fig1`–`fig5` 至 `docs/huawei-expert-review-202611/figures/`。

---

## 7. 生产级在线接入真实 Claude Code（CLI + 上游代理模式）

```bash
# 终端 1：拉起统一 HTTP 钩子 + 上游 LLM 代理守护进程（自动生成 Claude Code settings）
systemd-run --user --scope --quiet --collect -- \
  python3 runtime/agentos_cli.py serve \
  --cpus "$CPUS" --numa-node 1 --memory-max-gib 32.0 \
  --port 18800 \
  --upstream https://api.deepseek.com/anthropic \
  --write-settings /tmp/claude-agentos-settings.json

# 终端 2：直接用普通 Claude Code 接入托管（零侵入，默认 auto 零标签模式）
ANTHROPIC_BASE_URL=http://127.0.0.1:18800/anthropic \
  claude --settings /tmp/claude-agentos-settings.json -p "运行测试并修复失败用例"

# 实时查看五维内核遥测与调度指标
curl -s http://127.0.0.1:18800/metrics | python3 -m json.tool
```
