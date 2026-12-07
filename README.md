# AgentOS Next — 面向高并发多智能体的主机原生资源调度运行时

面向宿主机高并发本地工具执行型 AI Agent（真实 **Claude Code CLI** + **Linux cgroup v2 `cpuset`/`cpu`/`memory`/`pids`**）的**纯在线预测与反馈协同两级运行时调度系统**。

核心解决高并发多 Agent 共部署下的三大系统痛点：
1. **跨生态并行度盲视（Oversubscription & OOM）**：`ninja` / `cargo` / `go test` / `node --test` / `zstd -T0` / `OpenBLAS` 盲目按宿主机总核数拉满线程，导致内存暴涨、PID 激增与内核 OOM-kill；
2. **毫秒级轻重翻转与队头阻塞（HOL）**：单 Agent 会话内短交互/I/O 调用与重编译/重测试高频交替，传统容器级静态切核或无语义事后降级（类 Rubik 250ms）无法兼顾尾时延与吞吐；
3. **LLM 远程思考长空窗（68%–89% 空闲）**：通过网关 `LLM_INFLIGHT` 状态信号实现零迟滞核预算预回收。

---

当前调度实验使用经典 5 大工程生态（C++、Go、Rust、Node.js、DevOps）及全新 5 大跨生态 OOD 任务（Python+OpenBLAS、纯 C/GNU Make、pigz/xz+SQLite/Pandas ETL、零先验黑盒脚本、C/Python/Node 混编）的真实录制轨迹，在 96 并发持续补位与 `12–14 GiB` (`swap=0`) 紧内存下对比 Linux 默认调度与 AgentOS。[实验口径和复现入口](motivation/sustained96/PROTOCOL.md) · **[最新 Route A V5–V5.3 全套基准与跨生态防过拟合结果](motivation/sustained96/RESULTS_ROUTE_A_20261206.md)**

## 仓库结构

```text
agentos-next/
├── runtime/                        # 核心两级运行时、生产 CLI、压测基准与 62 项单测/集成测试
│   ├── models.py                   # 通用云原生 QoS 抽象（默认 auto 零标签 / 可选 lc）+ 零 fork 纯命令计时解析
│   ├── predictor.py                # 亚毫秒非平稳纯在线对数岭回归预测器（遗忘 RLS + 解释器子命令解耦 + PSI 竞争删失）
│   ├── macro_controller.py         # 20Hz 动态需求比例 cpu.weight（0 cpuset 重建）+ LLM_INFLIGHT 零迟滞核回收
│   ├── scheduler.py                # 多维闭环 AdaptiveParallelGate（凸老化 SRPT + 会话结转 + PSI-AIMD + 工作集内存准入）
│   ├── parallelism.py              # 跨生态无侵入环境变量 & CLI 并行度对齐（含单核快车道隐式 BLAS 自旋锁防护）
│   ├── cgroup_manager.py           # 委托 Linux cgroup v2 车道（+cpu 动态权重）+ 50ms/250ms 实时 CPU/Memory PSI 与工作集遥测
│   ├── reactive_fallback.py        # 干扰感知后台进程组兜底降级与用量采样
│   ├── claude_gateway.py           # 多会话真实 Claude Code HTTP 钩子 + 离线 SSE 回放网关
│   ├── agentos_cli.py              # 生产级统一 CLI（probe-cpus / gen-config / serve 上游代理与钩子）
│   ├── eval_predictor_online.py    # 严格因果流式在线预测精度评估器
│   ├── bench_*.py                  # 96 并发纯工程交叉基准、内存密度、阶段突变消融与多语言压测
│   ├── out/                        # 规范化实测汇总 JSON 与报告
│   └── tests/                      # 62 项离线单测 + 真 cgroup v2 + 代理端到端测试
├── motivation/                     # 动机实证实验（Exp 1–6）与真实大模型轨迹录制器
│   ├── trace/                      # Claude Code + DeepSeek 录制/回放框架（含经典 80/120 题与 120 题 OOD 跨生态录制器）
│   └── exp1..exp6/                 # 6 组完整系统动机实验代码、分析与测试
└── docs/                           # 复现手册、技术评审报告、高清实测图表与汇报 PPT
    ├── REPRODUCTION.md             # 完整端到端复现指南（环境/单测/录制/全部基准/生产部署）
    ├── huawei-expert-review-202611/# 技术评审 7 张王牌汇总、硬核 Q&A 与 5 张高清实测图
    └── group-meeting-20261125/     # 组会汇报 PPT、图表生成脚本与逐页讲稿
```

---

## 快速开始

```bash
# 1. 运行全部 62 项核心单测与真实 cgroup v2 / 上游代理集成测试（~6 秒）
systemd-run --user --scope --quiet --collect -- python3 -m unittest discover -s runtime/tests -v

# 2. 探测单 NUMA 最空闲 16 个物理核
python3 runtime/agentos_cli.py probe-cpus --count 16 --numa-node 1

# 3. 30 秒一键现场演示
bash runtime/demo_live_huawei.sh
```

完整实验复现命令、80 题多语言/DevOps 轨迹录制方法与生产级接入指南请见 **[docs/REPRODUCTION.md](docs/REPRODUCTION.md)**；全部 7 组硬核实测结论（含 8 GiB 无 OOM 并发密度 `>= 2.0×`、36 路类 Rubik 对照与消融、96/160 路 `1.0×` 原始 LLM 等待、80 路零检索及 96 路零标签盲跑）见 **[docs/huawei-expert-review-202611/华为专家技术评审汇报与硬核Q&A.md](docs/huawei-expert-review-202611/华为专家技术评审汇报与硬核Q&A.md)**。
