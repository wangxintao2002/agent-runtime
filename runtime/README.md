# AgentOS Runtime (`runtime/`)

面向高并发多智能体（真实 **Claude Code CLI** 及通用宿主机工具调用）的**纯在线预测与反馈协同两级运行时调度系统**。核心调度零离线训练、零静态权重调参、零业务标签依赖（默认 `auto` 全自动识别，可选标准云原生 `lc` 延迟敏感 QoS）。

## 核心模块

- `models.py`：通用数据结构、`auto / lc` 云原生 QoS 抽象、连续 Amdahl 资源预测决策结构，以及零 fork 的 `$EPOCHREALTIME` + POSIX `times` 纯命令计时解析。
- `predictor.py`：亚毫秒纯在线对数空间对角岭回归资源预测器（预测 `cpu_s / wall_s / W_s / W_p / eff_cores / mem_mib / pids`，融合阶段、命令结构、输入规模特征及内核 PSI 竞争删失防负反馈），输出竞争不变 SRPT 工作量估时并消除冷启动与跨语言耦合。
- `macro_controller.py`：后台 20 Hz 动态需求比例 `cpu.weight` 宏观控制器——对普通无标签流量按实时轻/重核需求动态分配权重、实现 `0` 次 `cpuset` 重建；对显式 `lc` 保留硬洁净核隔离，并在 `LLM_INFLIGHT` 远程等待时实现零迟滞核预回收。
- `scheduler.py`：`AgentOSRuntime` 与统一有界 `AdaptiveParallelGate`——基于实时内核 PSI 竞争观测与工作量估时执行带老化防饥饿的 SRPT 准入，充裕内存下维持有界并行与 `p >= 2`、紧内存下按内核实时内存水位平滑背压防 OOM。
- `parallelism.py`：跨生态无侵入并行度对齐注入器（环境变量 + 安全 CLI 参数改写，覆盖 Python BLAS/pytest-xdist、Node.js、Go、C++ `ninja`/`make`、Rust `cargo`、`zstd`）。
- `cgroup_manager.py`：委托 Linux cgroup v2 分层执行底座（自动启用 `+cpu` 控制器与 `interactive` / `fast` / `heavy/shared` / `heavy/s*` 车道，支持动态 `cpu.weight` 更新）+ 50 ms 五维内核遥测与实时零延迟 `live_mem_ratio(fresh=True)`。
- `reactive_fallback.py`：干扰感知后台进程组兜底降级器（按真实 CPU 时间、有效并行核数、内存与 PID 阈值降级，不误伤普通 Shell 管道）并回写遥测完成在线学习。
- `claude_gateway.py` & `agentos_cli.py`：多会话真实 Claude Code 原生 HTTP 钩子网关（托管态包装计时、非托管 Linux 基线零开销直通）、离线确定性 SSE 回放代理与生产级在线托管 CLI（`probe-cpus` / `gen-config` / `serve`）。
- `eval_predictor_online.py`：严格因果流式在线预测精度评估器（对比旧 Signature EMA 与新在线岭回归的 `log-MAE`、相对误差、Spearman 与决策 P95）。

## 快速验收

```bash
# 运行全部 46 项 runtime 单测 + 真 Linux cgroup v2 + 在线上游代理集成测试
systemd-run --user --scope --quiet --collect -- python3 -m unittest discover -s runtime/tests -v

# 验证零残留 cgroup
ls /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/ | grep agentos_ || echo "LEFTOVER_CGROUPS: []"
```

更多压测复现命令与在线接入示例见 [docs/REPRODUCTION.md](../docs/REPRODUCTION.md)。
