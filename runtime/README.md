# AgentOS Runtime (`runtime/`)

面向高并发多智能体（真实 **Claude Code CLI `v2.1.310`** 及通用宿主机工具调用）的**预测与反馈协同两级运行时调度系统**。核心调度零业务标签依赖（默认 `auto` 全自动识别，可选标准云原生 `lc` 延迟敏感 QoS）。

## 核心模块

- `models.py`：通用数据结构、`auto / lc` 云原生 QoS 抽象以及零 fork 的 POSIX `times` 子进程真实 CPU 时间解析。
- `predictor.py`：亚毫秒双目标执行前在线预测器（冷启动跨生态先验 + 复合 Shell 管线主段签名防污染 + 会话因果历史 + 基于真实 CPU 时间的在线自校准），自动将 I/O 等待型轻客户端分流至 `fast` 洁净核车道、将重计算任务区分为 `low_parallel` 与 `true_parallel`。
- `macro_controller.py`：工作守恒宏观动态核预算控制器，平等为显式 `lc` 与无标签 `fast` 轻交互突发按需保留洁净核、守住重池公平保底核数，并在任意 Agent 进入 `LLM_INFLIGHT` 远程等待时实现零迟滞核预回收。
- `scheduler.py`：`AgentOSRuntime` 与 `AdaptiveParallelGate`——充裕内存（`<65%`）下采用有界处理器共享避免 `M/G/K` 重尾队头阻塞并保持 `p >= 2`、单任务自动满核；紧内存（`>=65%/78%/88%`）下按内核零延迟内存水位平滑收窄并发与并行度防 OOM。
- `parallelism.py`：跨生态无侵入并行度对齐注入器（环境变量 + 安全 CLI 参数改写，覆盖 Python BLAS/pytest-xdist、Node.js、Go、C++ `ninja`/`make`、Rust `cargo`、`zstd`）。
- `cgroup_manager.py`：委托 Linux cgroup v2 分层执行底座（`interactive` / `fast` / `heavy/shared` / `heavy/s*`）+ 50 ms 五维内核遥测与实时零延迟 `live_mem_ratio(fresh=True)`。
- `reactive_fallback.py`：250 ms 后台进程组兜底降级器（支持直接子进程与 `setsid -w` 外部 Claude Code 工具进程组），拦截未知黑盒重脚本并回写遥测完成在线学习。
- `claude_gateway.py` & `agentos_cli.py`：多会话真实 Claude Code 原生 HTTP 钩子网关、离线确定性 SSE 回放代理与生产级在线托管 CLI（`probe-cpus` / `gen-config` / `serve`）。

## 快速验收

```bash
# 运行全部 22 项离线单测 + 真 Linux cgroup v2 + 在线上游代理集成测试
systemd-run --user --scope --quiet --collect -- python3 -m unittest discover -s runtime/tests -v

# 验证零残留 cgroup
ls /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/ | grep agentos_ || echo "LEFTOVER_CGROUPS: []"
```

更多压测复现命令与在线接入示例见 [docs/REPRODUCTION.md](../docs/REPRODUCTION.md)。
