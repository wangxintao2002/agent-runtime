# Multi-Language & DevOps Real-LLM Agent Workload Recorder (`multilang_devops`)

使用真实 **Claude Code CLI (`v2.1.310`) + DeepSeek v4.1 Flash (`deepseek-flash[1m]`)** 录制 **80 道互不重复**的跨生态工程与运维排障任务轨迹，用于对 `AgentOSRuntime` 做零合成脚本的真实多生态高并发回放评估。

## 1. 80 题全景覆盖（5 生态 × 16 独立任务）

| 生态家族 | 题数 | 工具链与典型并发资源特征 | 实录验证统计（`dsv41-flash-20261126`） |
|---|---:|---|---|
| **C++17** | 16 | CMake + Ninja（10–14 编译单元）、多进程 `g++ -O2` 并行编译 + 原生测试 | 95 轮模型交互 / 133 工具（57 Bash） |
| **Go 1.26** | 16 | 多包 Go Module（9–11 packages）、`go test -count=1 ./...` / `gofmt` / `go vet` | 103 轮模型交互 / 128 工具（69 Bash） |
| **Rust 1.96** | 16 | 零外网纯 `std` Cargo 工作区（7–9 crates）、`cargo test --workspace`（`rustc` + LLVM） | 115 轮模型交互 / 130 工具（89 Bash） |
| **Node.js v20** | 16 | ESM 多文件测试套件（11–13 文件）、`node --test tests/*.test.mjs` | 103 轮模型交互 / 119 工具（69 Bash） |
| **DevOps 排障** | 16 | `zstd -T0 -d -f` 解压 96k–110k JSONL 日志 + `sqlite3` + `jq`/`rg`/`awk` + 黑盒 `./verify_incident.sh` | 174 轮模型交互 / 259 工具（244 Bash，**16/16 `VERIFY_OK`**） |
| **合计** | **80** | **5 大非 Python 工程与系统运维生态** | **80/80 `trace_complete`，590 轮模型交互 / 769 工具** |

## 2. 录制与断点续录命令

```bash
cd /home/wxt/agentos-next
export DS_API_KEY="<your-key>"

# 小规模冒烟（2 题）
python3 motivation/trace/workloads/multilang_devops/record_multilang_devops.py \
  --name dsv41-smoke --tasks cpp_ringbuf devops_oom_triage --workers 2

# 完整录制全部 80 题（自动跳过已 trace_complete 的题目）
python3 motivation/trace/workloads/multilang_devops/record_multilang_devops.py \
  --name dsv41-flash-20261126 --skip-existing --workers 8
```

## 3. 离线回放契约（零网络确定性复现）

每道任务目录（位于 `motivation/trace/runs/multilang_devops/<name>/<task_id>/`，默认被 `.gitignore` 排除避免大体积入库）包含：
- `workspace_initial/`：录制前的洁净仓库快照（无 `build/`、`target/` 或已解压日志，每次回放从零拷贝执行真实编译/测试/解压）；
- `requests/0001..NNNN/`：真实 Anthropic SSE 响应帧与时间戳（支持 `--delay-scale 1.0` 一比一原始等待或任意倍率回放）；
- `events.jsonl`、`prompt.txt`、`metadata.json`、`summary.json`。

回放评测入口见 [runtime/bench_multilang_recorded_16c.py](file:///home/wxt/agentos-next/runtime/bench_multilang_recorded_16c.py) 与总复现指南 [docs/REPRODUCTION.md](file:///home/wxt/agentos-next/docs/REPRODUCTION.md)。
