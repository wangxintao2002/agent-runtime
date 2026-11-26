# 实验 3：固定预算下的组内微观冲突与加核收益分化

本目录落实动机实验 **3**，严格在 `/home/wxt/agentos-next` 中执行，只读引用 `/home/wxt/multi-agent` 中的 537 条真实录制轨迹，在 **Linux cgroup v2 委托 `cpuset` + `memory` + `pids` 硬边界**（Socket 1 独立物理核，NUMA 1，无 swap，32 GiB 内存上限，禁用跨核逃逸）下完成三组微观实测：

1. **实验 3c（加核收益与 CPU 虚胖分化，补齐实验 5a 延后的“加核收益”验证）**：
   - **真实轨迹面板（12 个来自 537 条真实轨迹的高 CPU 调用）**：6 个真实 `BigCodeBench` `check.py` 与 6 个真实 `SWE-rebench` `pytest/python` 调用，在各自重建后的真实工作区与原生虚拟环境中，先预热 1 次消除冷页缓存/字体缓存偏差，再以交错顺序在 `1 / 2 / 4 / 8` 核与 `8 核 + 限线程(OMP/OPENBLAS/MKL/BLIS/NUMEXPR=1)` 下各重复 3 次，测量墙钟加速比与 CPU 消耗膨胀倍数。
   - **受控并行/串行对照面板（4 个显式分栏对照基准）**：`ctrl_numpy_gemm`（大矩阵 BLAS 并行）、`ctrl_sklearn_rf`（多线程 `joblib` 随机森林）、`ctrl_mp_workers`（多进程并行工作池）、`ctrl_serial_python`（纯串行对照），在完全相同的硬件配额下对照，避免将人工/受控负载与真实轨迹混为一谈。
2. **实验 3a（固定 8 核预算内的组内并发超订与线程互殴）**：
   - **真实重调用 8 并发批次**（8 个真实高 CPU 调用同时到达 8 核池）：对比 `OS 共享不限线程`、`共享 + 限线程(t=1)`、`并发上限 K=2 不限线程`、`4 槽×2 核隔离 + 限线程(t=1)`。
   - **真并行重调用 8 并发批次**（8× `ctrl_numpy_gemm` 同质 BLAS 并行调用同时到达 8 核池）：对比 `OS 共享不限线程`、`共享 + 限线程(t=1)`、`2 槽×4 核隔离(t=4)`、`4 槽×2 核隔离(t=2)`。
3. **实验 3b（固定 4 核预算下的简单 FIFO 限并发队头阻塞 HOL vs 执行前轻重分流）**：
   - 构造 **50 次真实录制工具调用**的确定性混合到达流（**40 次 / 80% 真实 SWE 轻调用** `<0.25s` + **10 次 / 20% 真实重调用** `1.5–12s`，到达窗口 `12s`），对比：
     1. `os_shared`（4 核 CFS 共享，不限并发与线程）
     2. `fifo_cap_k2`（无执行前分类的简单全局 FIFO 限并发 `K=2`）
     3. `split_cap_shared`（基于实验 5a 执行前规则轻重分流：重队列限 `K=2`，轻调用快车道免排队，4 核共享不限线程）
     4. `split_iso_tcap`（执行前轻重分流 + 1 核轻调用专属快车道 + 3 核重队列 `K=2` + 限线程 `t=1`）

## 测量严谨性与诚实边界

- **消除冷缓存伪加速**：3c 在每个重建工作区先执行 1 次不计时的预热运行，再以轮换顺序跑 3 轮正式测量，防止首次磁盘页缓存 / Matplotlib 字体缓存 I/O 误归因到 1 核造成虚假加速比。
- **宿主机干扰审计**：每轮试验均在实验 cpuset 之外采集 50 ms cgroup 遥测（`cpu.stat`、`cpu.pressure`、`memory.events`），并记录对应物理核 SMT 兄弟线程的宿主机忙碌比例。
- **零残留清理**：所有临时工作区与 cgroup 子树均在 `finally` 块中强制回收并校验退出后无残留。
- **真实负载与受控对照严格分栏**：报告与图表中明确区分“537 条真实录制调用”与“受控真并行对照基准”。

## 复现命令

从 `/home/wxt/agentos-next` 根目录运行（需在用户级 `systemd` delegated scope 下运行以启用 cgroup v2 `cpuset`）：

```bash
# 1. 运行离线单元测试
.venv-analysis/bin/python -m unittest discover -s motivation/exp3_micro_contention/tests -v

# 2. 快速冒烟验证（1 次重复，验证环境、cgroup 与清理）
systemd-run --user --scope --quiet --collect \
  .venv-analysis/bin/python motivation/exp3_micro_contention/run_exp3.py \
  --out motivation/exp3_micro_contention/out/smoke \
  --cpus 44-51 --suite all --repeats 1 --smoke

# 3. 正式全量实验（8 核 44-51，3 次重复）
systemd-run --user --scope --quiet --collect \
  .venv-analysis/bin/python motivation/exp3_micro_contention/run_exp3.py \
  --out motivation/exp3_micro_contention/out/formal-8c-r1 \
  --cpus 44-51 --suite all --repeats 3

# 4. 汇总分析并生成 REPORT.md 与 4 张论文级图表
.venv-analysis/bin/python motivation/exp3_micro_contention/analyze.py \
  --in-dir motivation/exp3_micro_contention/out/formal-8c-r1
.venv-analysis/bin/python motivation/exp3_micro_contention/plot.py \
  --in-dir motivation/exp3_micro_contention/out/formal-8c-r1
```
