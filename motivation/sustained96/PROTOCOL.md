# 五类工程任务的 96 并发对照

[端到端实验结果（归档基线）](RESULTS.md) · [Route A 纯在线预测与动态权重四套基准结果（2026-12-06）](RESULTS_ROUTE_A_20261206.md)

C++、Go、Rust、Node.js、DevOps 每类 24 条独立轨迹，由原录制的每类 16 条和新录的每类 8 条组成。每轮 120 条轨迹各执行 3 次，共 360 次。每次都从初始工作区运行 Claude Code 和真实本地工具；录制的模型响应按原始等待时间回放。

以 96 个在途任务为上限，任务退出后立即补位，同一轨迹的副本不能同时在途。两种策略使用同一任务清单和同一下发种子。第一组先跑 AgentOS 再跑 Linux；第二组反序。每轮新建共享 Go 构建缓存。本机默认使用 NUMA 0 上的 16 个物理核，cgroup 内存上限为 96 GiB，禁用 swap。启动前检查该节点至少有 32 GiB 空闲内存加可回收文件页。

主要看整批结束时间、整批从启动到完成第 50%、90%、95% 任务的时间，以及单个任务从启动到退出的中位数和 P95。按任务家族拆分平均时延，同时核对 cgroup CPU 秒数、内存峰值、存活进程和线程数峰值。模型回合、工具计数、执行产物及退出码均参与完整性检查。历史混合数据单独存档。[历史混合结果](MIXED_RESULTS_20261127.md)

在仓库根目录运行，每次选一个新的输出目录。

```sh
python -m runtime.bench_sustained \
  --new-recording-dir motivation/trace/runs/multilang_devops/ds-sustained40-nov27 \
  --out motivation/sustained96/out/engineering-replication
```

任务清单、两组的四份逐任务原始数据、环境采样和成对比较分别写入输出目录。主入口只接受五类工程任务。
