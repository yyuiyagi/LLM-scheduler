# LLM Scheduler

用于比较 no-batch 与 FIFO continuous batching 的 LLM 离散事件模拟器。

## 代码耗时约定

所有时间字段统一使用毫秒。

```text
T_prefill = prefill_tokens * PrefillTime
T_decode  = BaseTime
          + sum(request_blocks) * (KvLoadTime + KvComputeTime)
```

- 只有存在 active decode 时计算 `BaseTime` 和 decode KV 成本。
- `MaxToken` 是总输出 token 数，包含 prefill 结束时产生的首 token；decode step 数为 `MaxToken - 1`。
- `TTFT = FirstToken - Arrival`，`ITL = (Finish - FirstToken) / (MaxToken - 1)`。
- step 时间拆分为 `PrefillTime`、`KvLoadTime`、`KvComputeTime` 和固定 decode 开销。

默认参数：

| 字段 | 值 |
|---|---:|
| `MaxBatch` | 32 |
| `BaseTime` | 5.0 ms |
| `PrefillTime` | 0.15 ms/token |
| `KvBlockSize` | 64 tokens |
| `KvBlockCapacity` | 6144 blocks |
| `MaxPrefillTokensPerStep` | 1024 tokens |
| `KvLoadTime` | 0.0055 ms/block |
| `KvComputeTime` | 0.0010 ms/block |

## 运行方法

要求 `g++` 和 `make`，使用 C++20。

```bash
make all
```

运行测试：

```bash
make test
```

测试数据和中间结果写入 `build/test-data/`。

运行 benchmark：

```bash
make benchmark
```

输出：

```text
build/benchmark/sweep.csv
build/benchmark/poisson_long_tail_sweep.svg
build/benchmark/poisson_long_tail_lambda_*.csv
```

## 代码结构

```text
include/
  types.hpp          Request、Config 和状态
  block.hpp          KV block 分配、释放和容量计算
  results.hpp        统计、百分位和成本汇总
  no_batch.hpp
  queue_batch.hpp
src/
  no_batch.cpp
  queue_batch.cpp    FIFO batching、chunked prefill 和 KV 准入
tests/
  scenario_tests.cpp
  queue_batch_tests.cpp
bench/
  benchmark.cpp
  results/
    sweep.csv
    poisson_long_tail_sweep.svg
docs/
  algorithm.md       算法、实现细节和参数说明
```

## Benchmark

固定 2,000 个请求和随机种子，只改变 Poisson 到达率。

| 参数 | 值 |
|---|---|
| 到达率 | 0.25, 0.5, 1, 2, 4, 8 req/s |
| Prompt | log-normal，P50/P99 = 526 / 3,469 tokens |
| Output | log-normal，P50/P99 = 94 / 1,024 tokens |
| 总输出 | 385,932 tokens |

![Wall Time](bench/results/poisson_long_tail_sweep.svg)

| λ req/s | No-batch (s) | Queue-batch (s) | 加速 |
|---:|---:|---:|---:|
| 0.25 | 8,096.390 | 8,096.390 | 1.000x |
| 0.50 | 4,048.497 | 4,048.497 | 1.000x |
| 1.00 | 2,208.802 | 2,024.550 | 1.091x |
| 2.00 | 2,182.697 | 1,012.760 | 2.155x |
| 4.00 | 2,179.949 | 508.751 | 4.285x |
| 8.00 | 2,179.795 | 324.275 | 6.722x |

完整指标见 [sweep.csv](bench/results/sweep.csv)。
