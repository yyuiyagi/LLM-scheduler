# LLM Scheduler

用于比较 no-batch、FIFO continuous batching 和 prefill-reserved batching 的
LLM 离散事件模拟器。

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
- benchmark 中的 `ITL P50/P99` 是各请求平均 ITL 的跨请求分布，与 Goodput 的 SLA 口径一致。
- step 时间拆分为 `PrefillTime`、`KvLoadTime`、`KvComputeTime` 和固定 decode 开销。

默认参数：

| 字段 | 值 |
|---|---:|
| `MaxBatch` | 32 |
| `BaseTime` | 5.0 ms |
| `PrefillTime` | 0.15 ms/token |
| `KvBlockSize` | 64 tokens |
| `KvBlockCapacity` | 6144 blocks |
| `MaxPrefillTokensPerStep` | 256 tokens |
| `MaxWaitingRequests` | 0 |
| `KvLoadTime` | 0.0055 ms/block |
| `KvComputeTime` | 0.0010 ms/block |
| `TTFTSafetyMargin` | 10.0 ms |
| `PrefillLengthPenalty` | 0.01 ms/token |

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

也可以指定输出目录：

```bash
./build/compare_benchmark build/benchmark
```

benchmark 会分别运行 no-batch、QueueBatch 和 OnePrefill，三者使用相同的请求副本与配置。
第二个参数可覆盖 OnePrefill 的 waiting backpressure 阈值：

```bash
./build/compare_benchmark build/benchmark 0
```

输出：

```text
build/benchmark/sweep.csv
build/benchmark/poisson_long_tail_sweep.svg
build/benchmark/chat_cached_70_sweep.svg
build/benchmark/chat_cached_80_sweep.svg
build/benchmark/long_context_sweep.svg
build/benchmark/long_context_cached_sweep.svg
build/benchmark/chat_lambda_*.csv
build/benchmark/chat_cached_70_lambda_*.csv
build/benchmark/chat_cached_80_lambda_*.csv
build/benchmark/long_context_lambda_*.csv
build/benchmark/long_context_cached_lambda_*.csv
```

## 代码结构

```text
include/
  types.hpp          Request、Config 和状态
  block.hpp          KV block 分配、释放和容量计算
  results.hpp        统计、百分位和成本汇总
  no_batch.hpp
  queue_batch.hpp
  one_prefill_batch.hpp
src/
  no_batch.cpp
  queue_batch.cpp    FIFO batching、chunked prefill 和 KV 准入
  one_prefill_batch.cpp
                     decode 最多使用 MaxBatch - 1，保留一个 prefill 位置
tests/
  scenario_tests.cpp
  queue_batch_tests.cpp
bench/
  benchmark.cpp
  results/
    sweep.csv
    poisson_long_tail_sweep.svg
    chat_cached_70_sweep.svg
    chat_cached_80_sweep.svg
    long_context_sweep.svg
    long_context_cached_sweep.svg
```

## Benchmark

使用固定随机种子和以下 workload。Prefix hit 只跳过对应 prompt 前缀的 prefill 计算，不共享物理 KV block。

| workload | 请求数 | Prompt P50/P99 | Output P50/P99 | Target / realized hit |
|---|---:|---:|---:|---:|
| `chat` | 2,000 | 526 / 3,469 | 94 / 1,024 | 0% |
| `chat_cached_70` | 2,000 | 526 / 3,469 | 94 / 1,024 | 70% / 65.6% |
| `chat_cached_80` | 2,000 | 526 / 3,469 | 94 / 1,024 | 80% / 75.7% |
| `long_context` | 500 | 8,183 / 54,110 | 456 / 3,238 | 0% |
| `long_context_cached` | 500 | 8,183 / 54,110 | 456 / 3,238 | 80% / 79.8% |

系统吞吐与有效吞吐：

`goodput = 同时满足 TTFT 与平均 ITL SLA 的完成请求数 / wall time`。
默认 SLA 为 `TTFT <= 200 ms`、请求平均 `ITL <= 50 ms`。

下表列出全部核心结果。`TTFT/ITL` 均为 P99，单位 ms；`Goodput` 单位 req/s；`Reject` 是全部到达请求中的拒绝比例。

### 正常 Chat

0% Prefix Cache：

| λ | No-batch GP | No-batch TTFT/ITL | Queue GP | Queue TTFT/ITL | OnePrefill GP | OnePrefill TTFT/ITL | Reject |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.160 | 5,143.6 / 5.4 | 0.209 | 584.1 / 8.7 | 0.199 | 169.1 / 6.9 | 19.50% |
| 0.50 | 0.208 | 10,225.3 / 5.4 | 0.409 | 614.4 / 11.7 | 0.395 | 172.2 / 7.6 | 19.95% |
| 1.00 | 0.013 | 188,309.1 / 5.4 | 0.782 | 638.5 / 18.0 | 0.786 | 183.2 / 9.2 | 20.45% |
| 2.00 | 0.002 | 1,156,528.3 / 5.4 | 1.400 | 861.6 / 34.0 | 1.548 | 188.4 / 13.0 | 21.60% |
| 4.00 | 0.000 | 1,654,808.8 / 5.4 | 2.064 | 1,194.9 / 45.1 | 2.962 | 188.8 / 17.5 | 24.70% |
| 8.00 | 0.000 | 1,905,168.7 / 5.4 | 0.068 | 67,648.1 / 46.3 | 5.430 | 191.0 / 22.4 | 30.20% |
| 10.00 | 0.000 | 1,955,240.7 / 5.4 | 0.025 | 117,141.7 / 46.3 | 6.435 | 192.2 / 30.3 | 33.45% |
| 12.00 | 0.000 | 1,988,622.0 / 5.4 | 0.018 | 150,328.3 / 46.3 | 7.366 | 193.5 / 36.0 | 36.10% |
| 16.00 | 0.000 | 2,030,348.7 / 5.4 | 0.003 | 192,059.0 / 46.4 | 8.333 | 196.2 / 42.4 | 45.05% |

70% Target Prefix Cache：

| λ | No-batch GP | No-batch TTFT/ITL | Queue GP | Queue TTFT/ITL | OnePrefill GP | OnePrefill TTFT/ITL | Reject |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.191 | 4,903.6 / 5.4 | 0.246 | 175.7 / 6.0 | 0.244 | 144.9 / 6.0 | 1.15% |
| 0.50 | 0.265 | 9,332.5 / 5.4 | 0.492 | 181.5 / 6.7 | 0.488 | 151.9 / 6.6 | 1.15% |
| 1.00 | 0.018 | 74,822.2 / 5.4 | 0.981 | 192.0 / 7.6 | 0.976 | 156.8 / 7.8 | 1.20% |
| 2.00 | 0.003 | 1,013,315.5 / 5.4 | 1.948 | 213.0 / 10.0 | 1.947 | 165.6 / 9.9 | 1.45% |
| 4.00 | 0.000 | 1,510,828.0 / 5.4 | 3.838 | 236.4 / 13.6 | 3.880 | 175.2 / 13.2 | 1.45% |
| 8.00 | 0.000 | 1,761,187.9 / 5.4 | 7.321 | 321.3 / 24.6 | 7.544 | 183.2 / 21.8 | 3.15% |
| 10.00 | 0.000 | 1,811,259.9 / 5.4 | 7.061 | 1,540.6 / 30.0 | 9.192 | 184.6 / 26.1 | 4.95% |
| 12.00 | 0.000 | 1,844,641.2 / 5.4 | 0.920 | 8,445.7 / 27.1 | 10.283 | 189.7 / 28.1 | 10.70% |
| 16.00 | 0.000 | 1,886,367.9 / 5.4 | 0.475 | 47,377.1 / 25.7 | 10.992 | 193.1 / 33.6 | 27.30% |

80% Target Prefix Cache：

| λ | No-batch GP | No-batch TTFT/ITL | Queue GP | Queue TTFT/ITL | OnePrefill GP | OnePrefill TTFT/ITL | Reject |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.192 | 4,893.6 / 5.4 | 0.247 | 118.9 / 5.8 | 0.247 | 118.9 / 5.8 | 0.00% |
| 0.50 | 0.268 | 9,226.9 / 5.4 | 0.494 | 124.4 / 6.1 | 0.494 | 123.3 / 6.1 | 0.00% |
| 1.00 | 0.030 | 66,790.0 / 5.4 | 0.988 | 127.2 / 7.1 | 0.988 | 124.8 / 7.2 | 0.00% |
| 2.00 | 0.003 | 991,312.3 / 5.4 | 1.975 | 145.9 / 8.2 | 1.975 | 142.7 / 8.6 | 0.00% |
| 4.00 | 0.000 | 1,488,690.4 / 5.4 | 3.934 | 153.2 / 10.9 | 3.934 | 146.3 / 11.0 | 0.10% |
| 8.00 | 0.000 | 1,739,050.3 / 5.4 | 7.725 | 193.7 / 17.7 | 7.744 | 161.9 / 17.4 | 0.65% |
| 10.00 | 0.000 | 1,789,122.3 / 5.4 | 9.329 | 324.7 / 19.8 | 9.537 | 177.0 / 20.6 | 1.40% |
| 12.00 | 0.000 | 1,822,503.6 / 5.4 | 8.019 | 1,646.5 / 21.1 | 10.914 | 182.8 / 23.3 | 5.40% |
| 16.00 | 0.000 | 1,864,230.3 / 5.4 | 1.041 | 26,048.4 / 18.8 | 11.988 | 193.2 / 27.9 | 20.90% |

### Long Context

Prompt P50/P99 为 8,183/54,110，Output P50/P99 为 456/3,238。`long_context_cached` 的目标缓存率是 80%，实际约为 79.8%。

| Workload | λ | No-batch GP | No-batch TTFT/ITL | Queue GP | Queue TTFT/ITL | OnePrefill GP | OnePrefill TTFT/ITL | Reject |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold | 0.25 | 0.000 | 922,032.9 / 10.5 | 0.000 | 20,393.7 / 60.9 | 0.000 | — / — | 100.00% |
| cold | 0.50 | 0.000 | 1,966,620.8 / 10.5 | 0.000 | 323,903.6 / 66.9 | 0.000 | — / — | 100.00% |
| cold | 1.00 | 0.000 | 2,494,854.0 / 10.5 | 0.000 | 828,734.4 / 67.0 | 0.000 | — / — | 100.00% |
| cold | 2.00 | 0.000 | 2,759,436.3 / 10.5 | 0.000 | 1,092,621.7 / 67.0 | 0.000 | — / — | 100.00% |
| cold | 4.00 | 0.000 | 2,891,727.5 / 10.5 | 0.000 | 1,224,700.0 / 66.9 | 0.000 | — / — | 100.00% |
| cached | 0.25 | 0.003 | 313,546.4 / 10.5 | 0.068 | 2,185.0 / 21.3 | 0.069 | 189.9 / 6.3 | 70.60% |
| cached | 0.50 | 0.001 | 1,298,077.8 / 10.5 | 0.096 | 2,591.7 / 38.6 | 0.136 | 189.7 / 6.8 | 71.00% |
| cached | 1.00 | 0.000 | 1,822,566.0 / 10.5 | 0.022 | 112,391.2 / 65.5 | 0.269 | 193.0 / 7.8 | 71.00% |
| cached | 2.00 | 0.000 | 2,087,148.3 / 10.5 | 0.007 | 359,434.2 / 65.6 | 0.517 | 199.6 / 9.5 | 71.00% |
| cached | 4.00 | 0.000 | 2,219,439.5 / 10.5 | 0.002 | 489,367.5 / 65.4 | 0.867 | 202.0 / 11.5 | 73.20% |

![Chat SLA Goodput](bench/results/poisson_long_tail_sweep.svg)

![Long-context SLA Goodput](bench/results/long_context_sweep.svg)

![Cached Long-context SLA Goodput](bench/results/long_context_cached_sweep.svg)

## 结果总结

- No-batch 的 ITL 始终较低，但无法维持并发负载下的 TTFT。
- QueueBatch 提高了吞吐，但过载后 TTFT 尾部迅速恶化。
- OnePrefill 使用 slack 排序、逐 prompt 连续 prefill 和 waiting backpressure，将失败主要转化为 reject。
- 70% 缓存、λ=12 时，OnePrefill 的 Goodput 为 10.283 req/s，TTFT/ITL P99 为 189.7/28.1 ms。
- 80% 缓存、λ=12 时，OnePrefill 的 Goodput 为 10.914 req/s，TTFT/ITL P99 为 182.8/23.3 ms。
- cold long-context 的所有请求都被 reject，因为 8K prompt 的 prefill 下界已超过 200 ms TTFT SLA。
- cached long-context、λ=4 时，OnePrefill Goodput 为 0.867 req/s，TTFT/ITL P99 为 202.0/11.5 ms，但拒绝率为 73.20%。

完整指标、拒绝数、KV 峰值和 DecodeWait 见 [sweep.csv](bench/results/sweep.csv)。
