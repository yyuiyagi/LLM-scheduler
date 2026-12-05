# LLM Scheduler

用于比较 no-batch、FIFO continuous batching、OnePrefill 消融调度器和
TunedPrefill 的 LLM 离散事件模拟器。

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

benchmark 会分别运行 no-batch、QueueBatch、OnePrefill 和 TunedPrefill，四者使用相同的请求副本与配置。
第二个参数可覆盖 OnePrefill 的 waiting backpressure 阈值：

```bash
./build/compare_benchmark build/benchmark 0
```

可选第三个参数用于单独运行一个消融变体：

```bash
./build/compare_benchmark build/benchmark 0 full_1024
```

输出：

```text
build/benchmark/sweep.csv
build/benchmark/poisson_long_tail_sweep.svg
build/benchmark/poisson_long_tail_goodput_percent.svg
build/benchmark/chat_cached_70_sweep.svg
build/benchmark/chat_cached_70_goodput_percent.svg
build/benchmark/chat_cached_80_sweep.svg
build/benchmark/chat_cached_80_goodput_percent.svg
build/benchmark/long_context_sweep.svg
build/benchmark/long_context_goodput_percent.svg
build/benchmark/long_context_cached_sweep.svg
build/benchmark/long_context_cached_goodput_percent.svg
build/benchmark/one_prefill_ablation.csv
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
  tuned_prefill_batch.hpp
src/
  no_batch.cpp
  queue_batch.cpp    FIFO batching、chunked prefill 和 KV 准入
  one_prefill_batch.cpp
                     decode 最多使用 MaxBatch - 1，保留一个 prefill 位置
  tuned_prefill_batch.cpp
                     FIFO prefill、TTFT reject、waiting backpressure 和 pin
tests/
  scenario_tests.cpp
  queue_batch_tests.cpp
bench/
  benchmark.cpp
  results/
    sweep.csv
    poisson_long_tail_sweep.svg
    poisson_long_tail_goodput_percent.svg
    chat_cached_70_sweep.svg
    chat_cached_70_goodput_percent.svg
    chat_cached_80_sweep.svg
    chat_cached_80_goodput_percent.svg
    long_context_sweep.svg
    long_context_goodput_percent.svg
    long_context_cached_sweep.svg
    long_context_cached_goodput_percent.svg
    one_prefill_ablation.csv
```

## Benchmark

使用固定随机种子和以下 workload。Prefix hit 只跳过对应 prompt 前缀的 prefill 计算，不共享物理 KV block。

| workload | 请求数 | Prompt P50/P99 | Output P50/P99 | Target / realized hit | TTFT / ITL SLA |
|---|---:|---:|---:|---:|---:|
| `chat` | 2,000 | 526 / 3,469 | 94 / 1,024 | 0% | 200 / 50 ms |
| `chat_cached_70` | 2,000 | 526 / 3,469 | 94 / 1,024 | 70% / 65.6% | 200 / 50 ms |
| `chat_cached_80` | 2,000 | 526 / 3,469 | 94 / 1,024 | 80% / 75.7% | 200 / 50 ms |
| `long_context` | 500 | 8,183 / 54,110 | 456 / 3,238 | 0% | 3000 / 100 ms |
| `long_context_cached` | 500 | 8,183 / 54,110 | 456 / 3,238 | 80% / 79.8% | 3000 / 100 ms |

系统吞吐与有效吞吐：

`goodput = 同时满足 TTFT 与平均 ITL SLA 的完成请求数 / wall time`。
`goodput_percent = SLA 达标请求数 / 全部到达请求数`，不受 λ 的线性吞吐影响。

Long-context 使用单独的 SLA：`TTFT <= 3000 ms`、平均 `ITL <= 100 ms`。依据是 cold P50 prompt 本身约需 `8183 × 0.15 = 1,227 ms` prefill，当前 QueueBatch 在低负载下 TTFT P50 约 2.7 s，而 ITL P99 约 67 ms。普通 chat 的 200/50 ms 会把长文本 workload 全部压成无效的 0 Goodput。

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
| 12.00 | 0.000 | 1,988,622.0 / 5.4 | 0.018 | 150,328.3 / 46.3 | 7.354 | 193.2 / 35.5 | 36.20% |
| 16.00 | 0.000 | 2,030,348.7 / 5.4 | 0.003 | 192,059.0 / 46.4 | 8.401 | 195.5 / 39.2 | 44.65% |

70% Target Prefix Cache：

| λ | No-batch GP | No-batch TTFT/ITL | Queue GP | Queue TTFT/ITL | OnePrefill GP | OnePrefill TTFT/ITL | Reject |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.191 | 4,903.6 / 5.4 | 0.246 | 175.7 / 6.0 | 0.244 | 144.9 / 6.0 | 1.15% |
| 0.50 | 0.265 | 9,332.5 / 5.4 | 0.492 | 181.5 / 6.7 | 0.488 | 151.9 / 6.6 | 1.15% |
| 1.00 | 0.018 | 74,822.2 / 5.4 | 0.981 | 192.0 / 7.6 | 0.976 | 156.8 / 7.8 | 1.20% |
| 2.00 | 0.003 | 1,013,315.5 / 5.4 | 1.948 | 213.0 / 10.0 | 1.947 | 165.6 / 9.9 | 1.45% |
| 4.00 | 0.000 | 1,510,828.0 / 5.4 | 3.838 | 236.4 / 13.6 | 3.880 | 175.2 / 13.2 | 1.45% |
| 8.00 | 0.000 | 1,761,187.9 / 5.4 | 7.321 | 321.3 / 24.6 | 7.544 | 183.2 / 21.8 | 3.15% |
| 10.00 | 0.000 | 1,811,259.9 / 5.4 | 7.061 | 1,540.6 / 30.0 | 9.187 | 185.6 / 26.2 | 5.05% |
| 12.00 | 0.000 | 1,844,641.2 / 5.4 | 0.920 | 8,445.7 / 27.1 | 10.395 | 190.1 / 26.9 | 9.90% |
| 16.00 | 0.000 | 1,886,367.9 / 5.4 | 0.475 | 47,377.1 / 25.7 | 11.205 | 192.3 / 25.4 | 26.15% |

80% Target Prefix Cache：

| λ | No-batch GP | No-batch TTFT/ITL | Queue GP | Queue TTFT/ITL | OnePrefill GP | OnePrefill TTFT/ITL | Reject |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.192 | 4,893.6 / 5.4 | 0.247 | 118.9 / 5.8 | 0.247 | 118.9 / 5.8 | 0.00% |
| 0.50 | 0.268 | 9,226.9 / 5.4 | 0.494 | 124.4 / 6.1 | 0.494 | 123.3 / 6.1 | 0.00% |
| 1.00 | 0.030 | 66,790.0 / 5.4 | 0.988 | 127.2 / 7.1 | 0.988 | 124.8 / 7.2 | 0.00% |
| 2.00 | 0.003 | 991,312.3 / 5.4 | 1.975 | 145.9 / 8.2 | 1.975 | 142.7 / 8.6 | 0.00% |
| 4.00 | 0.000 | 1,488,690.4 / 5.4 | 3.934 | 153.2 / 10.9 | 3.934 | 146.3 / 11.0 | 0.10% |
| 8.00 | 0.000 | 1,739,050.3 / 5.4 | 7.725 | 193.7 / 17.7 | 7.744 | 161.9 / 17.4 | 0.65% |
| 10.00 | 0.000 | 1,789,122.3 / 5.4 | 9.329 | 324.7 / 19.8 | 9.562 | 174.3 / 19.6 | 1.25% |
| 12.00 | 0.000 | 1,822,503.6 / 5.4 | 8.019 | 1,646.5 / 21.1 | 10.927 | 187.1 / 21.3 | 5.35% |
| 16.00 | 0.000 | 1,864,230.3 / 5.4 | 1.041 | 26,048.4 / 18.8 | 12.305 | 191.6 / 20.7 | 19.00% |

### Long Context

Prompt P50/P99 为 8,183/54,110，Output P50/P99 为 456/3,238。`long_context_cached` 的目标缓存率是 80%，实际约为 79.8%。本节使用独立的 `LONG_CONTEXT_CFG`：TTFT 3000 ms、ITL 100 ms。

| Workload | λ | No-batch GP | No-batch TTFT/ITL | Queue GP | Queue TTFT/ITL | OnePrefill GP | OnePrefill TTFT/ITL | Reject |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold | 0.25 | 0.001 | 922,032.9 / 10.5 | 0.125 | 20,393.7 / 60.9 | 0.180 | 3,075.5 / 25.8 | 21.60% |
| cold | 0.50 | 0.000 | 1,966,620.8 / 10.5 | 0.019 | 323,903.6 / 66.9 | 0.323 | 3,157.8 / 47.4 | 27.40% |
| cold | 1.00 | 0.000 | 2,494,854.0 / 10.5 | 0.001 | 828,734.4 / 67.0 | 0.418 | 3,659.7 / 54.6 | 44.60% |
| cold | 2.00 | 0.000 | 2,759,436.3 / 10.5 | 0.001 | 1,092,621.7 / 67.0 | 0.335 | 4,006.0 / 62.6 | 68.00% |
| cold | 4.00 | 0.000 | 2,891,727.5 / 10.5 | 0.001 | 1,224,700.0 / 66.9 | 0.186 | 4,151.5 / 65.2 | 83.40% |
| cached | 0.25 | 0.008 | 313,546.4 / 10.5 | 0.234 | 2,185.0 / 21.3 | 0.234 | 2,178.1 / 21.4 | 0.00% |
| cached | 0.50 | 0.003 | 1,298,077.8 / 10.5 | 0.463 | 2,591.7 / 38.6 | 0.463 | 2,574.4 / 37.5 | 0.20% |
| cached | 1.00 | 0.002 | 1,822,566.0 / 10.5 | 0.185 | 112,391.2 / 65.5 | 0.713 | 3,426.6 / 58.8 | 14.80% |
| cached | 2.00 | 0.001 | 2,087,148.3 / 10.5 | 0.075 | 359,434.2 / 65.6 | 0.623 | 3,672.9 / 58.3 | 50.60% |
| cached | 4.00 | 0.001 | 2,219,439.5 / 10.5 | 0.029 | 489,367.5 / 65.4 | 0.404 | 3,977.8 / 65.0 | 75.00% |

![Chat SLA Goodput](bench/results/poisson_long_tail_sweep.svg)

![Chat SLA Goodput Percentage](bench/results/poisson_long_tail_goodput_percent.svg)

![Long-context SLA Goodput](bench/results/long_context_sweep.svg)

![Long-context SLA Goodput Percentage](bench/results/long_context_goodput_percent.svg)

![Cached Long-context SLA Goodput](bench/results/long_context_cached_sweep.svg)

![Cached Long-context SLA Goodput Percentage](bench/results/long_context_cached_goodput_percent.svg)

## 结果总结

- No-batch 的 ITL 始终较低，但无法维持并发负载下的 TTFT。
- QueueBatch 提高了吞吐，但过载后 TTFT 尾部迅速恶化。
- OnePrefill 使用 slack 排序、逐 prompt 连续 prefill 和 waiting backpressure，将失败主要转化为 reject。
- 70% 缓存、λ=12 时，OnePrefill 的 Goodput 为 10.395 req/s，TTFT/ITL P99 为 190.1/26.9 ms。
- 80% 缓存、λ=12 时，OnePrefill 的 Goodput 为 10.927 req/s，TTFT/ITL P99 为 187.1/21.3 ms。
- 消融后单独实现的 TunedPrefill 在相同场景达到 11.036 req/s，Goodput 百分比从 94.60% 提升到 95.55%。
- 独立 long-context SLA 下，cold long-context、λ=0.25 时 OnePrefill Goodput 达到 0.180 req/s；高负载时仍因队列增长而下降。
- cached long-context、λ=1 时 OnePrefill Goodput 为 0.713 req/s，TTFT/ITL P99 为 3,426.6/58.8 ms，拒绝率为 14.80%。
- cached long-context、λ=4 时 OnePrefill Goodput 为 0.404 req/s，拒绝率为 75.00%；高负载主要通过拒绝保护已接受请求的 SLA。

完整指标、拒绝数、KV 峰值和 DecodeWait 见 [sweep.csv](bench/results/sweep.csv)。

### 策略消融

消融使用相同随机种子的前 500 个高负载请求，比较各策略对 GoodputPercent 的影响：

| Variant | 70% λ=10 | 70% λ=12 | 80% λ=10 | 80% λ=12 |
|---|---:|---:|---:|---:|
| `full_256` | 93.80% | 87.00% | 98.60% | 93.80% |
| `full_512` | 94.40% | 88.00% | 98.40% | 93.60% |
| `full_1024` | 94.60% | 88.40% | 98.60% | 93.40% |
| 去掉 reserved slot | 93.80% | 87.00% | 98.60% | 93.80% |
| 去掉 waiting backpressure | 91.80% | 85.20% | 98.80% | 93.40% |
| 去掉 slack priority | **95.00%** | **89.60%** | **99.20%** | **94.00%** |
| 去掉 length penalty | 93.80% | 86.80% | 98.40% | 93.00% |
| 去掉 TTFT reject | 65.20% | 31.80% | 95.20% | 67.00% |
| 去掉 prefill pin | 93.40% | 86.80% | 98.60% | 93.40% |

结论：

- `TTFT reject` 是最关键的策略。关闭后 GoodputPercent 在 70%、λ=12 时从 87.00% 掉到 31.80%。
- `waiting backpressure` 主要保护重载尾部。关闭后 70%、λ=12 的 ITL P99 从 32.7 ms 增至 308.9 ms，SLA 从 100% 降至 91.22%。
- 固定 `reserved slot` 在 `MaxWaitingRequests=0` 下与完整策略完全相同，没有测出收益；waiting 满时使用完整 decode batch 的修复已经覆盖了主要问题。
- slack priority 和 length penalty 没有表现出正收益，FIFO 甚至略好，说明当前 workload 下精确排序不是主要瓶颈。
- prefill pin 有很小的正收益；关闭后四个场景的 GoodputPercent 下降约 0.2 到 0.6 个百分点。
- 512/1024 prefill token 对 70% 命中略有提升，但在 80% 命中下会降低 SLA，因此暂不替代默认 256。

完整消融指标见 [one_prefill_ablation.csv](bench/results/one_prefill_ablation.csv)。

### TunedPrefill

`TunedPrefill` 是消融后单独实现的稳定版本：

- FIFO 选择下一个 prefill 请求；
- TTFT 不可行直接 reject；
- `MaxWaitingRequests` backpressure；
- 选中后持续 prefill 到完成；
- waiting 满时使用完整 decode batch；
- 不使用 slack priority 和长度惩罚。

与 OnePrefill 相比：

| Workload | λ | OnePrefill GP / GP% | Tuned GP / GP% | OnePrefill TTFT/ITL P99 | Tuned TTFT/ITL P99 |
|---|---:|---:|---:|---:|---:|
| 70% cached | 8 | 7.544 / 96.85% | 7.595 / 97.50% | 183.2 / 21.8 | 183.1 / 23.1 |
| 70% cached | 10 | 9.187 / 94.95% | 9.284 / 95.95% | 185.6 / 26.2 | 185.4 / 26.3 |
| 70% cached | 12 | 10.395 / 90.10% | 10.496 / 91.00% | 190.1 / 26.9 | 189.3 / 26.1 |
| 70% cached | 16 | 11.205 / 73.85% | 11.823 / 77.80% | 192.3 / 25.4 | 192.0 / 26.3 |
| 80% cached | 10 | 9.562 / 98.75% | 9.596 / 99.10% | 174.3 / 19.6 | 168.1 / 19.8 |
| 80% cached | 12 | 10.927 / 94.60% | 11.036 / 95.55% | 187.1 / 21.3 | 182.5 / 21.5 |
| 80% cached | 16 | 12.305 / 80.95% | 12.661 / 82.75% | 191.6 / 20.7 | 191.0 / 22.3 |
| cold long | 1 | 0.418 / 46.80% | 0.461 / 51.60% | 3,659.7 / 54.6 | 3,642.4 / 55.2 |
| cold long | 4 | 0.186 / 6.20% | 0.526 / 17.40% | 4,151.5 / 65.2 | 3,387.0 / 58.4 |
| cached long | 1 | 0.713 / 81.40% | 0.733 / 83.60% | 3,426.6 / 58.8 | 3,407.9 / 58.8 |
| cached long | 2 | 0.623 / 38.80% | 0.749 / 46.20% | 3,672.9 / 58.3 | 3,714.4 / 59.0 |
| cached long | 4 | 0.404 / 14.60% | 0.669 / 23.80% | 3,977.8 / 65.0 | 3,510.3 / 50.7 |

Goodput、TTFT 和 ITL 的四调度器对比已经合并进全部 Goodput 图和 Goodput 百分比图。

### 为什么 slack 没有明显作用

当前所有请求使用相同的 TTFT SLA，因此基础 deadline 基本就是 `Arrival + TTFT`。当 prefill 成本接近时，slack 排序会退化为到达时间排序。

长度惩罚 `0.01 ms/token` 相对于 `0.15 ms/token` 的 prefill 成本只有约 6.7%，通常只能改变非常接近的候选顺序。更关键的是，waiting backpressure 生效后，每次通常只有一个候选 prefill，选中后又会 pin 到完成，因此优先级决策的机会很少。

长 prompt 的阻塞作用已经被实际 prefill 时长和 TTFT reject 直接反映，额外静态排序很难再带来收益。benchmark 中 FIFO 甚至略好，说明当前瓶颈是准入和 decode backpressure，而不是候选顺序。
