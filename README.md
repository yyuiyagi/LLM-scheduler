# LLM Scheduler

这是一个用于比较 LLM 请求调度策略的离散事件模拟器。仓库当前包含两个实现：

- `Nobatch`：请求按到达时间依次执行，每个请求串行完成 prefill 和 decode。
- `QueueBatch`：等待请求按优先级和到达顺序出队；prefill 串行执行，decode 阶段最多同时处理 `MaxBatch` 个请求。

本项目模拟调度时间和吞吐，不执行真实模型推理。

## 当前调度模型

时间单位为秒。一次请求的模拟过程如下：

1. 请求在 `Arrival` 时刻进入系统。
2. prefill 时间为 `PromptLen * PrefillTime`。
3. prefill 完成后产生第一个 token，记录 `FirstToken`。
4. 每个 decode step 耗时 `BaseTime`。
5. 生成 `MaxToken` 个 token 后记录 `Finish`。

`QueueBatch` 在 decode 阶段每个 step 同时为 batch 内所有请求生成一个 token。当前模型假设 decode step 的时间不随 active batch size 变化，也没有模拟 KV cache、显存容量或请求抢占。

当前实现存在以下简化：

- `SeqTime` 尚未参与计算，decode 只使用 `BaseTime`。
- prefill 不分块，并且独占当前时间片。
- `MaxBatch <= 0`、重复 ID 等输入尚未做参数校验。
- 同优先级且 `Arrival` 完全相同时，`priority_queue` 不保证严格 FIFO；如需该保证，应增加入队序号。
- SLA 使用 TTFT 阈值和平均 token 间隔，不是逐 token ITL 的 P99。

## 构建和运行

要求：支持 C++17 的 `g++` 和 `make`。

```bash
make test
make benchmark
```

`make test` 会运行手工时间线、no-batch 场景、极端数据、QueueBatch 批量语义、FIFO、优先级和随机不变量测试。

`make benchmark` 会生成测试数据并比较两种调度器。生成的数据位于：

```text
build/benchmark/poisson_long_tail.csv
```

## Benchmark 场景

Benchmark 使用固定随机种子，保证每次生成相同的数据。

| 参数 | 值 |
|---|---:|
| 请求数 | 2,000 |
| 随机种子 | 20261130 |
| 到达过程 | Poisson，平均 0.5 req/s |
| Prompt 长度 | Log-normal，median=512，sigma=0.85 |
| Prompt 长度范围 | [1, 4096] |
| 输出长度 | Log-normal，median=96，sigma=1.35 |
| 输出长度范围 | [1, 1024] |
| 优先级 | 全部相同 |
| `MaxBatch` | 16 |
| `BaseTime` | 0.020 s/token |
| `PrefillTime` | 0.001 s/token |
| TTFT SLA | 10 s |
| ITL SLA | 0.1 s/token |

实际生成的数据摘要：

- 到达跨度：4,045.425 s
- 总输出 token：385,932
- Prompt P50/P99：526 / 3,469
- Output P50/P99：94 / 1,024

## 对比结果

以下是当前仓库在 Linux、GCC 11、`-O2` 下运行 `make benchmark` 得到的结果。时间均为模拟时间，不是真实模型延迟。

| 指标 | No-batch | Queue-batch | 对比 |
|---|---:|---:|---:|
| 完成请求 | 2,000 | 2,000 | 相同 |
| Wall Time | 9,160.350 s | 4,051.683 s | **2.261x 加速** |
| Throughput | 0.218 req/s | 0.494 req/s | +126.6% |
| TTFT Mean | 2,543.685 s | 1.162 s | 约 2,189x 更低 |
| TTFT P50 | 2,516.943 s | 0.789 s | 约 3,190x 更低 |
| TTFT P95 | 4,889.877 s | 3.522 s | 约 1,388x 更低 |
| TTFT P99 | 5,052.944 s | 5.491 s | 约 920x 更低 |
| Latency Mean | 2,547.525 s | 7.905 s | 约 322x 更低 |
| Latency P50 | 2,528.084 s | 4.660 s | 约 543x 更低 |
| Latency P95 | 4,890.357 s | 27.980 s | 约 175x 更低 |
| Latency P99 | 5,061.404 s | 39.861 s | 约 127x 更低 |
| SLA 达标率 | 0.850% | 93.200% | +92.350 个百分点 |
| Decode steps | 383,932 | 116,289 | 减少 69.7% |
| 平均 active batch | 1.000 | 3.302 | - |
| 最大 active batch | 1 | 16 | - |

其中：

- `TTFT = FirstToken - Arrival`
- `Latency = Finish - Arrival`
- `Throughput = completed requests / WallTime`
- P50/P95/P99 使用 nearest-rank 百分位

## 结果解读

在这组一般负载下，no-batch 很快进入排队状态：单个请求必须等待前面的请求完整生成，因此 TTFT P50 达到约 2,517 秒。

Queue-batch 将 decode 合并到最多 16 个槽位中，平均 active batch 为 3.302，Wall Time 降低到原来的约 44%，TTFT P50 降到 0.789 秒。由于输出长度具有明显长尾，Queue-batch 的延迟 P99 仍明显高于 P50，但相比 no-batch 仍然低两个数量级以上。

SLA 并非只由 TTFT 决定。一个请求还需要满足平均 token 间隔不超过 `ITL`。Queue-batch 的 decode step 固定为 0.020 秒，因此未满足 SLA 的请求主要来自排队后的 TTFT 尾部。

## 测试覆盖的调度不变式

Benchmark 测试数据生成和调度满足以下条件：

- 两种方法使用完全相同的输入副本和 `Config`。
- 所有请求都必须生成 `MaxToken` 个 token。
- `result.tokens` 必须等于全部请求的 `MaxToken` 总和。
- 任意 decode step 的 active 请求数不能超过 `MaxBatch`。
- 所有 decode step 的 `Active` 总和必须等于 `sum(MaxToken - 1)`。
- 请求必须满足 `Finish >= FirstToken >= Arrival`。

## 代码结构

```text
include/
  types.hpp          Request、Config 和状态定义
  results.hpp        Result、benchmark 统计和百分位计算
  no_batch.hpp
  queue_batch.hpp
src/
  no_batch.cpp
  queue_batch.cpp
tests/
  scenario_tests.cpp
  queue_batch_tests.cpp
bench/
  benchmark.cpp
```
