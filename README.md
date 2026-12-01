# LLM Scheduler

这是一个用于比较 LLM 请求调度策略的离散事件模拟器。当前实现了两种策略：

- `Nobatch`：请求按到达时间串行执行 prefill 和 decode。
- `QueueBatch`：等待请求按优先级和到达顺序出队；prefill 串行执行，decode 阶段最多同时处理 `MaxBatch` 个请求。

项目只模拟调度时间和吞吐，不执行真实模型推理。

## 调度模型

模拟中的 `Arrival`、`FirstToken`、`Finish`、`StepRes::Times` 以及所有 `Config` 时间参数统一使用毫秒。

一次请求的过程如下：

1. 请求在 `Arrival` 时刻进入系统。
2. prefill 耗时为 `PromptLen * PrefillTime`，同时产生第一个 token。
3. no-batch 的每个 decode token 耗时 `BaseTime + SeqTime`。
4. Queue-batch 的每个 decode step 同时为 batch 内每条序列生成一个 token，耗时 `BaseTime + active_batch_size * SeqTime`。
5. 生成 `MaxToken` 个 token 后记录 `Finish`。

两种策略启用 `SeqTime` 后的 decode step 时间如下：

| 策略 | active batch size | decode step 耗时 | 每个 step 生成的 token |
|---|---:|---:|---:|
| No-batch | 1 | `BaseTime + SeqTime` | 1 |
| Queue-batch | `N` | `BaseTime + N * SeqTime` | `N` |

因此，`SeqTime` 不是只做配置展示，而是已经参与两种策略的时间推进和 benchmark 结果计算。

prefill 会写入 `Result::Steps`，格式为 `{Active=0, Slots=0, Times=prefill_ms}`。decode step 的 `Active` 是实际生成 token 的序列数。

默认配置为：

```cpp
const Config CFG = {32, 5.0, 0.15, 0.02, 200, 50};
```

| 字段 | 值 | 单位 |
|---|---:|---|
| `MaxBatch` | 32 | 请求 |
| `BaseTime` | 5.0 | ms/decode step |
| `SeqTime` | 0.15 | ms/active sequence |
| `PrefillTime` | 0.02 | ms/prompt token |
| `TTFT` SLA | 200 | ms |
| `ITL` SLA | 50 | ms |

例如，满 batch 32 时，一个 Queue-batch decode step 的耗时为 `5.0 + 32 * 0.15 = 9.8 ms`。

## Result 中的 Benchmark 信息

调度器返回的 `Result` 已经包含 benchmark 统计，调用方不需要在测试中重新排序样本或计算百分位。

`Result::benchmark` 包含：

- `PromptTokens`、`OutputTokens`、`TTFT`、`Latency`：每项都有 `Samples`、`Mean`、`P50`、`P90`、`P95`、`P99`、`Max`。
- `ArrivalSpan`：首个到最后一个请求的到达跨度，单位 ms。
- `Throughput`：完成请求数除以 wall time，单位 req/s。
- `SlaPercent`：同时满足 TTFT 和平均 ITL 阈值的请求比例。
- `PrefillTime`、`DecodeTime`、`BusyTime`：由全部 `StepRes::Times` 汇总，单位 ms。
- `PrefillPercent`：prefill 时间占 busy time 的比例。
- `PrefillWallPercent`：prefill 时间占 wall time 的比例。

百分位使用 nearest-rank 方法。TTFT 和 Latency 的原始值均为 ms。

## 构建和测试

要求支持 C++17 的 `g++` 和 `make`。

```bash
make test
make benchmark
```

`make test` 覆盖：

- 手工构造的时间线。
- no-batch 的串行约束。
- 泊松到达和长尾长度分布。
- 空负载、瞬时突发、`UINT32_MAX` prompt、10 万 decode token、零 token 请求。
- Queue-batch 的 FIFO、优先级、`MaxBatch=1` 差分、随机不变量和重复运行确定性。
- `Result` 中的百分位、吞吐、prefill 时间和 prefill 占比。

`make benchmark` 会生成六个 λ 的 workload、汇总 CSV 和 Wall Time 曲线：

```text
build/benchmark/poisson_long_tail_lambda_0.25.csv
build/benchmark/poisson_long_tail_lambda_0.50.csv
build/benchmark/poisson_long_tail_lambda_1.00.csv
build/benchmark/poisson_long_tail_lambda_2.00.csv
build/benchmark/poisson_long_tail_lambda_4.00.csv
build/benchmark/poisson_long_tail_lambda_8.00.csv
build/benchmark/sweep.csv
build/benchmark/poisson_long_tail_sweep.svg
```

仓库中的 [sweep.csv](bench/results/sweep.csv) 和[曲线快照](bench/results/poisson_long_tail_sweep.svg)是本次实测结果。

## Benchmark 场景

所有 λ 使用相同的请求数和随机种子，因此 prompt/output 长度样本以及总 token 数保持一致，只改变泊松到达间隔。

本次 benchmark 全部使用启用 `SeqTime` 的当前实现，配置为 `BaseTime=5.0 ms`、`SeqTime=0.15 ms/sequence`。表中结果不包含旧的 `SeqTime=0` 或仅按固定 `BaseTime` decode 的数据。

| 参数 | 值 |
|---|---:|
| 请求数 | 2,000 |
| 随机种子 | 20261130 |
| 到达过程 | Poisson，λ ∈ {0.25, 0.5, 1, 2, 4, 8} req/s |
| Prompt 长度 | Log-normal，median=512，sigma=0.85 |
| Prompt 范围 | [1, 4096] tokens |
| Output 长度 | Log-normal，median=96，sigma=1.35 |
| Output 范围 | [1, 1024] tokens |
| 优先级 | 全部相同 |
| 总输出 token | 385,932 |
| Prompt P50/P99 | 526 / 3,469 tokens |
| Output P50/P99 | 94 / 1,024 tokens |

## Wall Time 曲线

![Poisson 长尾负载下两种调度器的 Wall Time](bench/results/poisson_long_tail_sweep.svg)

| λ req/s | 到达跨度 s | No-batch Wall s | Queue-batch Wall s | 加速 | No-batch SLA | Queue-batch SLA |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 8,090.849 | 8,096.323 | 8,096.323 | 1.000x | 77.950% | 100.000% |
| 0.50 | 4,045.425 | 4,048.430 | 4,048.430 | 1.000x | 54.650% | 100.000% |
| 1.00 | 2,022.712 | 2,066.140 | 2,024.483 | 1.021x | 3.250% | 100.000% |
| 2.00 | 1,011.356 | 2,010.734 | 1,012.539 | 1.986x | 0.400% | 100.000% |
| 4.00 | 505.678 | 2,007.008 | 508.022 | 3.951x | 0.050% | 100.000% |
| 8.00 | 252.839 | 2,006.854 | 256.733 | 7.817x | 0.050% | 100.000% |

低 λ 时系统受到达间隔限制，单个请求通常能在下一个请求到达前完成，因此两种方法的 wall time 都接近到达跨度，batching 没有可合并的并发工作。

从 λ=1 开始 no-batch 接近服务能力上限；λ=2 时 no-batch 的吞吐被限制在约 0.995 req/s，而 Queue-batch 能跟上约 1.975 req/s 的到达率。λ=4 和 λ=8 时 no-batch 已稳定饱和，Wall Time 不再继续下降，Queue-batch 则分别获得约 3.95x 和 7.82x 加速。

## 延迟和尾部分布

以下时间均为毫秒：

| λ | No-batch TTFT P50/P99 | Queue-batch TTFT P50/P99 | No-batch Latency P50/P99 | Queue-batch Latency P50/P99 |
|---:|---:|---:|---:|---:|
| 0.25 | 14.960 / 4,921.078 | 11.200 / 71.080 | 739.560 / 6,919.214 | 508.280 / 5,366.792 |
| 0.50 | 51.620 / 9,321.151 | 11.700 / 72.948 | 1,331.108 / 10,319.000 | 511.960 / 5,417.238 |
| 1.00 | 18,538.591 / 64,190.514 | 12.466 / 73.723 | 19,514.240 / 65,145.043 | 520.470 / 5,572.179 |
| 2.00 | 481,150.189 / 985,608.140 | 13.110 / 76.658 | 483,842.472 / 987,730.868 | 543.348 / 5,907.323 |
| 4.00 | 733,532.422 / 1,482,910.998 | 13.819 / 78.923 | 737,307.799 / 1,485,089.448 | 601.661 / 6,609.953 |
| 8.00 | 861,495.046 / 1,733,270.914 | 15.372 / 82.132 | 865,532.704 / 1,735,449.364 | 740.673 / 8,313.474 |

Queue-batch 显著改善了 TTFT 尾部，因为等待中的请求可以进入同一个 decode batch。Latency 仍受输出长度长尾影响：接近 1,024 token 的请求会留在 batch 中更久，因此 Latency P99 随 λ 增长而继续上升。

## 一般负载下的详细对比

取 λ=2 req/s 作为中等压力场景：

| 指标 | No-batch | Queue-batch |
|---|---:|---:|
| Wall Time | 2,010.734 s | 1,012.539 s |
| Throughput | 0.995 req/s | 1.975 req/s |
| TTFT Mean | 492,044.987 ms | 17.485 ms |
| TTFT P50 | 481,150.189 ms | 13.110 ms |
| TTFT P95 | 955,828.292 ms | 45.816 ms |
| TTFT P99 | 985,608.140 ms | 76.658 ms |
| Latency Mean | 493,033.611 ms | 1,100.672 ms |
| Latency P50 | 483,842.472 ms | 543.348 ms |
| Latency P95 | 956,005.464 ms | 5,034.257 ms |
| Latency P99 | 987,730.868 ms | 5,907.323 ms |
| SLA 达标率 | 0.400% | 100.000% |
| Decode rounds | 383,932 | 159,829 |
| 平均 active batch | 1.000 | 2.402 |
| 最大 active batch | 1 | 9 |
| Prefill / Busy Time | 1.468% | 3.323% |
| Prefill / Wall Time | 1.465% | 2.909% |

## Prefill 时间占比

六组 workload 的总 prefill 时间都是 29,449.860 ms，因为 prompt 长度样本和数量相同。no-batch 的 decode 时间固定为 1,977,249.800 ms，所以 prefill 占 busy time 的比例固定为 1.468%。

Queue-batch 的 decode 总时间会随着 λ 和实际 batch size 增大而下降，因此 prefill 的占比反而上升：

| λ | Queue-batch Prefill / Busy | Queue-batch Prefill / Wall |
|---:|---:|---:|
| 0.25 | 1.652% | 0.364% |
| 0.50 | 1.844% | 0.727% |
| 1.00 | 2.270% | 1.455% |
| 2.00 | 3.323% | 2.909% |
| 4.00 | 5.887% | 5.797% |
| 8.00 | 11.481% | 11.471% |

这也说明高负载下串行 prefill 会越来越明显地成为剩余瓶颈。当前模型尚未实现 chunked prefill 或 prefill/decode 并行。

## Benchmark 不变量

benchmark 在输出结果前会验证：

- 两种方法完成全部请求，且生成的 token 总数一致。
- 所有 `StepRes::Times` 非负。
- prefill step 的数量等于非零输出请求数。
- decode step 的 token 总数等于 `sum(MaxToken - 1)`。
- 任意 decode step 不超过 `MaxBatch`。
- `Result::benchmark.PrefillTime` 与各 prefill step 的耗时之和一致。
- TTFT 和 Latency 的统计样本数等于已完成请求数。

## 当前简化

- decode 时间随 active batch size 线性增长，但没有模拟 KV cache、显存上限、抢占或 OOM。
- prefill 不分块，执行期间独占时间片。
- SLA 的 ITL 使用请求的平均 token 间隔，不是逐 token ITL P99。
- 同优先级且 `Arrival` 完全相同时仍缺少唯一序号作为最终 FIFO tie-breaker。
- 输入参数校验、真实模型测量和 GPU 利用率尚未纳入。

## 代码结构

```text
include/
  types.hpp          Request、Config 和状态定义
  results.hpp        Result、BenchmarkStats 和百分位计算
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
  results/
    sweep.csv
    poisson_long_tail_sweep.svg
```
