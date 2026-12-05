# 调度算法与实现记录

本文记录当前调度器的数据模型、时间计算、KV block 管理、调度流程和 benchmark 假设。

## 1. 请求语义

每个请求包含：

- `PromptLen`：输入 prompt token 数。
- `MaxToken`：总输出 token 数，包含 prefill 阶段产生的首 token。
- `Generated`：已经产生的输出 token 数。
- `Prefilled`：已经完成 prefill 的 prompt token 数。
- `CachedPrefixTokens`：命中缓存、无需重新计算 KV 的 prompt 前缀 token 数。
- `Arrival`、`FirstToken`、`Finish`：到达、首 token 和完成时间。

因此：

```text
decode step 数 = MaxToken - 1
```

`MaxToken == 0` 的请求直接完成；`MaxToken == 1` 的请求在 prefill 完成后直接完成，不进入 decode。

## 2. 时间模型

所有时间单位为毫秒。

### Prefill

```text
uncached_tokens = PromptLen - CachedPrefixTokens
T_prefill = uncached_tokens * PrefillTime
```

长 prompt 按 `MaxPrefillTokensPerStep` 切分为多个 chunk。一个 step 只推进队列头部的 prefill 请求，直到 chunk 容量或 batch slot 用尽。

`CachedPrefixTokens` 只跳过 prefill 计算。完整 prompt 和 output 的 KV block 仍计入容量，decode 仍扫描完整 KV。这是不考虑多请求共享物理 prefix block 的简化模型。

### Decode

```text
K_s = request.blocks.NumBlock()
T_decode = BaseTime
         + sum(K_s) * (KvLoadTime + KvComputeTime)
```

`KvLoadTime` 表示 KV 数据扫描成本，`KvComputeTime` 表示 attention 计算成本。两者都按 block 数线性增长。

### 混合 step

```text
T_step = prefill_tokens * PrefillTime
       + decode_kv_cost
       + (Active > 0 ? BaseTime : 0)
```

纯 prefill step 不计算 `BaseTime`。

## 3. KV block 管理

`BlockManager` 使用全局静态 free list 分配物理 block ID。每个 `Request` 持有自己的 block 表：

```text
logical block i -> request.blocks[i] -> physical block id
```

主要操作：

- `append(tokens)`：为 prefill chunk 分配所需 block。
- `append()`：为 decode 产生的新 token 分配一个位置。
- `release()`：请求完成时归还全部物理 block。
- `CalcBlocks(tokens)`：计算 token 数对应的 block 数。

请求完成和拒绝时都会释放或归还 block。当前版本不考虑 prefix sharing、swap 或 recompute。

## 4. KV 容量

QueueBatch 在请求进入 prefill 时一次性预留：

```text
CalcBlocks(PromptLen + MaxToken)
```

这样可以避免两条请求分别通过 prompt 准入，但之后都因输出 KV 无法预留而卡住。

如果单个请求的总 block 数超过 `KvBlockCapacity`，请求标记为 `Rejected`。当前版本没有抢占，只等待已有请求完成并释放容量。

## 5. No-batch

请求按到达时间稳定排序，逐条执行：

1. 按 chunk 完成 prefill。
2. prefill 完成时产生首 token。
3. 执行 `MaxToken - 1` 次 decode。
4. 记录完成时间并释放 block。

请求之间不重叠。

## 6. QueueBatch

调度器使用三个 FIFO 队列和一个 decoding 列表：

- `queueing`：已经到达，等待 prefill 准入。
- `prefilling`：已经开始 prefill，但尚未完成。
- `waiting`：prefill 完成，等待 decode 准入。
- `decoding`：当前正在 decode 的请求。

一个 step 的处理顺序：

1. 接纳 `Arrival <= now` 的请求。
2. 按 FIFO 将 waiting 请求放入 decoding，最多 `MaxBatch` 条。
3. 按 FIFO 将 queueing 请求放入 prefilling，前提是总 KV 预留仍能放进容量。
4. 执行当前 decoding 请求的 decode。
5. 使用剩余 batch slot 和 `MaxPrefillTokensPerStep` 推进 prefill。
6. 更新完成时间、释放已结束请求并记录 `StepRes`。

队列头无法准入时停止扫描，保持 FIFO，不跳过队头。

`PromptLen == 0` 的请求直接产生首 token，不生成零成本 prefill step。

## 7. 结果与统计

`Result::benchmark` 包含：

- Prompt、Output、TTFT、平均 ITL 和 Latency 的分布统计。
- Throughput、Goodput、SLA、ArrivalSpan。
- TTFT 达标率和 ITL 达标率。
- Prefill、Decode、Busy 时间及占比。
- KV load、compute 时间、resident 峰值和 reserved 峰值。
- Prefill chunk、decode step、拒绝和抢占计数。

百分位使用 nearest-rank：

```text
rank = ceil(percentile * sample_count)
```

`Goodput` 统计同时满足 TTFT 和平均 ITL SLA 的完成请求速率：

```text
Goodput = goodrequires / WallTime
GoodputPercent = goodrequires / all_requests
```

`StepRes` 同时记录 decode token 数、prefill token 数、KV block 数、resident block 数、reserved block 数和各项成本，允许一个混合 step 同时包含 prefill 与 decode。

benchmark 中的 ITL 百分位是各请求平均 ITL 的跨请求分布，与 Goodput 使用的 SLA 口径一致，不是逐 token ITL 分布。

## 8. 默认参数

当前默认 profile：

| 字段 | 值 |
|---|---:|
| `MaxBatch` | 32 |
| `BaseTime` | 5.0 ms |
| `PrefillTime` | 0.15 ms/token |
| `TTFT` | 200 ms |
| `ITL` | 50 ms |
| `KvBlockSize` | 64 tokens |
| `KvBlockCapacity` | 6144 blocks |
| `MaxPrefillTokensPerStep` | 256 tokens |
| `MaxWaitingRequests` | 0 |
| `KvLoadTime` | 0.0055 ms/block |
| `KvComputeTime` | 0.0010 ms/block |
| `TTFTSafetyMargin` | 10.0 ms |
| `PrefillLengthPenalty` | 0.01 ms/token |

`KvLoadTime` 和 `KvComputeTime` 是根据公开硬件参数推导的 profile，不是真实 kernel 实测值。

Long-context workload 使用独立的 `LONG_CONTEXT_CFG`：

| 字段 | 值 |
|---|---:|
| `TTFT` | 3000 ms |
| `ITL` | 100 ms |

cold P50 prompt 的 prefill 下界约为 `8183 * 0.15 = 1227 ms`；当前 QueueBatch 在低负载下 TTFT P50 约为 2.7 s，ITL P99 约为 67 ms。因此使用 3000/100 ms，让 long-context workload 产生有区分度的结果，而不是被普通 chat 的 200/50 ms 全部截断。

## 9. Benchmark 设计

`chat` workload：

- 2,000 个请求，随机种子 `20261130`。
- Poisson 到达率：0.25、0.5、1、2、4、8、10、12、16 req/s。
- Prompt：log-normal，median 512，sigma 0.85，范围 1..4096。
- Output：log-normal，median 96，sigma 1.35，范围 1..1024。

`chat_cached_70`、`chat_cached_80` workload：

- 请求样本、请求数和到达率与 `chat` 相同。
- 每个请求分别尝试缓存 70%、80% 的 prompt 前缀。
- 缓存长度向下对齐到 64-token block；实际 token 加权命中率约为 65.6%、75.7%。

`long_context` workload：

- 500 个请求，随机种子 `20261203`。
- Poisson 到达率：0.25、0.5、1、2、4 req/s。
- Prompt：log-normal，median 8192，sigma 0.80，范围 2048..65536。
- Output：log-normal，median 512，sigma 0.90，范围 128..4096。

`long_context_cached` workload：

- 请求分布与 `long_context` 相同。
- `PrefixCacheHitRate=0.80`。
- 命中长度按 64-token block 对齐，只减少 effective prefill token。
- 实际 token 加权命中率约为 79.7%。

所有到达率复用相同请求样本，因此只改变并发压力和排队行为。`long_context` 在 λ≥0.5 时 reserved KV 达到 6144 block 上限，用于验证容量准入和排队行为。

benchmark 同时输出绝对 SLA Goodput 和 `GoodputPercent` 曲线。后者使用全部到达请求作为分母，避免不同 λ 的线性吞吐量差异掩盖调度质量。

## 10. 已知简化

- 同一 step 内的成本按线性相加，不建模真实 kernel overlap。
- 不使用真实 GPU、模型或 GPU memory profiling。
- 不建模多请求共享物理 prefix block、block fragmentation、swap/recompute。
- SLA 的 ITL 使用请求平均 token 间隔，而不是逐 token ITL 分布。
- 当前不限制单个 decode step 扫描的 KV block 总数。

## 11. 当前 SLO 观察与调度方向

QueueBatch 在正常 chat workload 下的关键结果：

| Hit | λ | Goodput | SLA | TTFT P50/P99 | ITL P50/P99 |
|---|---:|---:|---:|---:|---:|
| 70% | 4 | 3.838 | 97.50% | 41.6 / 236.4 ms | 6.41 / 13.62 ms |
| 70% | 8 | 7.321 | 94.00% | 56.3 / 321.3 ms | 9.17 / 24.64 ms |
| 70% | 10 | 7.061 | 73.05% | 88.0 / 1540.6 ms | 11.84 / 30.05 ms |
| 70% | 12 | 0.920 | 8.35% | 4094.1 / 8445.7 ms | 13.96 / 27.09 ms |
| 80% | 8 | 7.725 | 99.10% | 36.4 / 193.7 ms | 7.92 / 17.69 ms |
| 80% | 10 | 9.329 | 96.35% | 41.6 / 324.7 ms | 9.26 / 19.85 ms |
| 80% | 12 | 8.019 | 69.55% | 78.2 / 1646.5 ms | 11.26 / 21.07 ms |

这些运行中的 ITL 达标率均为 100%，SLA 损失全部来自 TTFT。70% 命中、λ=8 时，P99 prompt 为 3,469 token；扣除块对齐后的缓存前缀，仍需约 1,101 token 的 cold prefill，即约 165 ms 的纯计算时间，只剩不到 35 ms 给等待和混合 step。因此 FIFO 下的 P99 TTFT 达到 321 ms。80% 命中时同一分位只需约 108 ms prefill，TTFT P99 为 194 ms。

λ 超过系统有效服务能力后，所有请求仍按 FIFO 最终完成，排队时间会持续增长，Goodput 反而下降。此时仅改变同优先级请求的顺序不能恢复 TTFT；需要 SLO-aware 准入、过期请求策略或明确允许拒绝/降级。

下一阶段建议按以下顺序设计：

1. 将目标改为最大化 SLA 达标请求数，而不是最小化 WallTime。
2. prefill 请求按 deadline 或 least-laxity 排序，不严格按 FIFO 将一个长 prompt 连续处理到完成。
3. 用剩余 TTFT slack 决定是否提前 prefill；用当前 decode 平均 ITL 与 SLA 的余量决定可插入的 prefill token 数。
4. 在负载超过有效容量时增加可行性准入，避免不可达 deadline 的请求继续制造无限队列。
5. 正常 chat 先只优化 TTFT。long-context 场景再处理 decode KV 工作量、部分输出 KV 预留和抢占。

### OnePrefill 实验

OnePrefill 将 decode batch 上限设为 `MaxBatch - 1`，尝试为 prefill 保留一个 batch slot。队列中的请求先估计 TTFT 可达性，不可达请求直接标记为 `Rejected`。可达请求使用以下优先级：

```text
slack =
    Arrival + TTFT
    - now
    - estimated_prefill_time
    + 0.01 * uncached_tokens
```

slack 越小优先级越高；长度项会降低长 prompt 的优先级。选中一个请求后，调度器持续处理它直到 prefill 完成，避免多个长 prompt 每步轮换而都错过 deadline。

OnePrefill 仅在 `waiting.size() <= MaxWaitingRequests` 时选择新的 prefill 请求，用于限制尚未获得 decode slot 的首 token 积压。
如果 waiting 超过阈值且当前没有活跃 prefill，本 step 不再预留 decode slot，直接使用完整 `MaxBatch`。

当前结果：

- 70% 命中、λ=12 时，QueueBatch Goodput 为 0.920，OnePrefill 为 10.283；TTFT P99 从 8,445.7 ms 降至 189.7 ms。
- 80% 命中、λ=12 时，QueueBatch Goodput 为 8.019，OnePrefill 为 10.914；综合 SLA 从 69.55% 升至 99.95%。
- `MaxWaitingRequests=0` 时，70% 命中、λ=12 的 ITL P99 为 28.1 ms，但拒绝率为 10.70%。
- 使用独立 long-context 配置后，cold long-text 不再全部被 reject；λ=0.25 时 OnePrefill Goodput 为 0.180 req/s，拒绝率为 21.60%。
- cached long-context、λ=1 时 OnePrefill Goodput 为 0.734 req/s，TTFT/ITL P99 为 3331.4/60.4 ms，拒绝率为 12.80%。

TTFT 估计未包含当前 decode 的 KV 时间，也没有在请求已经 prefill 后重新检查是否过期。这两个地方仍可能导致误拒绝，或产生无法满足 ITL 的请求。

benchmark 图展示的是 SLA Goodput，而不是 wall time。OnePrefill 会 reject 请求，直接比较完成全部请求的 QueueBatch wall time 会误导。

### ITL 瓶颈

未启用 backpressure 时，OnePrefill 最大的问题不是首 token 来不及，而是 prefill 产生首 token 的速度可能超过 `MaxBatch - 1` 个 decode 槽的释放速度。prefill 完成的请求进入 `waiting`，但仍然占用完整 KV 预留；只有正在 decode 的请求完成时，槽位才会释放。

以下比例中，`rejected` 没有产生首 token，因此不参与 ITL 分母。`all TTFT miss` 假设所有 rejected 都对应一次 TTFT miss：

| Hit | λ | Rejected | Accepted TTFT fail | Accepted ITL fail | Accepted both fail | All TTFT miss |
|---|---:|---:|---:|---:|---:|---:|
| 70% | 8 | 3.15% | 0.00% | 0.00% | 0.00% | 3.15% |
| 70% | 10 | 4.95% | 0.00% | 0.05% | 0.05% | 4.95% |
| 70% | 12 | 10.70% | 0.06% | 0.11% | 0.17% | 10.75% |
| 70% | 16 | 27.30% | 0.07% | 0.34% | 0.41% | 27.35% |
| 80% | 8 | 0.65% | 0.00% | 0.00% | 0.00% | 0.65% |
| 80% | 10 | 1.40% | 0.05% | 0.05% | 0.10% | 1.45% |
| 80% | 12 | 5.40% | 0.00% | 0.05% | 0.05% | 5.40% |
| 80% | 16 | 20.90% | 0.00% | 0.19% | 0.19% | 20.90% |

未启用 backpressure 时，70% 命中、λ=12 的 ITL P99 为 2,800.6 ms；`MaxWaitingRequests=0` 后降至 28.1 ms。80% 命中、λ=16 时则从 26,238.8 ms 降至 27.9 ms。该策略主要把 ITL 失败转换成了拒绝，而不是凭空增加容量。

建议按以下顺序控制 ITL：

1. 已记录 `DecodeStart`，benchmark 输出 `DecodeWait = DecodeStart - FirstToken` 分布。
2. 已加入 `MaxWaitingRequests` backpressure；OnePrefill 仅在 `waiting.size() <= MaxWaitingRequests` 时选择新的 prefill。
3. 对请求做 TTFT 和 ITL 联合准入，预测 decode 槽等待后仍满足 `ITL * (MaxToken - 1)` 才接受。
4. 最后一个 prefill chunk 可以作为 commit point：decode 槽不足时暂不完成 prefill，避免先返回首 token、再等待很久。
5. 用 ITL slack 限制每步新增的 prefill token 数；固定 256 token 最多会给该 step 增加 `38.4 ms`。
6. 过载时不要把已经无法满足 ITL 的请求继续作为 SLO 请求服务；应降级、抢占或拒绝，否则它们会长期占用 KV 和 decode slot。

### 策略消融

消融使用 70%/80% cached chat 在 λ=10/12 的前 500 个同种子请求：

| Variant | 70/10 | 70/12 | 80/10 | 80/12 |
|---|---:|---:|---:|---:|
| full 256 | 93.80% | 87.00% | 98.60% | 93.80% |
| full 512 | 94.40% | 88.00% | 98.40% | 93.60% |
| full 1024 | 94.60% | 88.40% | 98.60% | 93.40% |
| no reserved slot | 93.80% | 87.00% | 98.60% | 93.80% |
| no waiting backpressure | 91.80% | 85.20% | 98.80% | 93.40% |
| no slack priority | 95.00% | 89.60% | 99.20% | 94.00% |
| no length penalty | 93.80% | 86.80% | 98.40% | 93.00% |
| no TTFT reject | 65.20% | 31.80% | 95.20% | 67.00% |
| no prefill pin | 93.40% | 86.80% | 98.60% | 93.40% |

表中数值为 GoodputPercent。TTFT reject 和 waiting backpressure 是主要收益来源；固定 reserved slot 在当前 `MaxWaitingRequests=0` 下无差异；slack priority 与 length penalty 没有测出正收益；prefill pin 有很小正收益。512/1024 token 的单步 prefill 只在高 cache-hit 的一部分场景有效，并会增加 ITL 风险，暂时保留 256。

### TunedPrefill

`TunedPrefill` 将消融结果固化为独立实现：FIFO prefill、TTFT 可行性拒绝、waiting backpressure、选中后 pin，并在 waiting 已满时使用完整 decode batch。它不包含 slack priority、长度惩罚或运行时策略开关。

slack 在当前 workload 中收益很小，原因是全部请求具有相同 TTFT，基础 deadline 的顺序基本等于到达顺序；实际 prefill 时间已经反映 prompt 长度，`0.01 ms/token` 的额外惩罚只占 `0.15 ms/token` prefill 成本的约 6.7%。在 waiting backpressure 和 prefill pin 生效后，真正需要改变顺序的场景已经很少，瓶颈转为准入和 decode 槽反馈。

## 参考资料

- [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180)
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310)
- [vLLM CacheConfig](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py)
- [vLLM SchedulerConfig](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py)
- [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/)
