#pragma once
#include <cstdint>
#include <vector>

#include "block.hpp"

// reject: need block > capacity
// 只考虑 kv cache 全部存在内存，可以直接用

enum class ReqStat : std::uint8_t {
    Waiting = 0, Decoding = 1, Finished = 2, Rejected = 3,
};

struct Request {
    std::uint64_t id;
    std::uint32_t PromptLen;
    std::uint32_t MaxToken; // total output tokens, including the prefill token
    std::uint32_t Generated {0};
    std::uint32_t Prefilled {0};
    double Arrival;
    double FirstToken;
    double Finish;
    ReqStat Stat {ReqStat::Waiting};
    BlockManager blocks;
};

struct Config {
    std::int32_t MaxBatch;
    double BaseTime; // milliseconds per decode step (model loading)
    double PrefillTime; // milliseconds per prompt token (linear time)
    double TTFT; // TTFT SLA in milliseconds
    double ITL; // average inter-token latency SLA in milliseconds

    std::uint32_t KvBlockSize {0}; // tokens per KV block;
    std::uint32_t KvBlockCapacity {0}; // resident blocks
    std::uint32_t MaxPrefillTokensPerStep {0};
    double KvLoadTime {0}; // milliseconds to stream one block (decode)
    double KvComputeTime {0}; // milliseconds of attention work per block (decode)
    // decode m tokens time : BaseTime + sum num_kvcache * (KvLoadTime + KvComputeTime)
    // prefill m tokens time : m * PrefillTime
};

// Approximation for Llama-3.1-8B, BF16 KV cache, 64-token blocks on A100
// 80GB. See docs/algorithm.md for parameter and implementation details.
const Config CFG = {
    32, 5.0, 0.15, 200, 50,
    64, 6144, 1024, 0.0055, 0.0010,
};
