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
    std::uint32_t CachedPrefixTokens {0}; // cached prompt prefix skipped by prefill
    double Arrival;
    double FirstToken;
    double DecodeStart;
    double Finish;
    ReqStat Stat {ReqStat::Waiting};
    BlockManager blocks;
    bool PrefillAdmitted {false};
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
    std::uint32_t MaxWaitingRequests {0};
    double KvLoadTime {0}; // milliseconds to stream one block (decode)
    double KvComputeTime {0}; // milliseconds of attention work per block (decode)
    double TTFTSafetyMargin {10.0}; // admission-estimate safety margin, ms
    double PrefillLengthPenalty {0.01}; // slack penalty per uncached token, ms
    // decode m tokens time : BaseTime + sum num_kvcache * (KvLoadTime + KvComputeTime)
    // prefill m tokens time : m * PrefillTime
};

// Approximation for Llama-3.1-8B, BF16 KV cache, 64-token blocks on A100
// 80GB.
const Config CFG = {
    32, 5.0, 0.15, 200, 50,
    64, 6144, 256, 0, 0.0055, 0.0010, 10.0, 0.01,
};

// Long prompts have an unavoidable prefill cost. Use a separate SLA profile:
// the cold P50 prompt alone takes about 1.23 s to prefill, while long-context
// batching currently shows ITL P99 around 67 ms.
const Config LONG_CONTEXT_CFG = {
    32, 5.0, 0.15, 3000, 100,
    64, 6144, 256, 0, 0.0055, 0.0010, 10.0, 0.01,
};
