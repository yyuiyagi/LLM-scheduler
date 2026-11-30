#pragma once
#include <cstdint>

enum class ReqStat : std::uint8_t {
    Waiting = 0, Decoding = 1, Finished = 2,
};

struct Request {
    std::uint64_t id;
    std::uint32_t PromptLen;
    std::uint32_t MaxToken;
    std::uint32_t Generated {0};
    std::int32_t Priority;
    double Arrival;
    double FirstToken;
    double Finish;
    ReqStat Stat {ReqStat::Waiting};
};

struct Config {
    std::int32_t MaxBatch;
    double BaseTime; // read model
    double SeqTime; // per token
    double PrefillTime; // pertoken
    double TTFT; // Time to First Token
    double ITL; // Inter Token latency
};

const Config CFG = {32, 5.0, 0.15, 0.02, 200, 50};