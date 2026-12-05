#include "include/no_batch.hpp"
#include "include/block.hpp"

#include <algorithm>
#include <stdexcept>

Result Nobatch::run(std::vector<Request> &reqs, Config Cfg){
    if(Cfg.MaxBatch <= 0 || Cfg.KvBlockSize == 0 ||
        Cfg.MaxPrefillTokensPerStep == 0) {
        throw std::invalid_argument("invalid scheduler config");
    }

    BlockManager::init(Cfg.KvBlockSize, Cfg.KvBlockCapacity);
    Steps.clear();
    std::stable_sort(reqs.begin(), reqs.end(),
        [&](const Request &x, const Request &y) {return x.Arrival < y.Arrival; });

    double now = 0;
    for(Request &x: reqs) {
        if (x.MaxToken <= 0) {
            x.Finish = x.FirstToken = x.Arrival;
            x.Stat = ReqStat::Finished;
            continue;
        }

        if(x.Arrival > now) now = x.Arrival;
        if(x.CachedPrefixTokens > x.PromptLen) {
            x.Stat = ReqStat::Rejected;
            continue;
        }
        std::uint32_t sum = x.PromptLen + x.MaxToken;
        if(x.blocks.CalcBlocks(sum) > Cfg.KvBlockCapacity) {
            x.Stat = ReqStat::Rejected;
            continue;
        }

        // prefill
        x.Prefilled = x.CachedPrefixTokens;
        x.blocks.append(x.CachedPrefixTokens);
        while(x.Prefilled < x.PromptLen) {
            std::uint32_t r = std::min(x.PromptLen - x.Prefilled, Cfg.MaxPrefillTokensPerStep);
            x.Prefilled += r;
            double T = r * Cfg.PrefillTime;
            now += T;
            x.blocks.append(r);
            Steps.push_back({0, 1, T, r, 0, x.blocks.sumblocks, T, 0, 0,
                x.blocks.sumblocks});
        }

        // decode
        x.FirstToken = now;
        x.Generated = 1;
        x.Stat = ReqStat::Decoding;
        x.DecodeStart = now;
        while(x.Generated < x.MaxToken) {
            x.Generated++;
            std::uint32_t numkv = x.blocks.NumBlock();
            double T = numkv * (Cfg.KvLoadTime + Cfg.KvComputeTime);

            now += Cfg.BaseTime + T;
            x.blocks.append();
            Steps.push_back({1, 1, Cfg.BaseTime + T, 0, numkv, x.blocks.sumblocks, 0,
                numkv * Cfg.KvLoadTime, numkv * Cfg.KvComputeTime,
                x.blocks.sumblocks});
        }
        x.Stat = ReqStat::Finished;
        x.Finish = now;
        x.blocks.release();
    }

    return CalcResult(reqs, now, Steps, Cfg);
}
