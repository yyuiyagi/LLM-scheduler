#include "include/queue_batch.hpp"
#include "include/block.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>

Result QueueBatch::run(std::vector<Request> &reqs, Config Cfg){
    if(Cfg.MaxBatch <= 0 || Cfg.KvBlockSize == 0 ||
        Cfg.MaxPrefillTokensPerStep == 0) {
        throw std::invalid_argument("invalid scheduler config");
    }

    BlockManager::init(Cfg.KvBlockSize, Cfg.KvBlockCapacity);
    Steps.clear();
    std::stable_sort(reqs.begin(), reqs.end(),
        [&](const Request &x, const Request &y) {return x.Arrival < y.Arrival; });

    double now = 0;
    std::uint32_t SumBlocks = 0;
    std::uint32_t n = reqs.size(), i = 0; // [0, i-1] have arrived
    std::uint32_t m = Cfg.MaxBatch;
    std::vector<Request*> decoding;
    std::queue<Request*> queueing, waiting, prefilling;


    while(i < n || queueing.size() || prefilling.size() || waiting.size() || decoding.size()) {
        if((i < n && reqs[i].Arrival <= now) ||
            (!queueing.size() && !prefilling.size() && !waiting.size() && !decoding.size())) {
            // i -> queueing
            Request &x = reqs[i++];

            now = std::max(now, x.Arrival);
            if(x.MaxToken <= 0) {
                x.FirstToken = x.Finish = x.Arrival;
                x.Stat = ReqStat::Finished;
                continue;
            }

            if(x.CachedPrefixTokens > x.PromptLen) {
                x.Stat = ReqStat::Rejected;
                continue;
            }
            std::uint32_t stokens = x.PromptLen + x.MaxToken;
            if(BlockManager::CalcBlocks(stokens) > Cfg.KvBlockCapacity) {
                x.Stat = ReqStat::Rejected;
                continue;
            }

            x.Stat = ReqStat::Waiting;
            queueing.push(&x);
            continue;
        }

        while(waiting.size() && decoding.size() < m) {
            Request* x = waiting.front();
            x->DecodeStart = now;
            x->Stat = ReqStat::Decoding;
            decoding.push_back(x);
            waiting.pop();
        }

        while(queueing.size() && prefilling.size() < m) {
            Request* x = queueing.front();
            std::uint32_t need =
                BlockManager::CalcBlocks(x->PromptLen + x->MaxToken);

            if(need + SumBlocks <= Cfg.KvBlockCapacity) {
                x->Prefilled = x->CachedPrefixTokens;
                x->blocks.append(x->CachedPrefixTokens);
                prefilling.push(x);
                queueing.pop();
                SumBlocks += need;
            }
            else break;
        }

        std::vector<double*> Nowptr;
        std::uint32_t Active = decoding.size(), Skvblocks = 0;
        for(Request* x : decoding) {
            Skvblocks += x->blocks.NumBlock();
            x -> Generated++;
            x -> blocks.append();
            if(x -> Generated == x -> MaxToken) {
                Nowptr.push_back(&(x->Finish));
                x->Stat = ReqStat::Finished;
                SumBlocks -= BlockManager::CalcBlocks(
                    x->PromptLen + x->MaxToken);
                x->blocks.release();
            }
        }
        erase_if(decoding,[](Request *a){ return a->Generated == a->MaxToken; });

        double KvLoadTime = Skvblocks * Cfg.KvLoadTime;
        double KvComputeTime = Skvblocks * Cfg.KvComputeTime;

        uint32_t Used = Active, Sprefill = 0;
        while(Used < m && Sprefill < Cfg.MaxPrefillTokensPerStep) {
            if(!prefilling.size()) break;
            Request* x = prefilling.front();
            if(x->PromptLen == x->Prefilled) { // promptlen == 0
                x->FirstToken = now;
                x->Generated = 1;
                prefilling.pop();
                if(x->MaxToken == 1) {
                    x->Stat = ReqStat::Finished;
                    x->Finish = now;
                    SumBlocks -= BlockManager::CalcBlocks(
                        x->PromptLen + x->MaxToken);
                    x->blocks.release();
                }
                else waiting.push(x);
                continue;
            }
            std::uint32_t t = std::min(Cfg.MaxPrefillTokensPerStep - Sprefill, x->PromptLen - x->Prefilled);
            x->Prefilled += t;
            x->blocks.append(t);
            Sprefill += t;
            Used++;
            if(x->Prefilled == x->PromptLen){
                Nowptr.push_back(&(x->FirstToken));
                x->Generated = 1;
                prefilling.pop();
                if(x->MaxToken == 1) {
                    x->Stat = ReqStat::Finished;
                    Nowptr.push_back(&(x->Finish));
                    SumBlocks -= BlockManager::CalcBlocks(
                        x->PromptLen + x->MaxToken);
                    x->blocks.release();
                }
                else waiting.push(x);
            }
            else break;
        }

        if(Active == 0 && Sprefill == 0) continue;

        double T = KvLoadTime + KvComputeTime + Sprefill * Cfg.PrefillTime;
        if(Active) T += Cfg.BaseTime;
        now += T;
        for(auto it : Nowptr) *it = now;
        Steps.push_back({Active, Used, T, Sprefill, Skvblocks, BlockManager::sumblocks,
            Sprefill * Cfg.PrefillTime, KvLoadTime, KvComputeTime, SumBlocks});
    }

    return CalcResult(reqs, now, Steps, Cfg);
}
