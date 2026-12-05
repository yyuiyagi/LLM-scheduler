#include "include/one_prefill_batch.hpp"
#include "include/block.hpp"

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>

namespace {

double EstimatePrefillTime(const Request &request, const Config &cfg) {
    const std::uint32_t uncached =
        request.PromptLen - request.CachedPrefixTokens;
    const std::uint32_t chunks = uncached / cfg.MaxPrefillTokensPerStep +
        (uncached % cfg.MaxPrefillTokensPerStep != 0);
    return uncached * cfg.PrefillTime + chunks * cfg.BaseTime;
}

double PrefillSlack(const Request &request, double now, const Config &cfg,
    bool useLengthPenalty) {
    const std::uint32_t uncached =
        request.PromptLen - request.CachedPrefixTokens;
    const double deadline = request.Arrival + cfg.TTFT;
    // Larger slack means lower priority. The length term discounts long prompts.
    const double penalty = useLengthPenalty ?
        cfg.PrefillLengthPenalty * uncached : 0.0;
    return deadline - (now + EstimatePrefillTime(request, cfg)) + penalty;
}

bool CanMeetTTFT(const Request &request, double now, const Config &cfg) {
    return now + EstimatePrefillTime(request, cfg) + cfg.TTFTSafetyMargin <=
        request.Arrival + cfg.TTFT;
}

} // namespace

OnePrefill::OnePrefill(OnePrefillOptions options) : Options(options) {}

Result OnePrefill::run(std::vector<Request> &reqs, Config Cfg){
    if(Cfg.MaxBatch <= 0 || Cfg.KvBlockSize == 0 ||
        Cfg.MaxPrefillTokensPerStep == 0 ||
        Cfg.TTFTSafetyMargin < 0 || Cfg.PrefillLengthPenalty < 0) {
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
    std::vector<Request*> decoding, queueing;
    std::queue<Request*> waiting;

    Request* prefilling = nullptr;
    while(i < n || queueing.size() || waiting.size() || decoding.size() ||
        prefilling != nullptr) {
        if((i < n && reqs[i].Arrival <= now) ||
            (i < n && !queueing.size() && !waiting.size() &&
             !decoding.size() && prefilling == nullptr)) {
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
            queueing.push_back(&x);
            continue;
        }

        const bool mayPrefill = prefilling != nullptr ||
            (waiting.size() <= Cfg.MaxWaitingRequests && !queueing.empty());
        const std::uint32_t decodeLimit =
            Options.ReservePrefillSlot && mayPrefill && m > 1 ? m - 1 : m;
        while(waiting.size() && decoding.size() < decodeLimit) {
            Request* x = waiting.front();
            x->DecodeStart = now;
            x->Stat = ReqStat::Decoding;
            decoding.push_back(x);
            waiting.pop();
        }

        if(Options.RejectInfeasibleTTFT) {
            erase_if(queueing, [&](Request *request) {
                if(request->PrefillAdmitted ||
                    CanMeetTTFT(*request, now, Cfg)) {
                    return false;
                }
                request->Stat = ReqStat::Rejected;
                return true;
            });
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
                x->PrefillAdmitted = false;
            }
        }
        erase_if(decoding,[](Request *a){ return a->Generated == a->MaxToken; });

        double KvLoadTime = Skvblocks * Cfg.KvLoadTime;
        double KvComputeTime = Skvblocks * Cfg.KvComputeTime;

        std::uint32_t Used = Active, Sprefill = 0;
        while(Used < m && Sprefill < Cfg.MaxPrefillTokensPerStep) {
            if(prefilling == nullptr) {
                if(waiting.size() > Cfg.MaxWaitingRequests) break;

                Request *selected = nullptr;
                double selectedSlack =
                    std::numeric_limits<double>::infinity();
                for(Request *request : queueing) {
                    const std::uint32_t required = BlockManager::CalcBlocks(
                        request->PromptLen + request->MaxToken);
                    if(!request->PrefillAdmitted &&
                        required + SumBlocks > Cfg.KvBlockCapacity) {
                        continue;
                    }

                    const double slack = Options.UseSlackPriority ?
                        PrefillSlack(*request, now, Cfg,
                            Options.UseLengthPenalty) : 0.0;
                    if(selected == nullptr ||
                        (Options.UseSlackPriority && slack < selectedSlack)) {
                        selected = request;
                        selectedSlack = slack;
                    }
                }
                if(selected == nullptr) break;

                prefilling = selected;
                erase_if(queueing,
                    [selected](Request *request) { return request == selected; });
                if(!selected->PrefillAdmitted) {
                    selected->Prefilled = selected->CachedPrefixTokens;
                    selected->blocks.append(selected->CachedPrefixTokens);
                    SumBlocks += BlockManager::CalcBlocks(
                        selected->PromptLen + selected->MaxToken);
                    selected->PrefillAdmitted = true;
                }
            }

            Request *request = prefilling;
            const std::uint32_t tokens = std::min(
                Cfg.MaxPrefillTokensPerStep - Sprefill,
                request->PromptLen - request->Prefilled);
            request->Prefilled += tokens;
            request->blocks.append(tokens);
            Sprefill += tokens;
            Used++;

            if(request->Prefilled == request->PromptLen) {
                if(tokens == 0) {
                    request->FirstToken = now;
                }
                else {
                    Nowptr.push_back(&request->FirstToken);
                }
                request->Generated = 1;
                if(request->MaxToken == 1) {
                    request->Stat = ReqStat::Finished;
                    if(tokens == 0) {
                        request->Finish = now;
                    }
                    else {
                        Nowptr.push_back(&request->Finish);
                    }
                    SumBlocks -= BlockManager::CalcBlocks(
                        request->PromptLen + request->MaxToken);
                    request->blocks.release();
                    request->PrefillAdmitted = false;
                }
                else {
                    request->Stat = ReqStat::Waiting;
                    waiting.push(request);
                }
                prefilling = nullptr;
            }
            else if(!Options.PinSelectedPrefill) {
                queueing.push_back(request);
                prefilling = nullptr;
                break;
            }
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
