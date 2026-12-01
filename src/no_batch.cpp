#include "include/no_batch.hpp"
#include <algorithm>

Result Nobatch::run(std::vector<Request> &reqs, Config Cfg){
    Steps.clear();
    std::stable_sort(reqs.begin(), reqs.end(),
        [&](const Request &x, const Request &y) {return x.Arrival < y.Arrival; });

    double now = 0;
    for(Request &x : reqs) {
        if(x.MaxToken == 0) {
            x.FirstToken = x.Arrival;
            x.Finish = x.Arrival;
            x.Stat = ReqStat::Finished;
            continue;
        }
        if(x.Arrival > now) now = x.Arrival;
        now += x.PromptLen * Cfg.PrefillTime; // prefill generate first token
        Steps.push_back({0, 0, x.PromptLen * Cfg.PrefillTime});

        x.FirstToken = now;
        x.Generated = 1;
        x.Stat = ReqStat::Decoding;

        while(x.Generated < x.MaxToken) {
            double T = Cfg.BaseTime + Cfg.SeqTime;
            now += T;
            x.Generated++;
            Steps.push_back({1, 1, T});
        }

        x.Finish = now;
        x.Stat = ReqStat::Finished;
    }

    return CalcResult(reqs, now, Steps, Cfg);
}
