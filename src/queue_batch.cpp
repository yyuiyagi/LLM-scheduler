#include "include/queue_batch.hpp"
#include <algorithm>
#include <queue>

// prefill 单独占用时间

struct cmp { // priority 小的优先
    bool operator()(const Request* a, const Request* b) const {
        if(a -> Priority != b ->Priority) return a -> Priority > b ->Priority;
        return a -> Arrival > b -> Arrival;
    }
};

Result QueueBatch::run(std::vector<Request> &reqs, Config Cfg){
    Steps.clear();
    std::stable_sort(reqs.begin(), reqs.end(),
        [&](Request x, Request y) {return x.Arrival < y.Arrival; });
    
    int n = reqs.size(), m = Cfg.MaxBatch, i = 0;
    double now = 0;
    std::priority_queue<Request*, std::vector<Request*>, cmp> waiting_queue;

    while(i < n || waiting_queue.size() || Batch.size()) {
        while(i < n && reqs[i].Arrival <= now) {
            if(reqs[i].MaxToken == 0) {
                reqs[i].FirstToken = reqs[i].Finish = now;
                reqs[i].Stat = ReqStat::Finished;
                i++;
                continue;
            }
            waiting_queue.push(&reqs[i]);
            i++;
        }
        if(!waiting_queue.size() && !Batch.size()) {
            now = reqs[i].Arrival;
            continue;
        }

        if (Batch.size() < m && waiting_queue.size()) { // waiting -> decoding (prefill 独占时间)
            Request* it = waiting_queue.top();
            waiting_queue.pop();
            now += it -> PromptLen * Cfg.PrefillTime;
            it -> FirstToken = now;
            it -> Generated = 1;
            it -> Stat = ReqStat::Decoding;

            if(it -> MaxToken == 1) { // finish
                it -> Stat = ReqStat::Finished;
                it -> Finish = now;
            }
            else {
                Batch.push_back(it);
            }
            continue; // prefill 之后可能有优先级更高的进 waiting queue
        }

        now += Cfg.BaseTime;
        std::vector<Request*> tmp;
        for(auto it : Batch) {
            it -> Generated++;
            if(it -> Generated == it -> MaxToken) {
                it -> Stat = ReqStat::Finished;
                it -> Finish = now;
            }
            else tmp.push_back(it);
        }
        Steps.push_back((StepRes){Batch.size(), m, Cfg.BaseTime});
        Batch = tmp;
    }
    return CalcResult(reqs, now, Steps, Cfg);
}
