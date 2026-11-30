#pragma once
#include "types.hpp"
#include "results.hpp"

struct QueueBatch {
    public:
        Result run(std::vector<Request> &reqs, Config Cfg = CFG);
    
    private:
        std::vector<StepRes> Steps;
        std::vector<Request*> Batch;
};