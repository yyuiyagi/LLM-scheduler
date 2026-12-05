#pragma once
#include "types.hpp"
#include "results.hpp"

struct OnePrefill {
    public:
        Result run(std::vector<Request> &reqs, Config Cfg = CFG);

    private:
        std::vector<StepRes> Steps;
};
