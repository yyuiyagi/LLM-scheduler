#pragma once
#include "types.hpp"
#include "results.hpp"

struct OnePrefillOptions {
    bool ReservePrefillSlot {true};
    bool RejectInfeasibleTTFT {true};
    bool UseSlackPriority {true};
    bool UseLengthPenalty {true};
    bool PinSelectedPrefill {true};
};

struct OnePrefill {
    public:
        explicit OnePrefill(OnePrefillOptions options = {});
        Result run(std::vector<Request> &reqs, Config Cfg = CFG);

    private:
        OnePrefillOptions Options;
        std::vector<StepRes> Steps;
};
