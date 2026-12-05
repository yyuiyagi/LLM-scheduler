#include "include/no_batch.hpp"
#include "include/queue_batch.hpp"
#include "include/one_prefill_batch.hpp"
#include "include/tuned_prefill_batch.hpp"
#include "include/block.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kEpsilon = 1e-9;

void require(bool condition, const std::string &message) {
    if(!condition) throw std::runtime_error(message);
}

bool near(double lhs, double rhs) {
    return std::abs(lhs - rhs) <=
        kEpsilon * std::max({1.0, std::abs(lhs), std::abs(rhs)});
}

Request makeRequest(std::uint64_t id, double arrival, std::uint32_t prompt,
    std::uint32_t maxToken, std::uint32_t cachedPrefixTokens = 0) {
    return {id, prompt, maxToken, 0, 0, cachedPrefixTokens, arrival,
        0.0, 0.0, 0.0, ReqStat::Waiting, {}};
}

Config makeConfig(std::int32_t maxBatch, double baseTime, double prefillTime,
    double ttft = 1000.0, double itl = 1000.0,
    std::uint32_t blockSize = 64, std::uint32_t capacity = 1'000'000,
    std::uint32_t maxPrefillTokens = 1024,
    double kvLoadTime = 0.0, double kvComputeTime = 0.0) {
    return Config{
        .MaxBatch = maxBatch,
        .BaseTime = baseTime,
        .PrefillTime = prefillTime,
        .TTFT = ttft,
        .ITL = itl,
        .KvBlockSize = blockSize,
        .KvBlockCapacity = capacity,
        .MaxPrefillTokensPerStep = maxPrefillTokens,
        .KvLoadTime = kvLoadTime,
        .KvComputeTime = kvComputeTime,
    };
}

const Request &findById(const std::vector<Request> &requests,
    std::uint64_t id) {
    const auto it = std::find_if(requests.begin(), requests.end(),
        [id](const Request &request) { return request.id == id; });
    require(it != requests.end(), "request id not found");
    return *it;
}

std::uint32_t maxActiveBatch(const Result &result) {
    std::uint32_t maximum = 0;
    for(const StepRes &step : result.Steps) {
        maximum = std::max(maximum, step.Active);
    }
    return maximum;
}

void checkCompletedWorkload(const std::vector<Request> &original,
    const std::vector<Request> &scheduled, const Result &result,
    const Config &cfg) {
    std::uint64_t expectedTokens = 0;
    std::uint64_t expectedDecodeTokens = 0;
    std::uint64_t expectedPrefillTokens = 0;
    std::uint64_t expectedCompleted = 0;
    std::uint64_t expectedRejected = 0;
    std::uint64_t expectedItlSamples = 0;
    double expectedPrefillTime = 0;
    double maxFinish = 0;
    for(const Request &before : original) {
        const Request &after = findById(scheduled, before.id);
        require(near(after.Arrival, before.Arrival),
            "scheduler modified request arrival");
        if(after.Stat == ReqStat::Rejected) {
            require(after.Generated == 0,
                "rejected request generated tokens");
            ++expectedRejected;
            continue;
        }
        require(after.Stat == ReqStat::Finished,
            "request did not finish");
        ++expectedCompleted;
        require(after.Generated == after.MaxToken,
            "request generated token count is wrong");
        require(after.CachedPrefixTokens <= after.PromptLen,
            "cached prefix exceeds prompt length");
        require(after.FirstToken + kEpsilon >= after.Arrival,
            "first token happened before arrival for request " +
                std::to_string(after.id) + ": arrival=" +
                std::to_string(after.Arrival) + ", first=" +
                std::to_string(after.FirstToken));
        require(after.Finish + kEpsilon >= after.FirstToken,
            "finish happened before first token");
        expectedTokens += after.MaxToken;
        if(after.MaxToken > 1) {
            expectedDecodeTokens += after.MaxToken - 1;
            ++expectedItlSamples;
            require(after.DecodeStart + kEpsilon >= after.FirstToken &&
                after.Finish + kEpsilon >= after.DecodeStart,
                "decode start timestamp is invalid");
        }
        if(after.MaxToken > 0) {
            const std::uint32_t uncachedTokens =
                after.PromptLen - after.CachedPrefixTokens;
            expectedPrefillTokens += uncachedTokens;
            expectedPrefillTime += uncachedTokens * cfg.PrefillTime;
        }
        maxFinish = std::max(maxFinish, after.Finish);
    }
    require(result.completed == expectedCompleted &&
        result.rejected == expectedRejected &&
        expectedCompleted + expectedRejected == scheduled.size(),
        "request outcome counts are wrong");

    std::uint64_t stepTokens = 0;
    std::uint64_t prefillTokens = 0;
    std::uint64_t peakResidentKvBlocks = 0;
    std::uint64_t peakReservedKvBlocks = 0;
    for(const StepRes &step : result.Steps) {
        require(step.Times >= 0 && step.PrefillTime >= 0 &&
            step.KvLoadTime >= 0 && step.KvComputeTime >= 0,
            "step has negative cost");
        double expectedTime = step.PrefillTime + step.KvLoadTime +
            step.KvComputeTime;
        if(step.Active > 0) expectedTime += cfg.BaseTime;
        require(near(step.Times, expectedTime),
            "step time breakdown is wrong");
        require(step.Slots > 0 &&
            step.Slots <= static_cast<std::uint32_t>(cfg.MaxBatch),
            "step slot count is wrong");
        require(step.Active <= step.Slots,
            "active decode count exceeds slots");
        require(step.PrefillTokens <= cfg.MaxPrefillTokensPerStep,
            "prefill chunk exceeds configured limit");
        require(step.ResidentKvBlocks <= cfg.KvBlockCapacity,
            "resident KV blocks exceed capacity");
        require(step.ReservedKvBlocks <= cfg.KvBlockCapacity,
            "reserved KV blocks exceed capacity");
        peakResidentKvBlocks = std::max(
            peakResidentKvBlocks, step.ResidentKvBlocks);
        peakReservedKvBlocks = std::max(
            peakReservedKvBlocks, step.ReservedKvBlocks);
        prefillTokens += step.PrefillTokens;
        if(step.Active == 0) {
            require(step.PrefillTokens > 0,
                "empty step has no decode or prefill work");
        }
        else {
            require(step.Active <= static_cast<std::uint32_t>(cfg.MaxBatch),
                "batch exceeded MaxBatch");
            stepTokens += step.Active;
        }
    }
    require(prefillTokens == expectedPrefillTokens,
        "recorded prefill token count is wrong");
    require(stepTokens == expectedDecodeTokens,
        "step token count does not match decoded tokens");
    require(result.tokens == expectedTokens, "result token count is wrong");
    require(near(result.WallTime, maxFinish), "wall time is wrong");
    require(near(result.benchmark.PrefillTime, expectedPrefillTime),
        "benchmark prefill time is wrong");
    require(near(result.benchmark.BusyTime,
            result.benchmark.PrefillTime + result.benchmark.DecodeTime),
        "benchmark busy time is wrong");
    require(result.benchmark.PeakResidentKvBlocks == peakResidentKvBlocks,
        "peak resident KV block accounting is wrong");
    require(result.benchmark.PeakReservedKvBlocks == peakReservedKvBlocks,
        "peak reserved KV block accounting is wrong");
    if(result.WallTime > 0) {
        require(near(result.benchmark.Goodput,
                1000.0 * result.goodrequires / result.WallTime),
            "goodput is wrong");
    }
    require(near(result.benchmark.GoodputPercent,
            100.0 * result.goodrequires / scheduled.size()),
        "goodput percentage is wrong");
    require(result.benchmark.TTFTPercent >= 0.0 &&
        result.benchmark.TTFTPercent <= 100.0 &&
        result.benchmark.ITLPercent >= 0.0 &&
        result.benchmark.ITLPercent <= 100.0,
        "SLA pass percentage is invalid");
    if(result.benchmark.BusyTime > 0) {
        require(near(result.benchmark.PrefillPercent,
                100.0 * result.benchmark.PrefillTime /
                    result.benchmark.BusyTime),
            "benchmark prefill percentage is wrong");
    }
    require(result.benchmark.TTFT.Samples == expectedCompleted &&
        result.benchmark.Latency.Samples == expectedCompleted &&
        result.benchmark.ITL.Samples == expectedItlSamples &&
        result.benchmark.DecodeWait.Samples == expectedItlSamples,
        "benchmark sample count is wrong");
}

void testBatchTimelineAndFifo() {
    const Config cfg = makeConfig(2, 1.0, 0.5);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 2, 3),
        makeRequest(2, 0.0, 1, 2),
        makeRequest(3, 0.0, 1, 2),
    };
    const std::vector<Request> original = requests;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    const Request &first = findById(requests, 1);
    const Request &second = findById(requests, 2);
    const Request &third = findById(requests, 3);
    require(near(first.FirstToken, 1.5) && near(first.Finish, 4.0),
        "first request timeline is wrong: got " +
            std::to_string(first.FirstToken) + "/" +
            std::to_string(first.Finish));
    require(near(second.FirstToken, 1.5) && near(second.Finish, 2.5),
        "second request timeline is wrong: got " +
            std::to_string(second.FirstToken) + "/" +
            std::to_string(second.Finish));
    require(near(third.FirstToken, 4.0) && near(third.Finish, 5.0),
        "third request timeline is wrong: got " +
            std::to_string(third.FirstToken) + "/" +
            std::to_string(third.Finish));
    require(second.FirstToken < third.FirstToken,
        "equal-priority requests are not FIFO");
    require(result.Steps.size() == 4 &&
        result.Steps[0].Active == 0 &&
        result.Steps[0].PrefillTokens == 3 &&
        result.Steps[1].Active == 2 &&
        result.Steps[1].PrefillTokens == 0 &&
        result.Steps[2].Active == 1 &&
        result.Steps[2].PrefillTokens == 1 &&
        result.Steps[3].Active == 1 &&
        result.Steps[3].PrefillTokens == 0,
        "batched decode rounds are wrong");

    std::cout << "[PASS] queue-batch timeline/FIFO\n";
}

std::vector<Request> oneBatchFixture() {
    return {
        makeRequest(1, 0.0, 2, 3),
        makeRequest(2, 5000.0, 1, 2),
        makeRequest(3, 10000.0, 1, 2),
        makeRequest(4, 15000.0, 3, 4),
    };
}

void testOneBatchMatchesNoBatch() {
    const Config cfg = makeConfig(1, 1.0, 0.0);
    const std::vector<Request> input = oneBatchFixture();
    std::vector<Request> queueRequests = input;
    std::vector<Request> noBatchRequests = input;

    QueueBatch queueScheduler;
    Nobatch noBatchScheduler;
    const Result queueResult = queueScheduler.run(queueRequests, cfg);
    const Result noBatchResult = noBatchScheduler.run(noBatchRequests, cfg);

    require(near(queueResult.WallTime, noBatchResult.WallTime),
        "MaxBatch=1 wall time differs from no-batch");
    require(queueResult.tokens == noBatchResult.tokens,
        "MaxBatch=1 token count differs from no-batch");
    require(queueResult.Steps.size() == noBatchResult.Steps.size(),
        "MaxBatch=1 step count differs from no-batch");
    for(const Request &noBatchRequest : noBatchRequests) {
        const Request &queueRequest =
            findById(queueRequests, noBatchRequest.id);
        require(near(queueRequest.FirstToken, noBatchRequest.FirstToken) &&
            near(queueRequest.Finish, noBatchRequest.Finish),
            "MaxBatch=1 timing differs from no-batch for request " +
                std::to_string(noBatchRequest.id) + ": expected " +
                std::to_string(noBatchRequest.FirstToken) + "/" +
                std::to_string(noBatchRequest.Finish) + ", got " +
                std::to_string(queueRequest.FirstToken) + "/" +
                std::to_string(queueRequest.Finish));
    }

    std::cout << "[PASS] queue-batch MaxBatch=1 differential\n";
}

void testOnePrefillReservesDecodeSlot() {
    const Config cfg = makeConfig(4, 1.0, 0.1);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 1, 3),
        makeRequest(2, 0.0, 1, 3),
        makeRequest(3, 0.0, 1, 3),
        makeRequest(4, 0.0, 1, 3),
    };
    const std::vector<Request> original = requests;

    OnePrefill scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(maxActiveBatch(result) <= 3,
        "one-prefill scheduler decoded into the reserved slot");
    require(result.Steps.front().PrefillTokens > 0,
        "one-prefill scheduler made no prefill progress with a full queue");

    std::cout << "[PASS] one-prefill reserves a decode slot\n";
}

void testOnePrefillMaxBatchOne() {
    const Config cfg = makeConfig(1, 1.0, 0.0);
    const std::vector<Request> input = oneBatchFixture();
    std::vector<Request> requests = input;

    OnePrefill scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(input, requests, result, cfg);

    std::cout << "[PASS] one-prefill MaxBatch=1 fallback\n";
}

void testOnePrefillRejectsInfeasibleTTFT() {
    const Config cfg = makeConfig(4, 1.0, 0.1, 50.0, 1000.0,
        64, 1000, 10);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 20, 2),
        makeRequest(2, 0.0, 300, 2),
    };
    const std::vector<Request> original = requests;

    OnePrefill scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(findById(requests, 1).Stat == ReqStat::Finished,
        "feasible request was rejected");
    require(findById(requests, 2).Stat == ReqStat::Rejected,
        "infeasible request was not rejected");
    require(result.completed == 1 && result.rejected == 1,
        "one-prefill rejection counts are wrong");

    std::cout << "[PASS] one-prefill rejects infeasible TTFT\n";
}

void testOnePrefillUsesSlackPriority() {
    const Config cfg = makeConfig(4, 1.0, 0.1, 100.0, 1000.0,
        64, 1000, 10);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 20, 2),
        makeRequest(2, 0.0, 300, 2),
    };
    const std::vector<Request> original = requests;

    OnePrefill scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(findById(requests, 2).FirstToken <
        findById(requests, 1).FirstToken,
        "one-prefill did not prioritize the smaller slack");

    std::cout << "[PASS] one-prefill uses slack priority\n";
}

void testOnePrefillPinsSelectedRequest() {
    const Config cfg = makeConfig(4, 1.0, 0.1, 1000.0, 1000.0,
        64, 1000, 10);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 30, 2),
        makeRequest(2, 0.5, 10, 2),
    };
    const std::vector<Request> original = requests;

    OnePrefill scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(findById(requests, 1).FirstToken <
        findById(requests, 2).FirstToken,
        "one-prefill switched away from the selected request");

    std::cout << "[PASS] one-prefill pins the selected request\n";
}

void testOnePrefillWaitingBackpressure() {
    Config cfg = makeConfig(2, 1.0, 0.1, 1000.0, 1000.0,
        64, 1000, 100);
    cfg.MaxWaitingRequests = 0;
    std::vector<Request> requests {
        makeRequest(1, 0.0, 1, 10),
        makeRequest(2, 0.0, 1, 2),
        makeRequest(3, 0.0, 1, 2),
    };
    const std::vector<Request> original = requests;

    OnePrefill scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(findById(requests, 2).FirstToken >
        findById(requests, 1).FirstToken,
        "waiting backpressure did not pause new prefill");

    std::cout << "[PASS] one-prefill waiting backpressure\n";
}

void testOnePrefillUsesFullBatchWhenBackpressured() {
    Config cfg = makeConfig(2, 1.0, 0.1, 1000.0, 1000.0,
        64, 1000, 1);
    cfg.MaxWaitingRequests = 0;
    std::vector<Request> requests {
        makeRequest(1, 0.0, 1, 3),
        makeRequest(2, 0.0, 1, 3),
        makeRequest(3, 0.0, 1, 3),
    };
    const std::vector<Request> original = requests;

    OnePrefill scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(maxActiveBatch(result) == 2,
        "backpressured decode did not use the full batch");

    std::cout << "[PASS] one-prefill uses full batch under backpressure\n";
}

void testMaxTokenOneDoesNotDecode() {
    const Config cfg = makeConfig(8, 2.0, 0.25);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 2, 1),
        makeRequest(2, 0.0, 4, 1),
        makeRequest(3, 5000.0, 1, 1),
    };
    const std::vector<Request> original = requests;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);
    require(result.Steps.size() == 2,
        "MaxToken=1 prefill step count is wrong");
    require(std::all_of(result.Steps.begin(), result.Steps.end(),
            [](const StepRes &step) { return step.Active == 0; }),
        "MaxToken=1 requests entered decoding");
    require(near(result.WallTime, 5000.25),
        "MaxToken=1 wall time is wrong");

    std::cout << "[PASS] queue-batch MaxToken=1 completion\n";
}

void testZeroToken() {
    const Config cfg = makeConfig(2, 1.0, 0.1);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 10, 2),
        makeRequest(2, 500.0, 0, 0),
    };
    const double originalArrival = requests[1].Arrival;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    const Request &zeroToken = findById(requests, 2);
    require(zeroToken.Stat == ReqStat::Finished,
        "zero-token request did not finish");
    require(zeroToken.Generated == 0 && zeroToken.MaxToken == 0,
        "zero-token request generated tokens");
    require(near(zeroToken.Arrival, originalArrival),
        "zero-token handling modified Arrival");
    require(zeroToken.FirstToken + kEpsilon >= zeroToken.Arrival &&
        zeroToken.Finish + kEpsilon >= zeroToken.FirstToken,
        "zero-token timestamps are invalid");
    require(result.completed == requests.size(),
        "zero-token workload did not complete");

    std::cout << "[PASS] queue-batch zero-token completion\n";
}

void testKvDecodeCost() {
    const Config cfg = makeConfig(1, 2.0, 0.1, 1000.0, 1000.0,
        4, 100, 100, 0.25, 0.75);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 8, 2),
    };
    const std::vector<Request> original = requests;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    const Request &request = findById(requests, 1);
    require(near(request.FirstToken, 0.8) &&
        near(request.Finish, 4.8),
        "KV decode time is wrong");
    require(result.Steps.size() == 2 &&
        result.Steps[1].KvBlocks == 2 &&
        near(result.Steps[1].KvLoadTime, 0.5) &&
        near(result.Steps[1].KvComputeTime, 1.5) &&
        near(result.Steps[1].Times, 4.0),
        "KV decode step accounting is wrong");
    require(near(result.benchmark.KvLoadTime, 0.5) &&
        near(result.benchmark.KvComputeTime, 1.5) &&
        result.benchmark.DecodeKvBlocks == 2,
        "KV benchmark accounting is wrong");

    std::cout << "[PASS] KV decode time is linear in block count\n";
}

void testCachedPrefixReducesPrefill() {
    const Config cfg = makeConfig(1, 2.0, 0.1, 1000.0, 1000.0,
        4, 100, 100);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 8, 2, 4),
    };
    const std::vector<Request> original = requests;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(near(result.Steps[0].PrefillTokens, 4) &&
        near(result.Steps[0].PrefillTime, 0.4) &&
        result.Steps[0].ResidentKvBlocks == 2,
        "cached prefix did not reduce prefill work");
    require(near(result.benchmark.PrefillTime, 0.4) &&
        near(result.Steps[0].Times, 0.4),
        "cached prefill accounting is wrong");

    std::cout << "[PASS] cached prefix reduces prefill work\n";
}

void testBlockAccounting() {
    BlockManager::init(4, 8);
    Request request = makeRequest(1, 0.0, 8, 2);

    request.blocks.append(8);
    require(request.blocks.NumBlock() == 2 &&
        BlockManager::sumblocks == 2,
        "prompt blocks were not allocated");
    request.blocks.append();
    require(request.blocks.NumBlock() == 3 &&
        BlockManager::sumblocks == 3,
        "decode block was not allocated at a page boundary");
    request.blocks.release();
    require(request.blocks.NumBlock() == 0 &&
        BlockManager::sumblocks == 0,
        "request blocks were not released");

    require(BlockManager::CalcBlocks(0) == 0 &&
        BlockManager::CalcBlocks(1) == 1 &&
        BlockManager::CalcBlocks(4) == 1 &&
        BlockManager::CalcBlocks(5) == 2,
        "block count calculation is wrong");

    std::cout << "[PASS] block allocation accounting\n";
}

void testChunkedPrefill() {
    const Config cfg = makeConfig(2, 1.0, 0.1, 1000.0, 1000.0,
        4, 100, 3, 0.01, 0.02);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 1, 4),
        makeRequest(2, 0.0, 6, 2),
    };
    const std::vector<Request> original = requests;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    const Request &first = findById(requests, 1);
    const Request &second = findById(requests, 2);
    require(near(first.FirstToken, 0.3) &&
        near(first.Finish, 3.85),
        "chunked prefill first request timeline is wrong: got " +
            std::to_string(first.FirstToken) + "/" +
            std::to_string(first.Finish));
    require(near(second.FirstToken, 2.76) &&
        near(second.Finish, 3.85),
        "chunked prefill second request timeline is wrong: got " +
            std::to_string(second.FirstToken) + "/" +
            std::to_string(second.Finish));
    require(result.Steps.size() == 4 &&
        result.Steps[0].Active == 0 &&
        result.Steps[0].PrefillTokens == 3 &&
        result.Steps[1].Active == 1 &&
        result.Steps[1].PrefillTokens == 3 &&
        result.Steps[2].Active == 1 &&
        result.Steps[2].PrefillTokens == 1 &&
        result.Steps[3].Active == 2,
        "chunked prefill did not share steps with decode");
    require(result.benchmark.PrefillChunks == 3 &&
        near(result.benchmark.PrefillTime, 0.7),
        "chunked prefill benchmark stats are wrong");

    std::cout << "[PASS] chunked prefill shares a batch with decode\n";
}

void testKvCapacityAndRejection() {
    const Config cfg = makeConfig(2, 1.0, 0.1, 1000.0, 1000.0,
        4, 6, 1024, 0.01, 0.02);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 20, 2),
        makeRequest(2, 0.0, 20, 2),
        makeRequest(3, 0.0, 28, 2),
    };

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    require(result.completed == 2 &&
        result.rejected == 1 &&
        findById(requests, 1).Stat == ReqStat::Finished &&
        findById(requests, 2).Stat == ReqStat::Finished &&
        findById(requests, 3).Stat == ReqStat::Rejected,
        "KV capacity admission/rejection is wrong");
    require(result.benchmark.PeakResidentKvBlocks <= cfg.KvBlockCapacity &&
        result.benchmark.PeakResidentKvBlocks == 5,
        "KV resident block peak is wrong");
    require(near(result.benchmark.PeakKvCachePercent, 100.0 * 5.0 / 6.0),
        "KV capacity peak percentage is wrong");

    std::cout << "[PASS] KV capacity waits and rejects impossible requests\n";
}

void testFifoOrder() {
    const Config cfg = makeConfig(2, 1.0, 0.5, 1000.0, 1000.0,
        64, 1'000'000, 2);
    std::vector<Request> requests {
        makeRequest(1, 0.0, 10, 1),
        makeRequest(2, 200.0, 1, 2),
        makeRequest(3, 500.0, 1, 2),
        makeRequest(4, 800.0, 1, 2),
    };

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    require(result.completed == requests.size(),
        "FIFO workload did not complete");

    const Request &first = findById(requests, 2);
    const Request &second = findById(requests, 3);
    const Request &third = findById(requests, 4);
    require(first.FirstToken < second.FirstToken &&
        second.FirstToken < third.FirstToken,
        "requests ignore FIFO arrival order");

    std::cout << "[PASS] queue-batch FIFO\n";
}

std::vector<Request> generateRandomWorkload(std::uint32_t count,
    std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::exponential_distribution<double> interArrival(0.5);
    std::uniform_int_distribution<std::uint32_t> promptDistribution(0, 2048);
    std::uniform_int_distribution<std::uint32_t> outputDistribution(1, 16);

    std::vector<Request> requests;
    requests.reserve(count);
    double arrival = 0.0;
    for(std::uint32_t i = 0; i < count; ++i) {
        arrival += interArrival(generator) * 1000.0;
        requests.push_back(makeRequest(i + 1, arrival,
            promptDistribution(generator), outputDistribution(generator)));
    }
    return requests;
}

void testTunedPrefillMatchesFifoPolicy() {
    const Config cfg = makeConfig(8, 0.05, 0.002, 1000.0, 1000.0,
        64, 1'000'000, 128);
    const std::vector<Request> input = generateRandomWorkload(200, 17);
    std::vector<Request> referenceRequests = input;
    std::vector<Request> tunedRequests = input;

    OnePrefill referenceScheduler(OnePrefillOptions{
        .UseSlackPriority = false,
        .UseLengthPenalty = false,
    });
    TunedPrefill tunedScheduler;
    const Result reference =
        referenceScheduler.run(referenceRequests, cfg);
    const Result tuned = tunedScheduler.run(tunedRequests, cfg);
    checkCompletedWorkload(input, referenceRequests, reference, cfg);
    checkCompletedWorkload(input, tunedRequests, tuned, cfg);

    require(near(reference.WallTime, tuned.WallTime) &&
        reference.Steps.size() == tuned.Steps.size() &&
        reference.rejected == tuned.rejected,
        "tuned prefill differs from FIFO OnePrefill policy");
    for(const Request &before : input) {
        const Request &referenceRequest =
            findById(referenceRequests, before.id);
        const Request &tunedRequest = findById(tunedRequests, before.id);
        require(referenceRequest.Stat == tunedRequest.Stat,
            "tuned prefill outcome differs");
        if(referenceRequest.Stat == ReqStat::Finished) {
            require(near(referenceRequest.FirstToken, tunedRequest.FirstToken) &&
                near(referenceRequest.Finish, tunedRequest.Finish),
                "tuned prefill timing differs");
        }
    }

    std::cout << "[PASS] tuned prefill matches FIFO policy\n";
}

void testRandomizedInvariants() {
    const Config cfg = makeConfig(8, 0.05, 0.002, 1000.0, 1000.0,
        64, 1'000'000, 128);
    for(std::uint32_t seed = 1; seed <= 50; ++seed) {
        const std::vector<Request> input = generateRandomWorkload(100, seed);
        std::vector<Request> firstRequests = input;
        std::vector<Request> secondRequests = input;
        std::vector<Request> onePrefillRequests = input;
        std::vector<Request> tunedRequests = input;

        QueueBatch firstScheduler;
        QueueBatch secondScheduler;
        OnePrefill onePrefillScheduler;
        TunedPrefill tunedScheduler;
        const Result firstResult = firstScheduler.run(firstRequests, cfg);
        const Result secondResult = secondScheduler.run(secondRequests, cfg);
        const Result onePrefillResult =
            onePrefillScheduler.run(onePrefillRequests, cfg);
        const Result tunedResult = tunedScheduler.run(tunedRequests, cfg);
        try {
            checkCompletedWorkload(input, firstRequests, firstResult, cfg);
            checkCompletedWorkload(input, secondRequests, secondResult, cfg);
            checkCompletedWorkload(input, onePrefillRequests,
                onePrefillResult, cfg);
            checkCompletedWorkload(input, tunedRequests,
                tunedResult, cfg);
        } catch(const std::exception &error) {
            throw std::runtime_error("seed " + std::to_string(seed) +
                ": " + error.what());
        }
        require(near(firstResult.WallTime, secondResult.WallTime) &&
            firstResult.Steps.size() == secondResult.Steps.size(),
            "queue-batch result is not deterministic");
    }

    std::cout << "[PASS] batching randomized invariants (50 seeds x 100)\n";
}

} // namespace

int main() {
    try {
        testBatchTimelineAndFifo();
        testOneBatchMatchesNoBatch();
        testOnePrefillReservesDecodeSlot();
        testOnePrefillMaxBatchOne();
        testOnePrefillRejectsInfeasibleTTFT();
        testOnePrefillUsesSlackPriority();
        testOnePrefillPinsSelectedRequest();
        testOnePrefillWaitingBackpressure();
        testOnePrefillUsesFullBatchWhenBackpressured();
        testMaxTokenOneDoesNotDecode();
        testZeroToken();
        testKvDecodeCost();
        testCachedPrefixReducesPrefill();
        testBlockAccounting();
        testChunkedPrefill();
        testKvCapacityAndRejection();
        testTunedPrefillMatchesFifoPolicy();
        testRandomizedInvariants();
        testFifoOrder();
        std::cout << "All queue_batch tests passed.\n";
        return 0;
    } catch(const std::exception &error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
