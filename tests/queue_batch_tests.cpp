#include "include/no_batch.hpp"
#include "include/queue_batch.hpp"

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
    std::uint32_t maxToken, std::int32_t priority = 0) {
    return {id, prompt, maxToken, 0, priority, arrival, 0.0, 0.0,
        ReqStat::Waiting};
}

const Request &findById(const std::vector<Request> &requests,
    std::uint64_t id) {
    const auto it = std::find_if(requests.begin(), requests.end(),
        [id](const Request &request) { return request.id == id; });
    require(it != requests.end(), "request id not found");
    return *it;
}

void checkCompletedWorkload(const std::vector<Request> &original,
    const std::vector<Request> &scheduled, const Result &result,
    const Config &cfg) {
    require(result.requires == scheduled.size(),
        "not all requests completed");

    std::uint64_t expectedTokens = 0;
    std::uint64_t expectedDecodeTokens = 0;
    std::uint64_t expectedPrefillSteps = 0;
    double expectedPrefillTime = 0;
    double maxFinish = 0;
    for(const Request &before : original) {
        const Request &after = findById(scheduled, before.id);
        require(near(after.Arrival, before.Arrival),
            "scheduler modified request arrival");
        require(after.Stat == ReqStat::Finished,
            "request did not finish");
        require(after.Generated == after.MaxToken,
            "request generated token count is wrong");
        require(after.FirstToken + kEpsilon >= after.Arrival,
            "first token happened before arrival");
        require(after.Finish + kEpsilon >= after.FirstToken,
            "finish happened before first token");
        expectedTokens += after.MaxToken;
        if(after.MaxToken > 1) {
            expectedDecodeTokens += after.MaxToken - 1;
        }
        if(after.MaxToken > 0) {
            expectedPrefillSteps++;
            expectedPrefillTime += after.PromptLen * cfg.PrefillTime;
        }
        maxFinish = std::max(maxFinish, after.Finish);
    }

    std::uint64_t stepTokens = 0;
    std::uint64_t prefillSteps = 0;
    for(const StepRes &step : result.Steps) {
        if(step.Active == 0) {
            prefillSteps++;
            require(step.Slots == 0, "prefill step has allocated slots");
        }
        else {
            require(step.Active <= static_cast<std::uint32_t>(cfg.MaxBatch),
                "batch exceeded MaxBatch");
            require(step.Slots == static_cast<std::uint32_t>(cfg.MaxBatch),
                "decode step slot count is wrong");
            stepTokens += step.Active;
        }
    }
    require(prefillSteps == expectedPrefillSteps,
        "recorded prefill step count is wrong");
    require(stepTokens == expectedDecodeTokens,
        "step token count does not match decoded tokens");
    require(result.tokens == expectedTokens, "result token count is wrong");
    require(near(result.WallTime, maxFinish), "wall time is wrong");
    require(near(result.benchmark.PrefillTime, expectedPrefillTime),
        "benchmark prefill time is wrong");
    require(near(result.benchmark.BusyTime,
            result.benchmark.PrefillTime + result.benchmark.DecodeTime),
        "benchmark busy time is wrong");
    if(result.benchmark.BusyTime > 0) {
        require(near(result.benchmark.PrefillPercent,
                100.0 * result.benchmark.PrefillTime /
                    result.benchmark.BusyTime),
            "benchmark prefill percentage is wrong");
    }
    require(result.benchmark.TTFT.Samples == scheduled.size() &&
        result.benchmark.Latency.Samples == scheduled.size(),
        "benchmark sample count is wrong");
}

void testBatchTimelineAndFifo() {
    const Config cfg {2, 1.0, 0.0, 0.5, 100.0, 100.0};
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
    require(near(first.FirstToken, 1.0) && near(first.Finish, 4.0),
        "first request timeline is wrong");
    require(near(second.FirstToken, 1.5) && near(second.Finish, 2.5),
        "second request timeline is wrong");
    require(near(third.FirstToken, 3.0) && near(third.Finish, 4.0),
        "third request timeline is wrong");
    require(second.FirstToken < third.FirstToken,
        "equal-priority requests are not FIFO");
    require(result.Steps.size() == 5 &&
        result.Steps[0].Active == 0 &&
        result.Steps[1].Active == 0 &&
        result.Steps[2].Active == 2 &&
        result.Steps[3].Active == 0 &&
        result.Steps[4].Active == 2,
        "batched decode rounds are wrong");

    std::cout << "[PASS] queue-batch timeline/FIFO\n";
}

void testPriorityOrder() {
    const Config cfg {2, 1.0, 0.0, 1.0, 100.0, 100.0};
    std::vector<Request> requests {
        makeRequest(1, 0.0, 1, 3, 2),
        makeRequest(2, 0.0, 1, 3, 1),
        makeRequest(3, 0.0, 1, 3, 1),
    };
    const std::vector<Request> original = requests;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);

    require(near(findById(requests, 2).FirstToken, 1.0) &&
        near(findById(requests, 3).FirstToken, 2.0) &&
        near(findById(requests, 1).FirstToken, 5.0),
        "priority scheduling order is wrong");

    std::cout << "[PASS] queue-batch priority order\n";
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
    const Config cfg {1, 1.0, 0.0, 0.5, 100.0, 100.0};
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

void testMaxTokenOneDoesNotDecode() {
    const Config cfg {8, 2.0, 0.0, 0.25, 100.0, 100.0};
    std::vector<Request> requests {
        makeRequest(1, 0.0, 2, 1),
        makeRequest(2, 0.0, 4, 1),
        makeRequest(3, 5000.0, 1, 1),
    };
    const std::vector<Request> original = requests;

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCompletedWorkload(original, requests, result, cfg);
    require(result.Steps.size() == 3,
        "MaxToken=1 prefill step count is wrong");
    require(std::all_of(result.Steps.begin(), result.Steps.end(),
            [](const StepRes &step) { return step.Active == 0; }),
        "MaxToken=1 requests entered decoding");
    require(near(result.WallTime, 5000.25),
        "MaxToken=1 wall time is wrong");

    std::cout << "[PASS] queue-batch MaxToken=1 completion\n";
}

void testZeroToken() {
    const Config cfg {2, 1.0, 0.0, 0.1, 100.0, 100.0};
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
    require(result.requires == requests.size(),
        "zero-token workload did not complete");

    std::cout << "[PASS] queue-batch zero-token completion\n";
}

void testEqualPriorityFifo() {
    const Config cfg {2, 1.0, 0.0, 0.5, 100.0, 100.0};
    std::vector<Request> requests {
        makeRequest(1, 0.0, 10, 1),
        makeRequest(2, 200.0, 1, 2),
        makeRequest(3, 500.0, 1, 2),
        makeRequest(4, 800.0, 1, 2),
    };

    QueueBatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    require(result.requires == requests.size(),
        "FIFO workload did not complete");

    const Request &first = findById(requests, 2);
    const Request &second = findById(requests, 3);
    const Request &third = findById(requests, 4);
    require(first.FirstToken < second.FirstToken &&
        second.FirstToken < third.FirstToken,
        "equal-priority requests ignore FIFO arrival order");

    std::cout << "[PASS] queue-batch equal-priority FIFO\n";
}

std::vector<Request> generateRandomWorkload(std::uint32_t count,
    std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::exponential_distribution<double> interArrival(0.5);
    std::uniform_int_distribution<std::uint32_t> promptDistribution(0, 2048);
    std::uniform_int_distribution<std::uint32_t> outputDistribution(1, 16);
    std::uniform_int_distribution<std::int32_t> priorityDistribution(-2, 3);

    std::vector<Request> requests;
    requests.reserve(count);
    double arrival = 0.0;
    for(std::uint32_t i = 0; i < count; ++i) {
        arrival += interArrival(generator) * 1000.0;
        requests.push_back(makeRequest(i + 1, arrival,
            promptDistribution(generator), outputDistribution(generator),
            priorityDistribution(generator)));
    }
    return requests;
}

void testRandomizedInvariants() {
    const Config cfg {8, 0.05, 0.0, 0.002, 100.0, 100.0};
    for(std::uint32_t seed = 1; seed <= 50; ++seed) {
        const std::vector<Request> input = generateRandomWorkload(100, seed);
        std::vector<Request> firstRequests = input;
        std::vector<Request> secondRequests = input;

        QueueBatch firstScheduler;
        QueueBatch secondScheduler;
        const Result firstResult = firstScheduler.run(firstRequests, cfg);
        const Result secondResult = secondScheduler.run(secondRequests, cfg);
        checkCompletedWorkload(input, firstRequests, firstResult, cfg);
        checkCompletedWorkload(input, secondRequests, secondResult, cfg);
        require(near(firstResult.WallTime, secondResult.WallTime) &&
            firstResult.Steps.size() == secondResult.Steps.size(),
            "queue-batch result is not deterministic");
    }

    std::cout << "[PASS] queue-batch randomized invariants (50 seeds x 100)\n";
}

} // namespace

int main() {
    try {
        testBatchTimelineAndFifo();
        testPriorityOrder();
        testOneBatchMatchesNoBatch();
        testMaxTokenOneDoesNotDecode();
        testZeroToken();
        testRandomizedInvariants();
        testEqualPriorityFifo();
        std::cout << "All queue_batch tests passed.\n";
        return 0;
    } catch(const std::exception &error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
