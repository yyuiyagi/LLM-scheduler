#include "include/no_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kEpsilon = 1e-9;

void require(bool condition, const std::string &message) {
    if(!condition) {
        throw std::runtime_error(message);
    }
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

void writeCsv(const std::filesystem::path &path,
    const std::vector<Request> &requests) {
    std::ofstream output(path);
    require(output.good(), "cannot create " + path.string());
    output << "id,arrival,prompt_len,max_token,priority\n";
    output << std::setprecision(17);
    for(const Request &request : requests) {
        output << request.id << ',' << request.Arrival << ','
               << request.PromptLen << ',' << request.MaxToken << ','
               << request.Priority << '\n';
    }
}

void checkCommonInvariants(const std::vector<Request> &requests,
    const Result &result, std::uint64_t expectedTokens) {
    require(result.requires == requests.size(), "completed request count is wrong");
    require(result.tokens == expectedTokens, "generated token count is wrong");

    std::uint64_t decodeSteps = 0;
    std::uint64_t prefillSteps = 0;
    for(std::size_t i = 0; i < requests.size(); ++i) {
        const Request &request = requests[i];
        require(request.Stat == ReqStat::Finished, "request did not finish");
        require(request.Generated == request.MaxToken,
            "request generated token count does not match MaxToken");
        require(request.FirstToken + kEpsilon >= request.Arrival,
            "first token happened before request arrival");
        require(request.Finish + kEpsilon >= request.FirstToken,
            "finish happened before first token");
        if(request.MaxToken > 1) {
            decodeSteps += request.MaxToken - 1;
        }
        if(request.MaxToken > 0) {
            prefillSteps++;
        }
        if(i > 0) {
            require(requests[i - 1].Arrival <= request.Arrival,
                "requests are not sorted by arrival");
            require(requests[i - 1].Finish <= request.FirstToken + kEpsilon,
                "no-batch requests overlapped");
        }
    }
    require(result.Steps.size() == decodeSteps + prefillSteps,
        "recorded prefill/decode step count is wrong");

    const double lastFinish =
        requests.empty() ? 0.0 : requests.back().Finish;
    require(near(result.WallTime, lastFinish), "wall time is wrong");
}

void testManualScenario(const std::filesystem::path &dataDirectory) {
    const Config cfg {1, 2.0, 0.2, 0.5, 1000.0, 1000.0};
    std::vector<Request> requests {
        makeRequest(40, 3000.0, 3, 2),
        makeRequest(10, 0.0, 2, 3, 2),
        makeRequest(20, 1000.0, 1, 1, 1),
        makeRequest(30, 1000.0, 1, 4, -1),
    };
    writeCsv(dataDirectory / "manual.csv", requests);

    Nobatch scheduler;
    Result result = scheduler.run(requests, cfg);
    checkCommonInvariants(requests, result, 10);

    const std::uint64_t expectedOrder[] = {10, 20, 30, 40};
    const double expectedFirstToken[] = {1.0, 1000.5, 1001.0, 3001.5};
    const double expectedFinish[] = {5.4, 1000.5, 1007.6, 3003.7};
    for(std::size_t i = 0; i < requests.size(); ++i) {
        require(requests[i].id == expectedOrder[i],
            "stable arrival order changed request order");
        require(near(requests[i].FirstToken, expectedFirstToken[i]),
            "manual first-token time is wrong for request " +
                std::to_string(requests[i].id) + ": expected " +
                std::to_string(expectedFirstToken[i]) + ", got " +
                std::to_string(requests[i].FirstToken));
        require(near(requests[i].Finish, expectedFinish[i]),
            "manual finish time is wrong for request " +
                std::to_string(requests[i].id) + ": expected " +
                std::to_string(expectedFinish[i]) + ", got " +
                std::to_string(requests[i].Finish));
    }
    require(near(result.WallTime, 3003.7), "manual wall time is wrong");
    require(result.goodrequires == 4, "manual SLA count is wrong");
    require(result.Steps.size() == 10, "manual step count is wrong");

    const BenchmarkStats &benchmark = result.benchmark;
    require(benchmark.PromptTokens.Samples == 4 &&
        benchmark.OutputTokens.Samples == 4 &&
        benchmark.TTFT.Samples == 4 && benchmark.Latency.Samples == 4,
        "manual benchmark sample count is wrong");
    require(near(benchmark.PromptTokens.P50, 1.0) &&
        near(benchmark.PromptTokens.P99, 3.0),
        "manual prompt percentiles are wrong");
    require(near(benchmark.OutputTokens.P50, 2.0) &&
        near(benchmark.OutputTokens.P99, 4.0),
        "manual output percentiles are wrong");
    require(near(benchmark.TTFT.P99, 1.5) &&
        near(benchmark.Latency.P50, 3.7) &&
        near(benchmark.Latency.P99, 7.6),
        "manual latency percentiles are wrong");
    require(near(benchmark.ArrivalSpan, 3000.0) &&
        near(benchmark.Throughput, 4000.0 / 3003.7) &&
        near(benchmark.SlaPercent, 100.0),
        "manual aggregate benchmark is wrong");
    require(near(benchmark.PrefillTime, 3.5) &&
        near(benchmark.DecodeTime, 13.2) &&
        near(benchmark.BusyTime, 16.7) &&
        near(benchmark.PrefillPercent, 100.0 * 3.5 / 16.7) &&
        near(benchmark.PrefillWallPercent, 100.0 * 3.5 / 3003.7),
        "manual prefill statistics are wrong");

    std::cout << "[PASS] manual: 4 requests, 10 tokens, wall=3003.700 ms, "
                 "completed=4\n";
}

std::vector<Request> generatePoissonLongTail(std::uint32_t count,
    std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::exponential_distribution<double> interArrival(2.0);
    std::lognormal_distribution<double> promptDistribution(
        std::log(512.0), 0.85);
    std::lognormal_distribution<double> outputDistribution(
        std::log(96.0), 1.35);

    std::vector<Request> requests;
    requests.reserve(count);
    double arrival = 0.0;
    for(std::uint32_t i = 0; i < count; ++i) {
        arrival += interArrival(generator) * 1000.0;
        const auto prompt = static_cast<std::uint32_t>(std::clamp(
            std::llround(promptDistribution(generator)), 1LL, 4096LL));
        const auto maxToken = static_cast<std::uint32_t>(std::clamp(
            std::llround(outputDistribution(generator)), 1LL, 1024LL));
        requests.push_back(makeRequest(i + 1, arrival, prompt, maxToken,
            static_cast<std::int32_t>(generator() % 5)));
    }
    return requests;
}

void testPoissonLongTailScenario(const std::filesystem::path &dataDirectory) {
    constexpr std::uint32_t requestCount = 2000;
    const Config cfg = CFG;
    std::vector<Request> requests =
        generatePoissonLongTail(requestCount, 20261130U);
    writeCsv(dataDirectory / "poisson_long_tail.csv", requests);

    std::uint64_t expectedTokens = 0;
    for(const Request &request : requests) {
        expectedTokens += request.MaxToken;
    }

    Nobatch scheduler;
    const Result result = scheduler.run(requests, cfg);
    checkCommonInvariants(requests, result, expectedTokens);
    require(result.goodrequires <= result.requires,
        "SLA-compliant count exceeds completed count");

    const BenchmarkStats &benchmark = result.benchmark;
    require(benchmark.OutputTokens.P99 >= 3.0 * benchmark.OutputTokens.P50,
        "generated workload is not long-tailed enough");

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[PASS] poisson-long-tail: requests=" << requestCount
              << ", seed=20261130, arrival_rate=2/s"
              << ", arrival_span=" << benchmark.ArrivalSpan << "ms\n";
    std::cout << "       prompt p50/p99/max="
              << benchmark.PromptTokens.P50 << '/'
              << benchmark.PromptTokens.P99 << '/'
              << benchmark.PromptTokens.Max
              << " tokens, output p50/p99/max="
              << benchmark.OutputTokens.P50 << '/'
              << benchmark.OutputTokens.P99 << '/'
              << benchmark.OutputTokens.Max << "\n";
    std::cout << "       ttft p50/p99=" << benchmark.TTFT.P50 << '/'
              << benchmark.TTFT.P99 << "ms, response p50/p99/max="
              << benchmark.Latency.P50 << '/'
              << benchmark.Latency.P99 << '/'
              << benchmark.Latency.Max << "ms\n";
    std::cout << "       wall=" << result.WallTime << "ms, tokens="
              << result.tokens << ", throughput=" << benchmark.Throughput
              << " req/s, SLA=" << benchmark.SlaPercent << "%\n";
}

void testExtremeScenario(const std::filesystem::path &dataDirectory) {
    const Config cfg {1, 1e-6, 0.0, 1e-6, 1.0, 1.0};

    std::vector<Request> empty;
    Nobatch scheduler;
    Result emptyResult = scheduler.run(empty, cfg);
    require(emptyResult.requires == 0 && emptyResult.tokens == 0,
        "empty workload produced work");
    require(emptyResult.Steps.empty() && near(emptyResult.WallTime, 0.0),
        "empty workload result is invalid");

    std::vector<Request> burst;
    constexpr std::uint32_t burstSize = 10000;
    burst.reserve(burstSize);
    for(std::uint32_t i = 0; i < burstSize; ++i) {
        burst.push_back(makeRequest(i + 1, 0.0, i % 33, 1));
    }
    writeCsv(dataDirectory / "extreme_burst.csv", burst);
    Result burstResult = scheduler.run(burst, cfg);
    checkCommonInvariants(burst, burstResult, burstSize);

    std::vector<Request> extremeLengths {
        makeRequest(1, 0.0, std::numeric_limits<std::uint32_t>::max(), 1),
        makeRequest(2, 0.0, 0, 100000),
        makeRequest(3, 0.0, 1, 0),
    };
    writeCsv(dataDirectory / "extreme_lengths.csv", extremeLengths);
    Result lengthResult = scheduler.run(extremeLengths, cfg);

    const double expectedMaxPromptTime =
        static_cast<double>(std::numeric_limits<std::uint32_t>::max()) * 1e-6;
    const double expectedWall =
        expectedMaxPromptTime + 100000.0 * cfg.BaseTime;
    require(near(lengthResult.WallTime, expectedWall),
        "extreme wall time is wrong");
    require(lengthResult.requires == 3, "extreme request count is wrong");
    require(lengthResult.tokens == 100001, "extreme token count is wrong");
    require(extremeLengths[0].Generated == 1 &&
        extremeLengths[1].Generated == 100000 &&
        extremeLengths[2].Generated == 0,
        "zero/large length handling is wrong");
    require(lengthResult.Steps.size() == 100001,
        "extreme prefill/decode step count is wrong");

    std::vector<Request> resetProbe {
        makeRequest(1, 0.0, 0, 32),
    };
    scheduler.run(resetProbe, cfg);
    Result resetResult = scheduler.run(empty, cfg);
    require(resetResult.Steps.empty(),
        "steps leaked between scheduler runs");

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[PASS] extreme: burst=" << burstSize
              << " at t=0, max_prompt=UINT32_MAX, decode=100000, "
                 "max_token=0, wall="
              << lengthResult.WallTime << "ms\n";
    std::cout << "       burst wall=" << burstResult.WallTime
              << "ms, steps=" << burstResult.Steps.size()
              << ", cross-run step reset=ok\n";
}

std::filesystem::path outputDirectory(int argc, char **argv) {
    if(argc > 1) {
        return argv[1];
    }
    return "build/test-data";
}

} // namespace

int main(int argc, char **argv) {
    try {
        const std::filesystem::path dataDirectory = outputDirectory(argc, argv);
        std::filesystem::create_directories(dataDirectory);

        testManualScenario(dataDirectory);
        testPoissonLongTailScenario(dataDirectory);
        testExtremeScenario(dataDirectory);

        std::cout << "All scenario tests passed. CSV data: "
                  << std::filesystem::absolute(dataDirectory) << '\n';
        return 0;
    } catch(const std::exception &error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
