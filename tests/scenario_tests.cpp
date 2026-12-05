#include "include/no_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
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
    std::uint32_t maxToken) {
    return {id, prompt, maxToken, 0, 0, 0, arrival, 0.0, 0.0, 0.0,
        ReqStat::Waiting, {}};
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

void writeCsv(const std::filesystem::path &path,
    const std::vector<Request> &requests) {
    std::ofstream output(path);
    require(output.good(), "cannot create " + path.string());
    output << "id,arrival,prompt_len,max_token\n";
    output << std::setprecision(17);
    for(const Request &request : requests) {
        output << request.id << ',' << request.Arrival << ','
               << request.PromptLen << ',' << request.MaxToken << '\n';
    }
}

void checkCommonInvariants(const std::vector<Request> &requests,
    const Result &result, std::uint64_t expectedTokens, const Config &cfg) {
    require(result.completed == requests.size(), "completed request count is wrong");
    require(result.tokens == expectedTokens, "generated token count is wrong");

    std::uint64_t expectedDecodeTokens = 0;
    std::uint64_t expectedPrefillTokens = 0;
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
            expectedDecodeTokens += request.MaxToken - 1;
        }
        if(request.MaxToken > 0) {
            expectedPrefillTokens +=
                request.PromptLen - request.CachedPrefixTokens;
        }
        if(i > 0) {
            require(requests[i - 1].Arrival <= request.Arrival,
                "requests are not sorted by arrival");
            require(requests[i - 1].Finish <= request.FirstToken + kEpsilon,
                "no-batch requests overlapped");
        }
    }

    std::uint64_t decodeTokens = 0;
    std::uint64_t prefillTokens = 0;
    std::uint64_t peakReservedKvBlocks = 0;
    for(const StepRes &step : result.Steps) {
        require(step.Times + kEpsilon >= step.PrefillTime,
            "step time is smaller than prefill time");
        require(step.Slots > 0 &&
            step.Slots <= static_cast<std::uint32_t>(cfg.MaxBatch),
            "step slot count is invalid");
        require(step.Active <= step.Slots,
            "active decode count exceeds slots");
        require(step.PrefillTokens <= cfg.MaxPrefillTokensPerStep,
            "prefill chunk exceeds configured limit");
        require(step.ReservedKvBlocks <= cfg.KvBlockCapacity,
            "reserved KV blocks exceed capacity");
        peakReservedKvBlocks = std::max(
            peakReservedKvBlocks, step.ReservedKvBlocks);
        if(step.Active == 0) {
            require(step.PrefillTokens > 0,
                "recorded an empty step");
        }
        decodeTokens += step.Active;
        prefillTokens += step.PrefillTokens;
    }
    require(decodeTokens == expectedDecodeTokens,
        "decoded token count is wrong");
    require(prefillTokens == expectedPrefillTokens,
        "prefilled token count is wrong");
    require(result.benchmark.PeakReservedKvBlocks == peakReservedKvBlocks,
        "peak reserved KV block accounting is wrong");

    const double lastFinish =
        requests.empty() ? 0.0 : requests.back().Finish;
    require(near(result.WallTime, lastFinish), "wall time is wrong");
    if(result.WallTime > 0) {
        require(near(result.benchmark.Goodput,
                1000.0 * result.goodrequires / result.WallTime),
            "goodput is wrong");
    }
}

void testManualScenario(const std::filesystem::path &dataDirectory) {
    const Config cfg = makeConfig(1, 2.0, 0.2);
    std::vector<Request> requests {
        makeRequest(40, 3000.0, 3, 2),
        makeRequest(10, 0.0, 2, 3),
        makeRequest(20, 1000.0, 1, 1),
        makeRequest(30, 1000.0, 1, 4),
    };
    writeCsv(dataDirectory / "manual.csv", requests);

    Nobatch scheduler;
    Result result = scheduler.run(requests, cfg);
    checkCommonInvariants(requests, result, 10, cfg);

    const std::uint64_t expectedOrder[] = {10, 20, 30, 40};
    const double expectedFirstToken[] = {0.4, 1000.2, 1000.4, 3000.6};
    const double expectedFinish[] = {4.4, 1000.2, 1006.4, 3002.6};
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
    require(near(result.WallTime, 3002.6), "manual wall time is wrong");
    require(result.goodrequires == 4, "manual SLA count is wrong");
    require(result.Steps.size() == 10, "manual step count is wrong");

    const BenchmarkStats &benchmark = result.benchmark;
    require(benchmark.PromptTokens.Samples == 4 &&
        benchmark.OutputTokens.Samples == 4 &&
        benchmark.TTFT.Samples == 4 && benchmark.ITL.Samples == 3 &&
        benchmark.DecodeWait.Samples == 3 &&
        benchmark.Latency.Samples == 4,
        "manual benchmark sample count is wrong");
    require(near(benchmark.PromptTokens.P50, 1.0) &&
        near(benchmark.PromptTokens.P99, 3.0),
        "manual prompt percentiles are wrong");
    require(near(benchmark.OutputTokens.P50, 2.0) &&
        near(benchmark.OutputTokens.P99, 4.0),
        "manual output percentiles are wrong");
    require(near(benchmark.TTFT.P99, 0.6) &&
        near(benchmark.ITL.P50, 2.0) &&
        near(benchmark.ITL.P99, 2.0) &&
        near(benchmark.DecodeWait.P99, 0.0) &&
        near(benchmark.Latency.P50, 2.6) &&
        near(benchmark.Latency.P99, 6.4),
        "manual latency percentiles are wrong");
    require(near(benchmark.ArrivalSpan, 3000.0) &&
        near(benchmark.Throughput, 4000.0 / 3002.6) &&
        near(benchmark.Goodput, 4000.0 / 3002.6) &&
        near(benchmark.GoodputPercent, 100.0) &&
        near(benchmark.SlaPercent, 100.0) &&
        near(benchmark.TTFTPercent, 100.0) &&
        near(benchmark.ITLPercent, 100.0),
        "manual aggregate benchmark is wrong");
    require(near(benchmark.PrefillTime, 1.4) &&
        near(benchmark.DecodeTime, 12.0) &&
        near(benchmark.BusyTime, 13.4) &&
        near(benchmark.PrefillPercent, 100.0 * 1.4 / 13.4) &&
        near(benchmark.PrefillWallPercent, 100.0 * 1.4 / 3002.6),
        "manual prefill statistics are wrong");

    std::cout << "[PASS] manual: 4 requests, 10 tokens, wall=3002.600 ms, "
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
        requests.push_back(makeRequest(i + 1, arrival, prompt, maxToken));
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
    checkCommonInvariants(requests, result, expectedTokens, cfg);
    require(result.goodrequires <= result.completed,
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
    const Config cfg = makeConfig(1, 1e-6, 1e-6, 1.0, 1.0,
        64, 2048, 1024);

    std::vector<Request> empty;
    Nobatch scheduler;
    Result emptyResult = scheduler.run(empty, cfg);
    require(emptyResult.completed == 0 && emptyResult.tokens == 0,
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
    checkCommonInvariants(burst, burstResult, burstSize, cfg);

    std::vector<Request> extremeLengths {
        makeRequest(1, 0.0, 0, 100000),
        makeRequest(2, 0.0, 1, 0),
    };
    writeCsv(dataDirectory / "extreme_lengths.csv", extremeLengths);
    Result lengthResult = scheduler.run(extremeLengths, cfg);

    const double expectedWall = 99999.0 * cfg.BaseTime;
    require(near(lengthResult.WallTime, expectedWall),
        "extreme wall time is wrong");
    require(lengthResult.completed == 2, "extreme request count is wrong");
    require(lengthResult.tokens == 100000, "extreme token count is wrong");
    require(extremeLengths[0].Generated == 100000 &&
        extremeLengths[1].Generated == 0,
        "zero/large length handling is wrong");
    require(lengthResult.Steps.size() == 99999,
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
              << " at t=0, decode=100000, max_token=0, wall="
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
