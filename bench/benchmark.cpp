#include "include/no_batch.hpp"
#include "include/queue_batch.hpp"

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

constexpr std::uint32_t kRequestCount = 2000;
constexpr std::uint32_t kSeed = 20261130;
constexpr double kArrivalRate = 0.5;
constexpr std::uint32_t kPromptCap = 4096;
constexpr std::uint32_t kOutputCap = 1024;

Request makeRequest(std::uint64_t id, double arrival, std::uint32_t prompt,
    std::uint32_t maxToken) {
    return {id, prompt, maxToken, 0, 0, arrival, 0.0, 0.0,
        ReqStat::Waiting};
}

std::vector<Request> generateWorkload() {
    std::mt19937 generator(kSeed);
    std::exponential_distribution<double> interArrival(kArrivalRate);
    std::lognormal_distribution<double> promptDistribution(
        std::log(512.0), 0.85);
    std::lognormal_distribution<double> outputDistribution(
        std::log(96.0), 1.35);

    std::vector<Request> requests;
    requests.reserve(kRequestCount);
    double arrival = 0.0;
    for(std::uint32_t i = 0; i < kRequestCount; ++i) {
        arrival += interArrival(generator);
        const auto prompt = static_cast<std::uint32_t>(std::clamp(
            std::llround(promptDistribution(generator)), 1LL,
            static_cast<long long>(kPromptCap)));
        const auto maxToken = static_cast<std::uint32_t>(std::clamp(
            std::llround(outputDistribution(generator)), 1LL,
            static_cast<long long>(kOutputCap)));
        requests.push_back(makeRequest(i + 1, arrival, prompt, maxToken));
    }
    return requests;
}

void writeWorkload(const std::filesystem::path &path,
    const std::vector<Request> &requests) {
    std::ofstream output(path);
    if(!output) {
        throw std::runtime_error("cannot create " + path.string());
    }
    output << "id,arrival,prompt_len,max_token\n";
    output << std::setprecision(17);
    for(const Request &request : requests) {
        output << request.id << ',' << request.Arrival << ','
               << request.PromptLen << ',' << request.MaxToken << '\n';
    }
}

template <typename Scheduler>
Result runBenchmark(Scheduler &scheduler,
    const std::vector<Request> &requests, const Config &cfg) {
    std::vector<Request> scheduled = requests;
    return scheduler.run(scheduled, cfg);
}

void validateResult(const std::string &name, const Result &result,
    std::uint64_t expectedRequests, std::uint64_t expectedTokens,
    const Config &cfg) {
    if(result.requires != expectedRequests) {
        throw std::runtime_error(name + " did not complete all requests");
    }
    if(result.tokens != expectedTokens) {
        throw std::runtime_error(name + " produced an unexpected token count");
    }
    if(result.benchmark.TTFT.Samples != expectedRequests ||
        result.benchmark.Latency.Samples != expectedRequests) {
        throw std::runtime_error(name + " produced incomplete benchmark data");
    }

    std::uint64_t decodedTokens = 0;
    for(const StepRes &step : result.Steps) {
        if(step.Active == 0) {
            throw std::runtime_error(name + " recorded an empty decode step");
        }
        if(step.Active > static_cast<std::uint32_t>(cfg.MaxBatch)) {
            throw std::runtime_error(name + " exceeded MaxBatch");
        }
        decodedTokens += step.Active;
    }
    if(decodedTokens + expectedRequests != expectedTokens) {
        throw std::runtime_error(name + " step token count is inconsistent");
    }
}

double meanActiveTokens(const Result &result) {
    if(result.Steps.empty()) return 0;
    const std::uint64_t active = std::accumulate(
        result.Steps.begin(), result.Steps.end(), std::uint64_t {0},
        [](std::uint64_t sum, const StepRes &step) {
            return sum + step.Active;
        });
    return static_cast<double>(active) /
        static_cast<double>(result.Steps.size());
}

std::uint32_t maxActiveTokens(const Result &result) {
    std::uint32_t maximum = 0;
    for(const StepRes &step : result.Steps) {
        maximum = std::max(maximum, step.Active);
    }
    return maximum;
}

void printMetrics(const std::string &name, const Result &result) {
    const BenchmarkStats &stats = result.benchmark;
    std::cout << std::left << std::setw(24) << name
              << " completed=" << std::setw(6) << result.requires
              << " wall=" << std::setw(11) << result.WallTime
              << " throughput=" << std::setw(10)
              << stats.Throughput
              << " SLA=" << stats.SlaPercent << "%\n";
    std::cout << std::left << std::setw(24) << ""
              << " TTFT(mean/P50/P95/P99)="
              << stats.TTFT.Mean << '/' << stats.TTFT.P50 << '/'
              << stats.TTFT.P95 << '/' << stats.TTFT.P99
              << " latency(mean/P50/P95/P99)="
              << stats.Latency.Mean << '/' << stats.Latency.P50 << '/'
              << stats.Latency.P95 << '/' << stats.Latency.P99 << '\n';
}

} // namespace

int main(int argc, char **argv) {
    try {
        const std::filesystem::path dataDirectory =
            argc > 1 ? argv[1] : "build/benchmark";
        std::filesystem::create_directories(dataDirectory);

        const Config cfg {16, 0.02, 0.0, 0.001, 10.0, 0.1};
        const std::vector<Request> requests = generateWorkload();
        writeWorkload(dataDirectory / "poisson_long_tail.csv", requests);

        Nobatch noBatch;
        QueueBatch queueBatch;
        const Result noBatchResult =
            runBenchmark(noBatch, requests, cfg);
        const Result queueBatchResult =
            runBenchmark(queueBatch, requests, cfg);
        const std::uint64_t expectedTokens = std::accumulate(
            requests.begin(), requests.end(), std::uint64_t {0},
            [](std::uint64_t sum, const Request &request) {
                return sum + request.MaxToken;
            });
        validateResult("no_batch", noBatchResult, requests.size(),
            expectedTokens, cfg);
        validateResult("queue_batch", queueBatchResult, requests.size(),
            expectedTokens, cfg);

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "workload: requests=" << kRequestCount
                  << ", seed=" << kSeed
                  << ", poisson_rate=" << kArrivalRate << "/s"
                  << ", arrival_span="
                  << noBatchResult.benchmark.ArrivalSpan
                  << ", tokens=" << noBatchResult.tokens
                  << ", prompt_p50/p99="
                  << noBatchResult.benchmark.PromptTokens.P50 << '/'
                  << noBatchResult.benchmark.PromptTokens.P99
                  << ", output_p50/p99="
                  << noBatchResult.benchmark.OutputTokens.P50 << '/'
                  << noBatchResult.benchmark.OutputTokens.P99 << '\n';
        std::cout << "config: max_batch=" << cfg.MaxBatch
                  << ", base_time=" << cfg.BaseTime
                  << ", prefill_time=" << cfg.PrefillTime
                  << ", ttft=" << cfg.TTFT
                  << ", itl=" << cfg.ITL << '\n';
        printMetrics("no_batch", noBatchResult);
        printMetrics("queue_batch", queueBatchResult);
        std::cout << std::left << std::setw(24) << ""
                  << " queue speedup="
                  << noBatchResult.WallTime / queueBatchResult.WallTime
                  << "x, decode rounds no_batch="
                  << noBatchResult.Steps.size()
                  << ", queue_batch=" << queueBatchResult.Steps.size()
                  << ", mean active queue_batch="
                  << meanActiveTokens(queueBatchResult)
                  << ", max active=" << maxActiveTokens(queueBatchResult)
                  << '\n';
        return 0;
    } catch(const std::exception &error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
