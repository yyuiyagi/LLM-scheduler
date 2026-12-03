#include "include/no_batch.hpp"
#include "include/queue_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kRequestCount = 2000;
constexpr std::uint32_t kSeed = 20261130;
constexpr std::uint32_t kPromptCap = 4096;
constexpr std::uint32_t kOutputCap = 1024;
constexpr double kMillisecondsPerSecond = 1000.0;
constexpr std::array<double, 6> kArrivalRates {
    0.25, 0.5, 1.0, 2.0, 4.0, 8.0,
};

struct BenchmarkSummary {
    double ArrivalRate {0};
    std::uint64_t Tokens {0};
    double ArrivalSpan {0};
    double PromptP50 {0};
    double PromptP99 {0};
    double OutputP50 {0};
    double OutputP99 {0};
    Result NoBatch;
    Result QueueBatch;
};

Request makeRequest(std::uint64_t id, double arrival, std::uint32_t prompt,
    std::uint32_t maxToken) {
    return {id, prompt, maxToken, 0, 0, arrival, 0.0, 0.0,
        ReqStat::Waiting, {}};
}

std::vector<Request> generateWorkload(double arrivalRate) {
    std::mt19937 generator(kSeed);
    std::exponential_distribution<double> interArrival(arrivalRate);
    std::lognormal_distribution<double> promptDistribution(
        std::log(512.0), 0.85);
    std::lognormal_distribution<double> outputDistribution(
        std::log(96.0), 1.35);

    std::vector<Request> requests;
    requests.reserve(kRequestCount);
    double arrival = 0.0;
    for(std::uint32_t i = 0; i < kRequestCount; ++i) {
        arrival += interArrival(generator) * kMillisecondsPerSecond;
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

std::string formatRate(double rate) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << rate;
    return output.str();
}

void writeWorkload(const std::filesystem::path &path,
    const std::vector<Request> &requests) {
    std::ofstream output(path);
    if(!output) {
        throw std::runtime_error("cannot create " + path.string());
    }
    output << "id,arrival_ms,prompt_len,max_token\n";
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
    const std::vector<Request> &requests, const Config &cfg) {
    std::uint64_t expectedTokens = 0;
    std::uint64_t expectedDecodeTokens = 0;
    std::uint64_t expectedPrefillTokens = 0;
    double expectedPrefillTime = 0;
    for(const Request &request : requests) {
        expectedTokens += request.MaxToken;
        if(request.MaxToken > 0) {
            expectedPrefillTokens += request.PromptLen;
            expectedPrefillTime += request.PromptLen * cfg.PrefillTime;
        }
        if(request.MaxToken > 1) {
            expectedDecodeTokens += request.MaxToken - 1;
        }
    }

    if(result.completed != requests.size()) {
        throw std::runtime_error(name + " did not complete all requests");
    }
    if(result.tokens != expectedTokens) {
        throw std::runtime_error(name + " produced an unexpected token count");
    }
    if(result.benchmark.TTFT.Samples != requests.size() ||
        result.benchmark.Latency.Samples != requests.size()) {
        throw std::runtime_error(name + " produced incomplete benchmark data");
    }

    std::uint64_t decodedTokens = 0;
    std::uint64_t prefillTokens = 0;
    double computedKvLoadTime = 0;
    double computedKvComputeTime = 0;
    std::uint64_t peakResidentKvBlocks = 0;
    for(const StepRes &step : result.Steps) {
        if(step.Times < 0) {
            throw std::runtime_error(name + " recorded negative step time");
        }
        if(step.PrefillTime < 0 || step.KvLoadTime < 0 ||
            step.KvComputeTime < 0 ||
            step.Times + 1e-9 < step.PrefillTime) {
            throw std::runtime_error(name + " recorded invalid cost breakdown");
        }
        if(cfg.KvBlockCapacity > 0 &&
            step.ResidentKvBlocks > cfg.KvBlockCapacity) {
            throw std::runtime_error(name + " exceeded KV block capacity");
        }
        computedKvLoadTime += step.KvLoadTime;
        computedKvComputeTime += step.KvComputeTime;
        peakResidentKvBlocks =
            std::max(peakResidentKvBlocks, step.ResidentKvBlocks);
        prefillTokens += step.PrefillTokens;
        if(step.Slots == 0 ||
            step.Slots > static_cast<std::uint32_t>(cfg.MaxBatch) ||
            step.Active > step.Slots) {
            throw std::runtime_error(name + " step slots are invalid");
        }
        if(step.Active == 0) {
            if(step.PrefillTokens == 0) {
                throw std::runtime_error(name + " recorded an empty step");
            }
            continue;
        }
        if(step.Active > static_cast<std::uint32_t>(cfg.MaxBatch)) {
            throw std::runtime_error(name + " exceeded MaxBatch");
        }
        decodedTokens += step.Active;
    }
    if(prefillTokens != expectedPrefillTokens) {
        throw std::runtime_error(name + " prefill token count is inconsistent");
    }
    if(decodedTokens != expectedDecodeTokens) {
        throw std::runtime_error(name + " decode step count is inconsistent");
    }
    const double timeScale = std::max(1.0, expectedPrefillTime);
    if(std::abs(result.benchmark.PrefillTime - expectedPrefillTime) >
        1e-9 * timeScale) {
        throw std::runtime_error(name + " prefill time is inconsistent");
    }
    if(std::abs(result.benchmark.KvLoadTime - computedKvLoadTime) >
            1e-9 * std::max(1.0, computedKvLoadTime) ||
        std::abs(result.benchmark.KvComputeTime - computedKvComputeTime) >
            1e-9 * std::max(1.0, computedKvComputeTime) ||
        result.benchmark.PeakResidentKvBlocks != peakResidentKvBlocks) {
        throw std::runtime_error(name + " KV benchmark accounting is inconsistent");
    }
}

double meanActiveBatch(const Result &result) {
    std::uint64_t active = 0;
    std::uint64_t decodeSteps = 0;
    for(const StepRes &step : result.Steps) {
        if(step.Active == 0) continue;
        active += step.Active;
        decodeSteps++;
    }
    return decodeSteps == 0 ? 0.0 :
        static_cast<double>(active) / static_cast<double>(decodeSteps);
}

std::uint64_t decodeStepCount(const Result &result) {
    return static_cast<std::uint64_t>(std::count_if(
        result.Steps.begin(), result.Steps.end(),
        [](const StepRes &step) { return step.Active > 0; }));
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
    std::cout << std::left << std::setw(12) << name
              << " wall=" << std::setw(12)
              << result.WallTime / kMillisecondsPerSecond
              << "s throughput=" << std::setw(9) << stats.Throughput
              << "req/s SLA=" << std::setw(8) << stats.SlaPercent
              << " TTFT p50/p95/p99=" << stats.TTFT.P50 << '/'
              << stats.TTFT.P95 << '/' << stats.TTFT.P99
              << "ms latency p50/p95/p99=" << stats.Latency.P50 << '/'
              << stats.Latency.P95 << '/' << stats.Latency.P99 << "ms\n";
    std::cout << std::left << std::setw(12) << ""
              << " prefill=" << stats.PrefillTime << "ms ("
              << stats.PrefillPercent << "% busy, "
              << stats.PrefillWallPercent << "% wall)"
              << " decode=" << stats.DecodeTime << "ms"
              << " kv_load=" << stats.KvLoadTime << "ms"
              << " kv_compute=" << stats.KvComputeTime << "ms"
              << " kv_work=" << stats.KvTimePercent << "%"
              << " kv_step_peak=" << stats.PeakDecodeKvBlocksPerStep
              << " blocks"
              << " kv_peak=" << stats.PeakResidentKvBlocks << '/'
              << stats.KvBlockCapacity << " blocks"
              << " prefill_chunks=" << stats.PrefillChunks
              << " preemptions=" << result.preemptions
              << " decode_rounds=" << decodeStepCount(result)
              << " mean_batch=" << meanActiveBatch(result)
              << " max_batch=" << maxActiveTokens(result)
              << '\n';
}

void writeSweepCsv(const std::filesystem::path &path,
    const std::vector<BenchmarkSummary> &summaries, const Config &cfg) {
    std::ofstream output(path);
    if(!output) {
        throw std::runtime_error("cannot create " + path.string());
    }
    output << "arrival_rate_req_s,requests,arrival_span_ms,total_tokens,"
              "prompt_p50,prompt_p99,output_p50,output_p99,"
              "no_batch_wall_ms,queue_batch_wall_ms,speedup,"
              "no_batch_throughput_req_s,queue_batch_throughput_req_s,"
              "no_batch_ttft_mean_ms,no_batch_ttft_p50_ms,"
              "no_batch_ttft_p95_ms,no_batch_ttft_p99_ms,"
              "queue_batch_ttft_mean_ms,queue_batch_ttft_p50_ms,"
              "queue_batch_ttft_p95_ms,queue_batch_ttft_p99_ms,"
              "no_batch_latency_mean_ms,no_batch_latency_p50_ms,"
              "no_batch_latency_p95_ms,no_batch_latency_p99_ms,"
              "queue_batch_latency_mean_ms,queue_batch_latency_p50_ms,"
              "queue_batch_latency_p95_ms,queue_batch_latency_p99_ms,"
              "no_batch_sla_percent,queue_batch_sla_percent,"
              "no_batch_prefill_ms,queue_batch_prefill_ms,"
              "no_batch_decode_ms,queue_batch_decode_ms,"
              "no_batch_prefill_percent,queue_batch_prefill_percent,"
              "no_batch_prefill_wall_percent,queue_batch_prefill_wall_percent,"
              "no_batch_decode_rounds,queue_batch_decode_rounds,"
              "no_batch_mean_batch,queue_batch_mean_batch,"
              "no_batch_max_batch,queue_batch_max_batch,"
              "no_batch_kv_load_ms,queue_batch_kv_load_ms,"
              "no_batch_kv_compute_ms,queue_batch_kv_compute_ms,"
              "no_batch_kv_time_percent,"
              "queue_batch_kv_time_percent,"
              "no_batch_peak_kv_blocks_per_step,"
              "queue_batch_peak_kv_blocks_per_step,"
              "no_batch_peak_kv_blocks,queue_batch_peak_kv_blocks,"
              "kv_block_size,kv_block_capacity,"
              "max_prefill_tokens_per_step,"
              "no_batch_prefill_chunks,queue_batch_prefill_chunks,"
              "no_batch_preemptions,queue_batch_preemptions,"
              "no_batch_rejected,queue_batch_rejected\n";
    output << std::fixed << std::setprecision(3);
    for(const BenchmarkSummary &summary : summaries) {
        const Result &noBatch = summary.NoBatch;
        const Result &queueBatch = summary.QueueBatch;
        output << summary.ArrivalRate << ',' << kRequestCount << ','
               << summary.ArrivalSpan << ',' << summary.Tokens << ','
               << summary.PromptP50 << ',' << summary.PromptP99 << ','
               << summary.OutputP50 << ',' << summary.OutputP99 << ','
               << noBatch.WallTime << ',' << queueBatch.WallTime << ','
               << noBatch.WallTime / queueBatch.WallTime << ','
               << noBatch.benchmark.Throughput << ','
               << queueBatch.benchmark.Throughput << ','
               << noBatch.benchmark.TTFT.Mean << ','
               << noBatch.benchmark.TTFT.P50 << ','
               << noBatch.benchmark.TTFT.P95 << ','
               << noBatch.benchmark.TTFT.P99 << ','
               << queueBatch.benchmark.TTFT.Mean << ','
               << queueBatch.benchmark.TTFT.P50 << ','
               << queueBatch.benchmark.TTFT.P95 << ','
               << queueBatch.benchmark.TTFT.P99 << ','
               << noBatch.benchmark.Latency.Mean << ','
               << noBatch.benchmark.Latency.P50 << ','
               << noBatch.benchmark.Latency.P95 << ','
               << noBatch.benchmark.Latency.P99 << ','
               << queueBatch.benchmark.Latency.Mean << ','
               << queueBatch.benchmark.Latency.P50 << ','
               << queueBatch.benchmark.Latency.P95 << ','
               << queueBatch.benchmark.Latency.P99 << ','
               << noBatch.benchmark.SlaPercent << ','
               << queueBatch.benchmark.SlaPercent << ','
               << noBatch.benchmark.PrefillTime << ','
               << queueBatch.benchmark.PrefillTime << ','
               << noBatch.benchmark.DecodeTime << ','
               << queueBatch.benchmark.DecodeTime << ','
               << noBatch.benchmark.PrefillPercent << ','
               << queueBatch.benchmark.PrefillPercent << ','
               << noBatch.benchmark.PrefillWallPercent << ','
               << queueBatch.benchmark.PrefillWallPercent << ','
               << decodeStepCount(noBatch) << ','
               << decodeStepCount(queueBatch) << ','
               << meanActiveBatch(noBatch) << ','
               << meanActiveBatch(queueBatch) << ','
               << maxActiveTokens(noBatch) << ','
               << maxActiveTokens(queueBatch) << ','
               << noBatch.benchmark.KvLoadTime << ','
               << queueBatch.benchmark.KvLoadTime << ','
               << noBatch.benchmark.KvComputeTime << ','
               << queueBatch.benchmark.KvComputeTime << ','
               << noBatch.benchmark.KvTimePercent << ','
               << queueBatch.benchmark.KvTimePercent << ','
               << noBatch.benchmark.PeakDecodeKvBlocksPerStep << ','
               << queueBatch.benchmark.PeakDecodeKvBlocksPerStep << ','
               << noBatch.benchmark.PeakResidentKvBlocks << ','
               << queueBatch.benchmark.PeakResidentKvBlocks << ','
               << queueBatch.benchmark.KvBlockSize << ','
               << queueBatch.benchmark.KvBlockCapacity << ','
               << cfg.MaxPrefillTokensPerStep << ','
               << noBatch.benchmark.PrefillChunks << ','
               << queueBatch.benchmark.PrefillChunks << ','
               << noBatch.preemptions << ','
               << queueBatch.preemptions << ','
               << noBatch.rejected << ','
               << queueBatch.rejected << '\n';
    }
}

std::string svgNumber(double value, int precision = 2) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(precision) << value;
    return output.str();
}

void writeSweepSvg(const std::filesystem::path &path,
    const std::vector<BenchmarkSummary> &summaries) {
    constexpr double left = 100.0;
    constexpr double right = 1040.0;
    constexpr double top = 90.0;
    constexpr double bottom = 540.0;

    double maxWallSeconds = 1.0;
    for(const BenchmarkSummary &summary : summaries) {
        maxWallSeconds = std::max({
            maxWallSeconds,
            summary.NoBatch.WallTime / kMillisecondsPerSecond,
            summary.QueueBatch.WallTime / kMillisecondsPerSecond,
        });
    }
    maxWallSeconds =
        std::ceil(maxWallSeconds / 1000.0) * 1000.0;

    std::ofstream output(path);
    if(!output) {
        throw std::runtime_error("cannot create " + path.string());
    }
    output << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1100\" "
              "height=\"650\" viewBox=\"0 0 1100 650\">\n";
    output << "<rect width=\"1100\" height=\"650\" fill=\"#f8fafc\"/>\n";
    output << "<text x=\"550\" y=\"38\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"24\" "
              "font-weight=\"700\" fill=\"#0f172a\">"
              "KV cache + chunked prefill: completion wall time</text>\n";
    output << "<text x=\"550\" y=\"64\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"14\" fill=\"#475569\">"
              "Poisson + long-tail, 2,000 requests, seed 20261130"
              "</text>\n";

    for(int i = 0; i <= 5; ++i) {
        const double fraction = static_cast<double>(i) / 5.0;
        const double y = bottom - fraction * (bottom - top);
        const double value = fraction * maxWallSeconds;
        output << "<line x1=\"" << left << "\" y1=\"" << y
               << "\" x2=\"" << right << "\" y2=\"" << y
               << "\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";
        output << "<text x=\"" << (left - 14.0) << "\" y=\"" << (y + 5.0)
               << "\" text-anchor=\"end\" font-family=\"sans-serif\" "
                  "font-size=\"13\" fill=\"#475569\">"
               << svgNumber(value, 0) << "</text>\n";
    }
    output << "<line x1=\"" << left << "\" y1=\"" << bottom
           << "\" x2=\"" << right << "\" y2=\"" << bottom
           << "\" stroke=\"#475569\" stroke-width=\"2\"/>\n";
    output << "<line x1=\"" << left << "\" y1=\"" << top
           << "\" x2=\"" << left << "\" y2=\"" << bottom
           << "\" stroke=\"#475569\" stroke-width=\"2\"/>\n";

    std::vector<double> xPositions;
    for(std::size_t i = 0; i < summaries.size(); ++i) {
        const double x = summaries.size() <= 1 ? left :
            left + static_cast<double>(i) *
                (right - left) / static_cast<double>(summaries.size() - 1);
        xPositions.push_back(x);
        output << "<line x1=\"" << x << "\" y1=\"" << bottom
               << "\" x2=\"" << x << "\" y2=\"" << (bottom + 7.0)
               << "\" stroke=\"#475569\" stroke-width=\"1\"/>\n";
        output << "<text x=\"" << x << "\" y=\"" << (bottom + 28.0)
               << "\" text-anchor=\"middle\" font-family=\"sans-serif\" "
                  "font-size=\"13\" fill=\"#334155\">"
               << summaries[i].ArrivalRate << "</text>\n";
    }

    const auto yForWall = [&](double wallMilliseconds) {
        return bottom -
            (wallMilliseconds / kMillisecondsPerSecond) /
                maxWallSeconds * (bottom - top);
    };
    const auto writeSeries = [&](const std::string &color, auto member) {
        std::ostringstream points;
        for(std::size_t i = 0; i < summaries.size(); ++i) {
            const double y = yForWall(
                (summaries[i].*member).WallTime);
            if(i != 0) points << ' ';
            points << xPositions[i] << ',' << y;
        }
        output << "<polyline points=\"" << points.str()
               << "\" fill=\"none\" stroke=\"" << color
               << "\" stroke-width=\"4\" stroke-linejoin=\"round\" "
                  "stroke-linecap=\"round\"/>\n";
        for(std::size_t i = 0; i < summaries.size(); ++i) {
            const double y = yForWall(
                (summaries[i].*member).WallTime);
            output << "<circle cx=\"" << xPositions[i] << "\" cy=\""
                   << y << "\" r=\"6\" fill=\"#f8fafc\" stroke=\""
                   << color << "\" stroke-width=\"3\"/>\n";
        }
    };

    writeSeries("#2563eb", &BenchmarkSummary::NoBatch);
    writeSeries("#dc2626", &BenchmarkSummary::QueueBatch);

    output << "<line x1=\"700\" y1=\"82\" x2=\"738\" y2=\"82\" "
              "stroke=\"#2563eb\" stroke-width=\"4\"/>\n";
    output << "<text x=\"748\" y=\"87\" font-family=\"sans-serif\" "
              "font-size=\"14\" fill=\"#0f172a\">No-batch</text>\n";
    output << "<line x1=\"850\" y1=\"82\" x2=\"888\" y2=\"82\" "
              "stroke=\"#dc2626\" stroke-width=\"4\"/>\n";
    output << "<text x=\"898\" y=\"87\" font-family=\"sans-serif\" "
              "font-size=\"14\" fill=\"#0f172a\">Queue-batch</text>\n";
    output << "<text x=\"570\" y=\"625\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"15\" fill=\"#334155\">"
              "Poisson arrival rate lambda (requests/second)</text>\n";
    output << "<text x=\"24\" y=\"315\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"15\" fill=\"#334155\" "
              "transform=\"rotate(-90 24 315)\">wall time (seconds)</text>\n";
    output << "</svg>\n";
}

} // namespace

int main(int argc, char **argv) {
    try {
        const std::filesystem::path dataDirectory =
            argc > 1 ? argv[1] : "build/benchmark";
        std::filesystem::create_directories(dataDirectory);

        const Config cfg = CFG;
        std::vector<BenchmarkSummary> summaries;
        summaries.reserve(kArrivalRates.size());
        Nobatch noBatch;
        QueueBatch queueBatch;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "config: max_batch=" << cfg.MaxBatch
                  << ", base_time=" << cfg.BaseTime << "ms"
                  << ", prefill_time=" << cfg.PrefillTime << "ms/token"
                  << ", kv_block_size=" << cfg.KvBlockSize
                  << " tokens, kv_capacity=" << cfg.KvBlockCapacity
                  << " blocks, max_prefill_tokens_per_step="
                  << cfg.MaxPrefillTokensPerStep
                  << ", kv_load=" << cfg.KvLoadTime << "ms/block"
                  << ", kv_compute=" << cfg.KvComputeTime << "ms/block"
                  << ", ttft_sla=" << cfg.TTFT << "ms"
                  << ", itl_sla=" << cfg.ITL << "ms\n";

        for(const double arrivalRate : kArrivalRates) {
            const std::vector<Request> requests =
                generateWorkload(arrivalRate);
            const std::string workloadName =
                "poisson_long_tail_lambda_" + formatRate(arrivalRate) +
                ".csv";
            writeWorkload(dataDirectory / workloadName, requests);

            BenchmarkSummary summary;
            summary.ArrivalRate = arrivalRate;
            summary.Tokens = std::accumulate(
                requests.begin(), requests.end(), std::uint64_t {0},
                [](std::uint64_t sum, const Request &request) {
                    return sum + request.MaxToken;
                });
            summary.NoBatch = runBenchmark(noBatch, requests, cfg);
            summary.QueueBatch = runBenchmark(queueBatch, requests, cfg);
            validateResult("no_batch lambda=" + formatRate(arrivalRate),
                summary.NoBatch, requests, cfg);
            validateResult("queue_batch lambda=" + formatRate(arrivalRate),
                summary.QueueBatch, requests, cfg);

            summary.ArrivalSpan =
                summary.NoBatch.benchmark.ArrivalSpan;
            summary.PromptP50 =
                summary.NoBatch.benchmark.PromptTokens.P50;
            summary.PromptP99 =
                summary.NoBatch.benchmark.PromptTokens.P99;
            summary.OutputP50 =
                summary.NoBatch.benchmark.OutputTokens.P50;
            summary.OutputP99 =
                summary.NoBatch.benchmark.OutputTokens.P99;
            summaries.push_back(std::move(summary));

            const BenchmarkSummary &current = summaries.back();
            std::cout << "\n[lambda=" << current.ArrivalRate
                      << " req/s] arrival_span=" << current.ArrivalSpan
                      << "ms tokens=" << current.Tokens
                      << " prompt_p50/p99=" << current.PromptP50 << '/'
                      << current.PromptP99 << " output_p50/p99="
                      << current.OutputP50 << '/' << current.OutputP99
                      << '\n';
            printMetrics("no_batch", current.NoBatch);
            printMetrics("queue_batch", current.QueueBatch);
            std::cout << " speedup="
                      << current.NoBatch.WallTime /
                            current.QueueBatch.WallTime
                      << "x\n";
        }

        writeSweepCsv(dataDirectory / "sweep.csv", summaries, cfg);
        writeSweepSvg(dataDirectory / "poisson_long_tail_sweep.svg",
            summaries);
        std::cout << "\nWrote sweep results to "
                  << std::filesystem::absolute(dataDirectory) << '\n';
        return 0;
    } catch(const std::exception &error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
