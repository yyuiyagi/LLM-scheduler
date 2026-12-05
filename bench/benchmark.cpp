#include "include/no_batch.hpp"
#include "include/one_prefill_batch.hpp"
#include "include/queue_batch.hpp"
#include "include/tuned_prefill_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kMillisecondsPerSecond = 1000.0;

struct WorkloadProfile {
    std::string Name;
    std::uint32_t RequestCount;
    std::uint32_t Seed;
    double PromptMedian;
    double PromptSigma;
    std::uint32_t PromptMin;
    std::uint32_t PromptMax;
    double OutputMedian;
    double OutputSigma;
    std::uint32_t OutputMin;
    std::uint32_t OutputMax;
    double PrefixCacheHitRate;
    std::vector<double> ArrivalRates;
    bool UseLongContextConfig {false};
};

const WorkloadProfile kChatWorkload {
    "chat", 2000, 20261130,
    512.0, 0.85, 1, 4096,
    96.0, 1.35, 1, 1024, 0.0,
    {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 12.0, 16.0},
};

const WorkloadProfile kChatCached70Workload {
    "chat_cached_70", 2000, 20261130,
    512.0, 0.85, 1, 4096,
    96.0, 1.35, 1, 1024, 0.70,
    {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 12.0, 16.0},
};

const WorkloadProfile kChatCached80Workload {
    "chat_cached_80", 2000, 20261130,
    512.0, 0.85, 1, 4096,
    96.0, 1.35, 1, 1024, 0.80,
    {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 12.0, 16.0},
};

const WorkloadProfile kLongContextWorkload {
    "long_context", 500, 20261203,
    8192.0, 0.80, 2048, 65536,
    512.0, 0.90, 128, 4096, 0.0,
    {0.25, 0.5, 1.0, 2.0, 4.0}, true,
};

const WorkloadProfile kLongContextCachedWorkload {
    "long_context_cached", 500, 20261203,
    8192.0, 0.80, 2048, 65536,
    512.0, 0.90, 128, 4096, 0.80,
    {0.25, 0.5, 1.0, 2.0, 4.0}, true,
};

const std::array<WorkloadProfile, 5> kWorkloads {
    kChatWorkload, kChatCached70Workload, kChatCached80Workload,
    kLongContextWorkload, kLongContextCachedWorkload,
};

struct BenchmarkSummary {
    std::string Workload;
    std::uint32_t Requests {0};
    double ArrivalRate {0};
    std::uint64_t Tokens {0};
    double ArrivalSpan {0};
    double PromptP50 {0};
    double PromptP99 {0};
    double OutputP50 {0};
    double OutputP99 {0};
    double CacheHitRate {0}; // configured target, before block alignment
    double RealizedCacheHitRate {0};
    Config Cfg;
    Result NoBatch;
    Result QueueBatch;
    Result OnePrefill;
    Result TunedPrefill;
};

struct OnePrefillVariant {
    std::string Name;
    OnePrefillOptions Options;
    bool DisableBackpressure {false};
    std::uint32_t MaxPrefillTokens {0}; // zero keeps the workload config
};

struct AblationSummary {
    std::string Workload;
    std::uint32_t Requests {0};
    double ArrivalRate {0};
    std::string Variant;
    Result Outcome;
};

Request makeRequest(std::uint64_t id, double arrival, std::uint32_t prompt,
    std::uint32_t maxToken, std::uint32_t cachedPrefixTokens = 0) {
    return {id, prompt, maxToken, 0, 0, cachedPrefixTokens, arrival,
        0.0, 0.0, 0.0, ReqStat::Waiting, {}};
}

std::vector<Request> generateWorkload(const WorkloadProfile &profile,
    double arrivalRate) {
    std::mt19937 generator(profile.Seed);
    std::exponential_distribution<double> interArrival(arrivalRate);
    std::lognormal_distribution<double> promptDistribution(
        std::log(profile.PromptMedian), profile.PromptSigma);
    std::lognormal_distribution<double> outputDistribution(
        std::log(profile.OutputMedian), profile.OutputSigma);

    std::vector<Request> requests;
    requests.reserve(profile.RequestCount);
    double arrival = 0.0;
    for(std::uint32_t i = 0; i < profile.RequestCount; ++i) {
        arrival += interArrival(generator) * kMillisecondsPerSecond;
        const auto prompt = static_cast<std::uint32_t>(std::clamp(
            std::llround(promptDistribution(generator)),
            static_cast<long long>(profile.PromptMin),
            static_cast<long long>(profile.PromptMax)));
        const auto maxToken = static_cast<std::uint32_t>(std::clamp(
            std::llround(outputDistribution(generator)),
            static_cast<long long>(profile.OutputMin),
            static_cast<long long>(profile.OutputMax)));
        const std::uint64_t cachedTarget =
            static_cast<std::uint64_t>(
                static_cast<double>(prompt) * profile.PrefixCacheHitRate);
        const auto cachedPrefixTokens = static_cast<std::uint32_t>(
            cachedTarget / CFG.KvBlockSize * CFG.KvBlockSize);
        requests.push_back(makeRequest(i + 1, arrival, prompt, maxToken,
            cachedPrefixTokens));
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
    output << "id,arrival_ms,prompt_len,max_token,cached_prefix_tokens\n";
    output << std::setprecision(17);
    for(const Request &request : requests) {
        output << request.id << ',' << request.Arrival << ','
               << request.PromptLen << ',' << request.MaxToken << ','
               << request.CachedPrefixTokens << '\n';
    }
}

template <typename Scheduler>
Result runBenchmark(Scheduler &scheduler,
    const std::vector<Request> &requests, const Config &cfg,
    std::vector<Request> &scheduled) {
    scheduled = requests;
    return scheduler.run(scheduled, cfg);
}

void validateResult(const std::string &name, const Result &result,
    const std::vector<Request> &requests, const Config &cfg) {
    std::uint64_t expectedTokens = 0;
    std::uint64_t expectedDecodeTokens = 0;
    std::uint64_t expectedPrefillTokens = 0;
    std::uint64_t expectedCompleted = 0;
    std::uint64_t expectedRejected = 0;
    std::uint64_t expectedItlSamples = 0;
    double expectedPrefillTime = 0;
    for(const Request &request : requests) {
        if(request.CachedPrefixTokens > request.PromptLen) {
            throw std::runtime_error(name + " cached prefix exceeds prompt");
        }
        if(request.Stat == ReqStat::Rejected) {
            ++expectedRejected;
            continue;
        }
        if(request.Stat != ReqStat::Finished) {
            throw std::runtime_error(name + " left a request unfinished");
        }
        ++expectedCompleted;
        expectedTokens += request.MaxToken;
        if(request.MaxToken > 0) {
            const std::uint32_t uncachedTokens =
                request.PromptLen - request.CachedPrefixTokens;
            expectedPrefillTokens += uncachedTokens;
            expectedPrefillTime += uncachedTokens * cfg.PrefillTime;
        }
        if(request.MaxToken > 1) {
            expectedDecodeTokens += request.MaxToken - 1;
            ++expectedItlSamples;
        }
    }

    if(result.completed != expectedCompleted ||
        result.rejected != expectedRejected ||
        expectedCompleted + expectedRejected != requests.size()) {
        throw std::runtime_error(name + " has inconsistent request outcomes");
    }
    if(result.tokens != expectedTokens) {
        throw std::runtime_error(name + " produced an unexpected token count");
    }
    if(result.benchmark.TTFT.Samples != expectedCompleted ||
        result.benchmark.Latency.Samples != expectedCompleted) {
        throw std::runtime_error(name + " produced incomplete benchmark data");
    }
    if(result.benchmark.ITL.Samples != expectedItlSamples) {
        throw std::runtime_error(name + " produced incomplete ITL data");
    }
    if(result.benchmark.DecodeWait.Samples != expectedItlSamples) {
        throw std::runtime_error(name + " produced incomplete decode-wait data");
    }

    std::uint64_t decodedTokens = 0;
    std::uint64_t prefillTokens = 0;
    double computedKvLoadTime = 0;
    double computedKvComputeTime = 0;
    std::uint64_t peakResidentKvBlocks = 0;
    std::uint64_t peakReservedKvBlocks = 0;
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
            (step.ResidentKvBlocks > cfg.KvBlockCapacity ||
             step.ReservedKvBlocks > cfg.KvBlockCapacity)) {
            throw std::runtime_error(name + " exceeded KV block capacity");
        }
        computedKvLoadTime += step.KvLoadTime;
        computedKvComputeTime += step.KvComputeTime;
        peakResidentKvBlocks =
            std::max(peakResidentKvBlocks, step.ResidentKvBlocks);
        peakReservedKvBlocks =
            std::max(peakReservedKvBlocks, step.ReservedKvBlocks);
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
        result.benchmark.PeakResidentKvBlocks != peakResidentKvBlocks ||
        result.benchmark.PeakReservedKvBlocks != peakReservedKvBlocks) {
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
              << "req/s goodput=" << std::setw(9) << stats.Goodput
              << "req/s GP_pass=" << std::setw(8)
              << stats.GoodputPercent << "% SLA=" << std::setw(8)
              << stats.SlaPercent
              << " TTFT_pass=" << stats.TTFTPercent
              << " ITL_pass=" << stats.ITLPercent
              << " TTFT p50/p95/p99=" << stats.TTFT.P50 << '/'
              << stats.TTFT.P95 << '/' << stats.TTFT.P99
              << "ms ITL p50/p95/p99=" << stats.ITL.P50 << '/'
              << stats.ITL.P95 << '/' << stats.ITL.P99
              << "ms decode_wait p50/p95/p99=" << stats.DecodeWait.P50 << '/'
              << stats.DecodeWait.P95 << '/' << stats.DecodeWait.P99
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
              << " kv_reserved_peak=" << stats.PeakReservedKvBlocks << '/'
              << stats.KvBlockCapacity << " blocks"
              << " prefill_chunks=" << stats.PrefillChunks
              << " preemptions=" << result.preemptions
              << " rejected=" << result.rejected
              << " decode_rounds=" << decodeStepCount(result)
              << " mean_batch=" << meanActiveBatch(result)
              << " max_batch=" << maxActiveTokens(result)
              << '\n';
}

void writeSweepCsv(const std::filesystem::path &path,
    const std::vector<BenchmarkSummary> &summaries) {
    std::ofstream output(path);
    if(!output) {
        throw std::runtime_error("cannot create " + path.string());
    }
    output << "workload,prefix_cache_hit_rate,"
              "realized_prefix_cache_hit_rate,arrival_rate_req_s,"
              "requests,arrival_span_ms,total_tokens,"
              "prompt_p50,prompt_p99,output_p50,output_p99,"
              "no_batch_wall_ms,queue_batch_wall_ms,speedup,"
              "no_batch_throughput_req_s,queue_batch_throughput_req_s,"
              "no_batch_goodput_req_s,queue_batch_goodput_req_s,"
              "no_batch_goodput_percent,queue_batch_goodput_percent,"
              "no_batch_ttft_mean_ms,no_batch_ttft_p50_ms,"
              "no_batch_ttft_p95_ms,no_batch_ttft_p99_ms,"
              "queue_batch_ttft_mean_ms,queue_batch_ttft_p50_ms,"
              "queue_batch_ttft_p95_ms,queue_batch_ttft_p99_ms,"
              "no_batch_itl_mean_ms,no_batch_itl_p50_ms,"
              "no_batch_itl_p95_ms,no_batch_itl_p99_ms,"
              "queue_batch_itl_mean_ms,queue_batch_itl_p50_ms,"
              "queue_batch_itl_p95_ms,queue_batch_itl_p99_ms,"
              "queue_batch_decode_wait_mean_ms,"
              "queue_batch_decode_wait_p50_ms,"
              "queue_batch_decode_wait_p95_ms,"
              "queue_batch_decode_wait_p99_ms,"
              "no_batch_latency_mean_ms,no_batch_latency_p50_ms,"
              "no_batch_latency_p95_ms,no_batch_latency_p99_ms,"
              "queue_batch_latency_mean_ms,queue_batch_latency_p50_ms,"
              "queue_batch_latency_p95_ms,queue_batch_latency_p99_ms,"
              "no_batch_sla_percent,queue_batch_sla_percent,"
              "no_batch_ttft_pass_percent,queue_batch_ttft_pass_percent,"
              "no_batch_itl_pass_percent,queue_batch_itl_pass_percent,"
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
              "no_batch_peak_reserved_kv_blocks,"
              "queue_batch_peak_reserved_kv_blocks,"
              "kv_block_size,kv_block_capacity,"
              "max_prefill_tokens_per_step,max_waiting_requests,"
              "ttft_sla_ms,itl_sla_ms,"
              "ttft_safety_margin_ms,"
              "prefill_length_penalty_ms_per_token,"
              "no_batch_prefill_chunks,queue_batch_prefill_chunks,"
              "no_batch_preemptions,queue_batch_preemptions,"
              "no_batch_rejected,queue_batch_rejected,"
              "one_prefill_wall_ms,one_prefill_speedup_vs_queue,"
              "one_prefill_throughput_req_s,"
              "one_prefill_goodput_req_s,"
              "one_prefill_goodput_percent,"
              "one_prefill_ttft_mean_ms,one_prefill_ttft_p50_ms,"
              "one_prefill_ttft_p95_ms,one_prefill_ttft_p99_ms,"
              "one_prefill_itl_mean_ms,one_prefill_itl_p50_ms,"
              "one_prefill_itl_p95_ms,one_prefill_itl_p99_ms,"
              "one_prefill_decode_wait_mean_ms,"
              "one_prefill_decode_wait_p50_ms,"
              "one_prefill_decode_wait_p95_ms,"
              "one_prefill_decode_wait_p99_ms,"
              "one_prefill_latency_mean_ms,"
              "one_prefill_latency_p50_ms,"
              "one_prefill_latency_p95_ms,"
              "one_prefill_latency_p99_ms,"
              "one_prefill_sla_percent,"
              "one_prefill_ttft_pass_percent,"
              "one_prefill_itl_pass_percent,"
              "one_prefill_prefill_ms,one_prefill_decode_ms,"
              "one_prefill_prefill_percent,"
              "one_prefill_prefill_wall_percent,"
              "one_prefill_decode_rounds,"
              "one_prefill_mean_batch,one_prefill_max_batch,"
              "one_prefill_kv_load_ms,one_prefill_kv_compute_ms,"
              "one_prefill_kv_time_percent,"
              "one_prefill_peak_kv_blocks_per_step,"
              "one_prefill_peak_kv_blocks,"
              "one_prefill_peak_reserved_kv_blocks,"
              "one_prefill_prefill_chunks,"
              "one_prefill_preemptions,one_prefill_rejected,"
              "tuned_prefill_wall_ms,tuned_prefill_goodput_req_s,"
              "tuned_prefill_goodput_percent,tuned_prefill_sla_percent,"
              "tuned_prefill_ttft_p99_ms,tuned_prefill_itl_p99_ms,"
              "tuned_prefill_decode_wait_p99_ms,"
              "tuned_prefill_ttft_pass_percent,"
              "tuned_prefill_itl_pass_percent,"
              "tuned_prefill_rejected\n";
    output << std::fixed << std::setprecision(3);
    for(const BenchmarkSummary &summary : summaries) {
        const Result &noBatch = summary.NoBatch;
        const Result &queueBatch = summary.QueueBatch;
        const Result &onePrefill = summary.OnePrefill;
        const Result &tunedPrefill = summary.TunedPrefill;
        output << summary.Workload << ',' << summary.CacheHitRate << ','
               << summary.RealizedCacheHitRate << ','
               << summary.ArrivalRate << ',' << summary.Requests << ','
               << summary.ArrivalSpan << ',' << summary.Tokens << ','
               << summary.PromptP50 << ',' << summary.PromptP99 << ','
               << summary.OutputP50 << ',' << summary.OutputP99 << ','
               << noBatch.WallTime << ',' << queueBatch.WallTime << ','
               << noBatch.WallTime / queueBatch.WallTime << ','
               << noBatch.benchmark.Throughput << ','
               << queueBatch.benchmark.Throughput << ','
               << noBatch.benchmark.Goodput << ','
               << queueBatch.benchmark.Goodput << ','
               << noBatch.benchmark.GoodputPercent << ','
               << queueBatch.benchmark.GoodputPercent << ','
               << noBatch.benchmark.TTFT.Mean << ','
               << noBatch.benchmark.TTFT.P50 << ','
               << noBatch.benchmark.TTFT.P95 << ','
               << noBatch.benchmark.TTFT.P99 << ','
               << queueBatch.benchmark.TTFT.Mean << ','
               << queueBatch.benchmark.TTFT.P50 << ','
               << queueBatch.benchmark.TTFT.P95 << ','
               << queueBatch.benchmark.TTFT.P99 << ','
               << noBatch.benchmark.ITL.Mean << ','
               << noBatch.benchmark.ITL.P50 << ','
               << noBatch.benchmark.ITL.P95 << ','
               << noBatch.benchmark.ITL.P99 << ','
               << queueBatch.benchmark.ITL.Mean << ','
               << queueBatch.benchmark.ITL.P50 << ','
               << queueBatch.benchmark.ITL.P95 << ','
               << queueBatch.benchmark.ITL.P99 << ','
               << queueBatch.benchmark.DecodeWait.Mean << ','
               << queueBatch.benchmark.DecodeWait.P50 << ','
               << queueBatch.benchmark.DecodeWait.P95 << ','
               << queueBatch.benchmark.DecodeWait.P99 << ','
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
               << noBatch.benchmark.TTFTPercent << ','
               << queueBatch.benchmark.TTFTPercent << ','
               << noBatch.benchmark.ITLPercent << ','
               << queueBatch.benchmark.ITLPercent << ','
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
               << noBatch.benchmark.PeakReservedKvBlocks << ','
               << queueBatch.benchmark.PeakReservedKvBlocks << ','
               << queueBatch.benchmark.KvBlockSize << ','
               << queueBatch.benchmark.KvBlockCapacity << ','
               << summary.Cfg.MaxPrefillTokensPerStep << ','
               << summary.Cfg.MaxWaitingRequests << ','
               << summary.Cfg.TTFT << ','
               << summary.Cfg.ITL << ','
               << summary.Cfg.TTFTSafetyMargin << ','
               << summary.Cfg.PrefillLengthPenalty << ','
               << noBatch.benchmark.PrefillChunks << ','
               << queueBatch.benchmark.PrefillChunks << ','
               << noBatch.preemptions << ','
               << queueBatch.preemptions << ','
               << noBatch.rejected << ','
               << queueBatch.rejected << ','
               << onePrefill.WallTime << ','
               << queueBatch.WallTime / onePrefill.WallTime << ','
               << onePrefill.benchmark.Throughput << ','
               << onePrefill.benchmark.Goodput << ','
               << onePrefill.benchmark.GoodputPercent << ','
               << onePrefill.benchmark.TTFT.Mean << ','
               << onePrefill.benchmark.TTFT.P50 << ','
               << onePrefill.benchmark.TTFT.P95 << ','
               << onePrefill.benchmark.TTFT.P99 << ','
               << onePrefill.benchmark.ITL.Mean << ','
               << onePrefill.benchmark.ITL.P50 << ','
               << onePrefill.benchmark.ITL.P95 << ','
               << onePrefill.benchmark.ITL.P99 << ','
               << onePrefill.benchmark.DecodeWait.Mean << ','
               << onePrefill.benchmark.DecodeWait.P50 << ','
               << onePrefill.benchmark.DecodeWait.P95 << ','
               << onePrefill.benchmark.DecodeWait.P99 << ','
               << onePrefill.benchmark.Latency.Mean << ','
               << onePrefill.benchmark.Latency.P50 << ','
               << onePrefill.benchmark.Latency.P95 << ','
               << onePrefill.benchmark.Latency.P99 << ','
               << onePrefill.benchmark.SlaPercent << ','
               << onePrefill.benchmark.TTFTPercent << ','
               << onePrefill.benchmark.ITLPercent << ','
               << onePrefill.benchmark.PrefillTime << ','
               << onePrefill.benchmark.DecodeTime << ','
               << onePrefill.benchmark.PrefillPercent << ','
               << onePrefill.benchmark.PrefillWallPercent << ','
               << decodeStepCount(onePrefill) << ','
               << meanActiveBatch(onePrefill) << ','
               << maxActiveTokens(onePrefill) << ','
               << onePrefill.benchmark.KvLoadTime << ','
               << onePrefill.benchmark.KvComputeTime << ','
               << onePrefill.benchmark.KvTimePercent << ','
               << onePrefill.benchmark.PeakDecodeKvBlocksPerStep << ','
               << onePrefill.benchmark.PeakResidentKvBlocks << ','
               << onePrefill.benchmark.PeakReservedKvBlocks << ','
               << onePrefill.benchmark.PrefillChunks << ','
               << onePrefill.preemptions << ','
               << onePrefill.rejected << ','
               << tunedPrefill.WallTime << ','
               << tunedPrefill.benchmark.Goodput << ','
               << tunedPrefill.benchmark.GoodputPercent << ','
               << tunedPrefill.benchmark.SlaPercent << ','
               << tunedPrefill.benchmark.TTFT.P99 << ','
               << tunedPrefill.benchmark.ITL.P99 << ','
               << tunedPrefill.benchmark.DecodeWait.P99 << ','
               << tunedPrefill.benchmark.TTFTPercent << ','
               << tunedPrefill.benchmark.ITLPercent << ','
               << tunedPrefill.rejected << '\n';
    }
}

std::string svgNumber(double value, int precision = 2) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(precision) << value;
    return output.str();
}

void writeSweepSvg(const std::filesystem::path &path,
    const std::vector<BenchmarkSummary> &summaries, bool percentage) {
    constexpr double left = 100.0;
    constexpr double right = 1040.0;
    constexpr double top = 90.0;
    constexpr double bottom = 540.0;

    double maxValue = 1.0;
    if(percentage) {
        maxValue = 100.0;
    }
    else {
        for(const BenchmarkSummary &summary : summaries) {
            maxValue = std::max({
                maxValue,
                summary.NoBatch.benchmark.Goodput,
                summary.QueueBatch.benchmark.Goodput,
                summary.OnePrefill.benchmark.Goodput,
                summary.TunedPrefill.benchmark.Goodput,
            });
        }
        maxValue = std::ceil(maxValue);
    }

    std::ofstream output(path);
    if(!output) {
        throw std::runtime_error("cannot create " + path.string());
    }
    const BenchmarkSummary &first = summaries.front();
    output << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1100\" "
              "height=\"650\" viewBox=\"0 0 1100 650\">\n";
    output << "<rect width=\"1100\" height=\"650\" fill=\"#f8fafc\"/>\n";
    output << "<text x=\"550\" y=\"38\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"24\" "
              "font-weight=\"700\" fill=\"#0f172a\">"
              "KV cache + chunked prefill: SLA "
           << (percentage ? "goodput percentage" : "goodput")
           << "</text>\n";
    output << "<text x=\"550\" y=\"64\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"14\" fill=\"#475569\">"
           << first.Workload << ", " << first.Requests << " requests, "
           << "cache_hit=" << first.CacheHitRate
           << "</text>\n";

    for(int i = 0; i <= 5; ++i) {
        const double fraction = static_cast<double>(i) / 5.0;
        const double y = bottom - fraction * (bottom - top);
        const double value = fraction * maxValue;
        output << "<line x1=\"" << left << "\" y1=\"" << y
               << "\" x2=\"" << right << "\" y2=\"" << y
               << "\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";
        output << "<text x=\"" << (left - 14.0) << "\" y=\"" << (y + 5.0)
               << "\" text-anchor=\"end\" font-family=\"sans-serif\" "
                  "font-size=\"13\" fill=\"#475569\">"
               << svgNumber(value, percentage ? 0 : 2)
               << (percentage ? "%" : "") << "</text>\n";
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

    const auto metric = [percentage](const Result &result) {
        return percentage ? result.benchmark.GoodputPercent :
            result.benchmark.Goodput;
    };
    const auto yForValue = [&](double value) {
        return bottom - value / maxValue * (bottom - top);
    };
    const auto writeSeries = [&](const std::string &color, auto member) {
        std::ostringstream points;
        for(std::size_t i = 0; i < summaries.size(); ++i) {
            const double y = yForValue(metric(summaries[i].*member));
            if(i != 0) points << ' ';
            points << xPositions[i] << ',' << y;
        }
        output << "<polyline points=\"" << points.str()
               << "\" fill=\"none\" stroke=\"" << color
               << "\" stroke-width=\"4\" stroke-linejoin=\"round\" "
                  "stroke-linecap=\"round\"/>\n";
        for(std::size_t i = 0; i < summaries.size(); ++i) {
            const double y = yForValue(metric(summaries[i].*member));
            output << "<circle cx=\"" << xPositions[i] << "\" cy=\""
                   << y << "\" r=\"6\" fill=\"#f8fafc\" stroke=\""
                   << color << "\" stroke-width=\"3\"/>\n";
        }
    };

    writeSeries("#2563eb", &BenchmarkSummary::NoBatch);
    writeSeries("#dc2626", &BenchmarkSummary::QueueBatch);
    writeSeries("#16a34a", &BenchmarkSummary::OnePrefill);
    writeSeries("#7c3aed", &BenchmarkSummary::TunedPrefill);

    output << "<line x1=\"430\" y1=\"82\" x2=\"468\" y2=\"82\" "
              "stroke=\"#2563eb\" stroke-width=\"4\"/>\n";
    output << "<text x=\"478\" y=\"87\" font-family=\"sans-serif\" "
              "font-size=\"14\" fill=\"#0f172a\">No-batch</text>\n";
    output << "<line x1=\"565\" y1=\"82\" x2=\"603\" y2=\"82\" "
              "stroke=\"#dc2626\" stroke-width=\"4\"/>\n";
    output << "<text x=\"613\" y=\"87\" font-family=\"sans-serif\" "
              "font-size=\"14\" fill=\"#0f172a\">Queue-batch</text>\n";
    output << "<line x1=\"720\" y1=\"82\" x2=\"758\" y2=\"82\" "
              "stroke=\"#16a34a\" stroke-width=\"4\"/>\n";
    output << "<text x=\"768\" y=\"87\" font-family=\"sans-serif\" "
              "font-size=\"14\" fill=\"#0f172a\">One-prefill</text>\n";
    output << "<line x1=\"875\" y1=\"82\" x2=\"913\" y2=\"82\" "
              "stroke=\"#7c3aed\" stroke-width=\"4\"/>\n";
    output << "<text x=\"923\" y=\"87\" font-family=\"sans-serif\" "
              "font-size=\"14\" fill=\"#0f172a\">Tuned</text>\n";
    output << "<text x=\"570\" y=\"625\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"15\" fill=\"#334155\">"
              "Poisson arrival rate lambda (requests/second)</text>\n";
    output << "<text x=\"24\" y=\"315\" text-anchor=\"middle\" "
              "font-family=\"sans-serif\" font-size=\"15\" fill=\"#334155\" "
              "transform=\"rotate(-90 24 315)\">"
           << (percentage ? "SLA goodput percentage (%)" :
               "SLA goodput (requests/second)")
           << "</text>\n";
    output << "</svg>\n";
}

const std::array<OnePrefillVariant, 9> kOnePrefillVariants {{
    {"full_256", {}, false, 256},
    {"full_512", {}, false, 512},
    {"full_1024", {}, false, 1024},
    {"without_reserved_slot",
        OnePrefillOptions{.ReservePrefillSlot = false}, false, 256},
    {"without_waiting_backpressure", {}, true, 256},
    {"without_slack_priority",
        OnePrefillOptions{.UseSlackPriority = false}, false, 256},
    {"without_length_penalty",
        OnePrefillOptions{.UseLengthPenalty = false}, false, 256},
    {"without_ttft_reject",
        OnePrefillOptions{.RejectInfeasibleTTFT = false}, false, 256},
    {"without_prefill_pin",
        OnePrefillOptions{.PinSelectedPrefill = false}, false, 256},
}};

bool IsAblationCase(const WorkloadProfile &profile, double arrivalRate) {
    const bool hotChat = (profile.Name == "chat_cached_70" ||
        profile.Name == "chat_cached_80") &&
        (arrivalRate == 10.0 || arrivalRate == 12.0);
    return hotChat;
}

void writeAblationCsv(const std::filesystem::path &path,
    const std::vector<AblationSummary> &summaries) {
    std::ofstream output(path);
    if(!output) {
        throw std::runtime_error("cannot create " + path.string());
    }
    output << "workload,requests,arrival_rate_req_s,variant,"
              "goodput_req_s,goodput_percent,sla_percent,"
              "ttft_p99_ms,itl_p99_ms,decode_wait_p99_ms,"
              "ttft_pass_percent,itl_pass_percent,"
              "wall_ms,throughput_req_s,rejected,"
              "mean_batch,max_batch\n";
    output << std::fixed << std::setprecision(3);
    for(const AblationSummary &summary : summaries) {
        const Result &result = summary.Outcome;
        output << summary.Workload << ',' << summary.Requests << ','
               << summary.ArrivalRate << ','
               << summary.Variant << ','
               << result.benchmark.Goodput << ','
               << result.benchmark.GoodputPercent << ','
               << result.benchmark.SlaPercent << ','
               << result.benchmark.TTFT.P99 << ','
               << result.benchmark.ITL.P99 << ','
               << result.benchmark.DecodeWait.P99 << ','
               << result.benchmark.TTFTPercent << ','
               << result.benchmark.ITLPercent << ','
               << result.WallTime << ','
               << result.benchmark.Throughput << ','
               << result.rejected << ','
               << meanActiveBatch(result) << ','
               << maxActiveTokens(result) << '\n';
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        const std::filesystem::path dataDirectory =
            argc > 1 ? argv[1] : "build/benchmark";
        std::filesystem::create_directories(dataDirectory);

        Config chatCfg = CFG;
        Config longContextCfg = LONG_CONTEXT_CFG;
        if(argc > 2) {
            chatCfg.MaxWaitingRequests =
                static_cast<std::uint32_t>(std::stoul(argv[2]));
            longContextCfg.MaxWaitingRequests = chatCfg.MaxWaitingRequests;
        }
        const std::string ablationFilter =
            argc > 3 ? argv[3] : std::string {};
        if(!ablationFilter.empty()) {
            std::vector<AblationSummary> ablations;
            for(const WorkloadProfile &profile : kWorkloads) {
                const Config cfg = profile.UseLongContextConfig ?
                    longContextCfg : chatCfg;
                for(const double arrivalRate : profile.ArrivalRates) {
                    if(!IsAblationCase(profile, arrivalRate)) continue;
                    std::vector<Request> input =
                        generateWorkload(profile, arrivalRate);
                    input.resize(std::min<std::size_t>(500, input.size()));

                    for(const OnePrefillVariant &variant :
                        kOnePrefillVariants) {
                        if(variant.Name != ablationFilter) continue;
                        Config variantCfg = cfg;
                        if(variant.MaxPrefillTokens > 0) {
                            variantCfg.MaxPrefillTokensPerStep =
                                variant.MaxPrefillTokens;
                        }
                        if(variant.DisableBackpressure) {
                            variantCfg.MaxWaitingRequests =
                                std::numeric_limits<std::uint32_t>::max();
                        }

                        OnePrefill scheduler(variant.Options);
                        std::vector<Request> scheduled;
                        std::cerr << "running ablation " << profile.Name
                                  << " lambda=" << arrivalRate
                                  << " variant=" << variant.Name << '\n';
                        Result outcome = runBenchmark(
                            scheduler, input, variantCfg, scheduled);
                        validateResult(profile.Name + "/" + variant.Name +
                                " lambda=" + formatRate(arrivalRate),
                            outcome, scheduled, variantCfg);
                        ablations.push_back({profile.Name,
                            static_cast<std::uint32_t>(input.size()),
                            arrivalRate, variant.Name, std::move(outcome)});
                    }
                }
            }
            writeAblationCsv(
                dataDirectory / "one_prefill_ablation.csv", ablations);
            std::cout << "Wrote ablation results to "
                      << std::filesystem::absolute(dataDirectory) << '\n';
            return 0;
        }

        std::vector<BenchmarkSummary> summaries;
        std::vector<AblationSummary> ablations;
        Nobatch noBatch;
        QueueBatch queueBatch;
        OnePrefill onePrefill;
        TunedPrefill tunedPrefill;

        std::cout << std::fixed << std::setprecision(3);
        const auto printConfig = [](const std::string &name,
                                        const Config &cfg) {
            std::cout << "config[" << name << "]: max_batch="
                      << cfg.MaxBatch
                      << ", base_time=" << cfg.BaseTime << "ms"
                      << ", prefill_time=" << cfg.PrefillTime << "ms/token"
                      << ", kv_block_size=" << cfg.KvBlockSize
                      << " tokens, kv_capacity=" << cfg.KvBlockCapacity
                      << " blocks, max_prefill_tokens_per_step="
                      << cfg.MaxPrefillTokensPerStep
                      << ", max_waiting_requests=" << cfg.MaxWaitingRequests
                      << ", ttft_safety_margin=" << cfg.TTFTSafetyMargin
                      << "ms, prefill_length_penalty="
                      << cfg.PrefillLengthPenalty << "ms/token"
                      << ", kv_load=" << cfg.KvLoadTime << "ms/block"
                      << ", kv_compute=" << cfg.KvComputeTime << "ms/block"
                      << ", ttft_sla=" << cfg.TTFT << "ms"
                      << ", itl_sla=" << cfg.ITL << "ms\n";
        };
        printConfig("chat", chatCfg);
        printConfig("long_context", longContextCfg);

        for(const WorkloadProfile &profile : kWorkloads) {
            const Config cfg = profile.UseLongContextConfig ?
                longContextCfg : chatCfg;
            std::vector<BenchmarkSummary> profileSummaries;
            profileSummaries.reserve(profile.ArrivalRates.size());

            std::cout << "\n=== workload=" << profile.Name
                      << ", requests=" << profile.RequestCount << " ===\n";
            for(const double arrivalRate : profile.ArrivalRates) {
                const std::vector<Request> requests =
                    generateWorkload(profile, arrivalRate);
                const std::string workloadName =
                    profile.Name + "_lambda_" + formatRate(arrivalRate) +
                    ".csv";
                writeWorkload(dataDirectory / workloadName, requests);

                BenchmarkSummary summary;
                summary.Workload = profile.Name;
                summary.Requests = profile.RequestCount;
                summary.CacheHitRate = profile.PrefixCacheHitRate;
                summary.Cfg = cfg;
                summary.ArrivalRate = arrivalRate;
                std::uint64_t promptTokenSum = 0;
                std::uint64_t cachedPrefixTokenSum = 0;
                for(const Request &request : requests) {
                    promptTokenSum += request.PromptLen;
                    cachedPrefixTokenSum += request.CachedPrefixTokens;
                }
                if(promptTokenSum > 0) {
                    summary.RealizedCacheHitRate =
                        100.0 * static_cast<double>(cachedPrefixTokenSum) /
                        static_cast<double>(promptTokenSum);
                }
                summary.Tokens = std::accumulate(
                    requests.begin(), requests.end(), std::uint64_t {0},
                    [](std::uint64_t sum, const Request &request) {
                        return sum + request.MaxToken;
                    });
                std::vector<Request> noBatchRequests;
                std::vector<Request> queueBatchRequests;
                std::vector<Request> onePrefillRequests;
                std::vector<Request> tunedPrefillRequests;
                summary.NoBatch = runBenchmark(
                    noBatch, requests, cfg, noBatchRequests);
                summary.QueueBatch = runBenchmark(
                    queueBatch, requests, cfg, queueBatchRequests);
                summary.OnePrefill = runBenchmark(
                    onePrefill, requests, cfg, onePrefillRequests);
                summary.TunedPrefill = runBenchmark(
                    tunedPrefill, requests, cfg, tunedPrefillRequests);
                validateResult(profile.Name + "/no_batch lambda=" +
                        formatRate(arrivalRate),
                    summary.NoBatch, noBatchRequests, cfg);
                validateResult(profile.Name + "/queue_batch lambda=" +
                        formatRate(arrivalRate),
                    summary.QueueBatch, queueBatchRequests, cfg);
                validateResult(profile.Name + "/one_prefill lambda=" +
                        formatRate(arrivalRate),
                    summary.OnePrefill, onePrefillRequests, cfg);
                validateResult(profile.Name + "/tuned_prefill lambda=" +
                        formatRate(arrivalRate),
                    summary.TunedPrefill, tunedPrefillRequests, cfg);

                if(IsAblationCase(profile, arrivalRate)) {
                    std::vector<Request> ablationInput(
                        requests.begin(),
                        requests.begin() + std::min<std::size_t>(
                            500, requests.size()));
                    for(const OnePrefillVariant &variant :
                        kOnePrefillVariants) {
                        if(!ablationFilter.empty() &&
                            ablationFilter != variant.Name) {
                            continue;
                        }
                        Config variantCfg = cfg;
                        if(variant.MaxPrefillTokens > 0) {
                            variantCfg.MaxPrefillTokensPerStep =
                                variant.MaxPrefillTokens;
                        }
                        if(variant.DisableBackpressure) {
                            variantCfg.MaxWaitingRequests =
                                std::numeric_limits<std::uint32_t>::max();
                        }

                        OnePrefill variantScheduler(variant.Options);
                        std::vector<Request> variantRequests;
                        Result outcome = runBenchmark(variantScheduler,
                            ablationInput, variantCfg, variantRequests);
                        validateResult(profile.Name + "/" + variant.Name +
                                " lambda=" + formatRate(arrivalRate),
                            outcome, variantRequests, variantCfg);
                        ablations.push_back({profile.Name,
                            static_cast<std::uint32_t>(
                                ablationInput.size()),
                            arrivalRate, variant.Name, std::move(outcome)});
                    }
                }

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
                summaries.push_back(summary);
                profileSummaries.push_back(std::move(summary));

                const BenchmarkSummary &current = summaries.back();
                std::cout << "\n[workload=" << current.Workload
                          << ", lambda=" << current.ArrivalRate
                          << " req/s, cache_hit=" << current.CacheHitRate
                          << "] arrival_span=" << current.ArrivalSpan
                          << "ms tokens=" << current.Tokens
                          << " prompt_p50/p99=" << current.PromptP50 << '/'
                          << current.PromptP99 << " output_p50/p99="
                          << current.OutputP50 << '/' << current.OutputP99
                          << '\n';
                printMetrics("no_batch", current.NoBatch);
                printMetrics("queue_batch", current.QueueBatch);
                printMetrics("one_prefill", current.OnePrefill);
                printMetrics("tuned_prefill", current.TunedPrefill);
                std::cout << " speedup="
                          << current.NoBatch.WallTime /
                                current.QueueBatch.WallTime
                          << "x (queue), "
                          << current.NoBatch.WallTime /
                                current.OnePrefill.WallTime
                          << "x (one_prefill)\n";
            }

            const std::string suffix = profile.Name == "chat" ?
                "poisson_long_tail_sweep.svg" :
                profile.Name + "_sweep.svg";
            const std::string percentSuffix = profile.Name == "chat" ?
                "poisson_long_tail_goodput_percent.svg" :
                profile.Name + "_goodput_percent.svg";
            writeSweepSvg(dataDirectory / suffix, profileSummaries, false);
            writeSweepSvg(
                dataDirectory / percentSuffix, profileSummaries, true);
        }

        writeSweepCsv(dataDirectory / "sweep.csv", summaries);
        writeAblationCsv(
            dataDirectory / "one_prefill_ablation.csv", ablations);
        std::cout << "\nWrote sweep results to "
                  << std::filesystem::absolute(dataDirectory) << '\n';
        return 0;
    } catch(const std::exception &error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
