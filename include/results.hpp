#pragma once
#include "types.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

struct StepRes {
    std::uint32_t Active; // decoded tokens; may coexist with PrefillTokens
    std::uint32_t Slots; // 占用多少位置
    double Times; // milliseconds
    std::uint32_t PrefillTokens {0}; // prompt tokens advanced in this step
    std::uint64_t KvBlocks {0}; // KV blocks scanned by decode attention
    std::uint64_t ResidentKvBlocks {0}; // allocated blocks after this step
    double PrefillTime {0}; // milliseconds charged to prompt work
    double KvLoadTime {0}; // milliseconds charged to KV streaming
    double KvComputeTime {0}; // milliseconds charged to KV attention
    std::uint64_t ReservedKvBlocks {0}; // admitted request reservations
};

struct DistributionStats {
    std::uint64_t Samples {0};
    double Mean {0};
    double P50 {0};
    double P90 {0};
    double P95 {0};
    double P99 {0};
    double Max {0};
};

struct BenchmarkStats {
    DistributionStats PromptTokens;
    DistributionStats OutputTokens;
    DistributionStats TTFT;
    DistributionStats ITL;
    DistributionStats DecodeWait;
    DistributionStats Latency;

    double ArrivalSpan {0}; // milliseconds
    double Throughput {0}; // completed requests per second
    double Goodput {0}; // SLA-compliant completed requests per second
    double GoodputPercent {0}; // SLA-compliant requests / all arrived requests
    double SlaPercent {0};
    double TTFTPercent {0}; // completed requests meeting TTFT SLA
    double ITLPercent {0}; // completed requests meeting average ITL SLA
    double PrefillTime {0}; // milliseconds, summed from prefill chunks
    double DecodeTime {0}; // milliseconds, Times minus PrefillTime
    double KvLoadTime {0}; // milliseconds spent streaming decode KV
    double KvComputeTime {0}; // milliseconds spent in decode KV attention
    double BusyTime {0}; // prefill time + decode time, in milliseconds
    double PrefillPercent {0}; // percentage of BusyTime spent in prefill
    double PrefillWallPercent {0}; // percentage of WallTime spent in prefill
    double KvTimePercent {0}; // percentage of BusyTime spent on KV work

    std::uint64_t PrefillChunks {0};
    std::uint64_t DecodeSteps {0};
    std::uint64_t DecodeKvBlocks {0};
    std::uint64_t PeakDecodeKvBlocksPerStep {0};
    std::uint64_t PeakResidentKvBlocks {0};
    std::uint64_t PeakReservedKvBlocks {0};
    std::uint32_t KvBlockSize {0};
    std::uint64_t KvBlockCapacity {0};
    double PeakKvCachePercent {0};
    double PeakReservedKvCachePercent {0};
};

struct Result { // benchmark information
    std::uint64_t completed {0};
    std::uint64_t tokens {0};
    std::uint64_t goodrequires {0}; // satisfy ttft and itl
    std::uint64_t rejected {0};

    double WallTime {0};
    std::uint64_t preemptions {0};
    std::vector<StepRes> Steps;
    BenchmarkStats benchmark;
};

inline bool chk(const Request &x, Config Cfg) {
    if(x.FirstToken - x.Arrival > Cfg.TTFT) return 0;
    if(x.MaxToken <= 1) return 1;
    return (x.Finish - x.FirstToken) / (x.MaxToken - 1) <= Cfg.ITL;
}

inline double CalcPercentile(const std::vector<double> &sortedValues,
    double fraction) {
    if(sortedValues.empty()) return 0;
    const auto rank = static_cast<std::size_t>(std::ceil(
        fraction * static_cast<double>(sortedValues.size())));
    const std::size_t index = rank == 0 ? 0 : rank - 1;
    return sortedValues[std::min(index, sortedValues.size() - 1)];
}

inline DistributionStats CalcDistribution(std::vector<double> values) {
    DistributionStats stats;
    if(values.empty()) return stats;

    std::sort(values.begin(), values.end());
    stats.Samples = values.size();
    stats.Mean = std::accumulate(values.begin(), values.end(), 0.0) /
        static_cast<double>(values.size());
    stats.P50 = CalcPercentile(values, 0.50);
    stats.P90 = CalcPercentile(values, 0.90);
    stats.P95 = CalcPercentile(values, 0.95);
    stats.P99 = CalcPercentile(values, 0.99);
    stats.Max = values.back();
    return stats;
}

inline Result CalcResult(const std::vector<Request> &reqs, double now,
    std::vector<StepRes> steps, Config Cfg) {
    Result res;
    std::vector<double> promptTokens;
    std::vector<double> outputTokens;
    std::vector<double> ttft;
    std::vector<double> itl;
    std::vector<double> decodeWait;
    std::vector<double> latency;
    std::uint64_t ttftCompliant = 0;
    std::uint64_t itlCompliant = 0;
    promptTokens.reserve(reqs.size());
    outputTokens.reserve(reqs.size());
    ttft.reserve(reqs.size());
    itl.reserve(reqs.size());
    decodeWait.reserve(reqs.size());
    latency.reserve(reqs.size());

    for(const Request &x : reqs) {
        if(x.Generated == x.MaxToken) {
            res.completed++; // finish request
            const bool ttftOk = x.FirstToken - x.Arrival <= Cfg.TTFT;
            const bool itlOk = x.MaxToken <= 1 ||
                (x.Finish - x.FirstToken) / (x.MaxToken - 1) <= Cfg.ITL;
            if(ttftOk) ttftCompliant++;
            if(itlOk) itlCompliant++;
            if(ttftOk && itlOk) res.goodrequires++;
            promptTokens.push_back(x.PromptLen);
            outputTokens.push_back(x.MaxToken);
            ttft.push_back(x.FirstToken - x.Arrival);
            if(x.MaxToken > 1) {
                itl.push_back(
                    (x.Finish - x.FirstToken) / (x.MaxToken - 1));
                decodeWait.push_back(x.DecodeStart - x.FirstToken);
            }
            latency.push_back(x.Finish - x.Arrival);
        }
        if(x.Stat == ReqStat::Rejected) res.rejected++;
        res.tokens+=x.Generated;
    }

    res.WallTime = now;
    res.Steps = std::move(steps);
    res.benchmark.PromptTokens = CalcDistribution(std::move(promptTokens));
    res.benchmark.OutputTokens = CalcDistribution(std::move(outputTokens));
    res.benchmark.TTFT = CalcDistribution(std::move(ttft));
    res.benchmark.ITL = CalcDistribution(std::move(itl));
    res.benchmark.DecodeWait = CalcDistribution(std::move(decodeWait));
    res.benchmark.Latency = CalcDistribution(std::move(latency));
    if(!reqs.empty()) {
        res.benchmark.ArrivalSpan = reqs.back().Arrival - reqs.front().Arrival;
    }
    if(now > 0) {
        res.benchmark.Throughput =
            1000.0 * static_cast<double>(res.completed) / now;
        res.benchmark.Goodput =
            1000.0 * static_cast<double>(res.goodrequires) / now;
    }
    if(!reqs.empty()) {
        res.benchmark.GoodputPercent =
            100.0 * static_cast<double>(res.goodrequires) /
            static_cast<double>(reqs.size());
    }
    if(res.completed > 0) {
        res.benchmark.SlaPercent =
            100.0 * static_cast<double>(res.goodrequires) /
            static_cast<double>(res.completed);
        res.benchmark.TTFTPercent =
            100.0 * static_cast<double>(ttftCompliant) /
            static_cast<double>(res.completed);
        res.benchmark.ITLPercent =
            100.0 * static_cast<double>(itlCompliant) /
            static_cast<double>(res.completed);
    }

    for(const StepRes &step : res.Steps) {
        res.benchmark.PrefillTime += step.PrefillTime;
        res.benchmark.DecodeTime += step.Times - step.PrefillTime;
        res.benchmark.KvLoadTime += step.KvLoadTime;
        res.benchmark.KvComputeTime += step.KvComputeTime;
        res.benchmark.PeakResidentKvBlocks = std::max(
            res.benchmark.PeakResidentKvBlocks, step.ResidentKvBlocks);
        res.benchmark.PeakReservedKvBlocks = std::max(
            res.benchmark.PeakReservedKvBlocks, step.ReservedKvBlocks);
        if(step.PrefillTokens > 0) res.benchmark.PrefillChunks++;
        if(step.Active > 0) {
            res.benchmark.DecodeSteps++;
            res.benchmark.DecodeKvBlocks += step.KvBlocks;
            res.benchmark.PeakDecodeKvBlocksPerStep = std::max(
                res.benchmark.PeakDecodeKvBlocksPerStep, step.KvBlocks);
        }
    }
    res.benchmark.BusyTime =
        res.benchmark.PrefillTime + res.benchmark.DecodeTime;
    res.benchmark.KvBlockCapacity = Cfg.KvBlockCapacity;
    res.benchmark.KvBlockSize = Cfg.KvBlockSize;
    if(res.benchmark.BusyTime > 0) {
        res.benchmark.PrefillPercent =
            100.0 * res.benchmark.PrefillTime / res.benchmark.BusyTime;
        res.benchmark.KvTimePercent = 100.0 *
            (res.benchmark.KvLoadTime + res.benchmark.KvComputeTime) /
            res.benchmark.BusyTime;
    }
    if(res.WallTime > 0) {
        res.benchmark.PrefillWallPercent =
            100.0 * res.benchmark.PrefillTime / res.WallTime;
    }
    if(Cfg.KvBlockCapacity > 0) {
        res.benchmark.PeakKvCachePercent = 100.0 *
            static_cast<double>(res.benchmark.PeakResidentKvBlocks) /
            static_cast<double>(Cfg.KvBlockCapacity);
        res.benchmark.PeakReservedKvCachePercent = 100.0 *
            static_cast<double>(res.benchmark.PeakReservedKvBlocks) /
            static_cast<double>(Cfg.KvBlockCapacity);
    }
    return res;
}
