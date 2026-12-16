// ============================================================================
// tests/bench_engram_coalesce.cpp — Live NVMe Benchmark for Pass 12E
//   Compares:
//     (a) Unordered 4 KiB dedup read_batch (current ExternalEngramStore path)
//     (b) EngramCoalescingPlan sorted + contiguous (gap=0)
//     (c) EngramCoalescingPlan sorted + gap-coalesced (gap=1, 2, 4)
//   Verifies 100% 0-ULP bit-exact parity against baseline on real Engram shards.
//
// Build on Linux / DGX Spark:
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -Iinclude tests/bench_engram_coalesce.cpp -o bench_engram_coalesce
// Run:
//   ./bench_engram_coalesce ~/models/ds41-pack-tp4/engram_L1_rank0.bin
// ============================================================================

#include "ds41_engram_uring.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace ds41::engram;

constexpr size_t kRowBytes    = 264u;
constexpr size_t kRowsPerPage = kPageBytes / kRowBytes; // 15

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_unit() noexcept {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

std::vector<CoalescedPageTask> gen_uniform_tasks(size_t n_rows, uint64_t num_pages, uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<CoalescedPageTask> tasks(n_rows);
    for (size_t i = 0; i < n_rows; ++i) {
        const uint64_t page = rng.next() % num_pages;
        const uint16_t in_p = static_cast<uint16_t>((rng.next() % kRowsPerPage) * kRowBytes);
        tasks[i] = CoalescedPageTask{
            page * kPageBytes,
            static_cast<uint32_t>(i),
            in_p,
            static_cast<uint16_t>(i / 6u)
        };
    }
    return tasks;
}

// Inverse-CDF Zipf(s=1.07) generator over [0, span_rows)
std::vector<CoalescedPageTask> gen_zipf_tasks(size_t n_rows,
                                              uint64_t span_rows,
                                              uint64_t page_offset_base,
                                              uint64_t max_pages,
                                              double s,
                                              uint64_t seed) {
    SplitMix64 rng(seed);
    const double one_minus_s = 1.0 - s;
    const double max_pow     = std::pow(static_cast<double>(span_rows + 1u), one_minus_s);
    std::vector<CoalescedPageTask> tasks(n_rows);
    for (size_t i = 0; i < n_rows; ++i) {
        const double u = std::max(1e-12, rng.next_unit());
        const double r_f = std::pow(u * (max_pow - 1.0) + 1.0, 1.0 / one_minus_s) - 1.0;
        uint64_t row_id = static_cast<uint64_t>(r_f);
        if (row_id >= span_rows) row_id = span_rows - 1u;
        const uint64_t page = (page_offset_base + (row_id / kRowsPerPage)) % max_pages;
        const uint16_t in_p = static_cast<uint16_t>((row_id % kRowsPerPage) * kRowBytes);
        tasks[i] = CoalescedPageTask{
            page * kPageBytes,
            static_cast<uint32_t>(i),
            in_p,
            static_cast<uint16_t>(i / 6u)
        };
    }
    return tasks;
}

struct BenchResult {
    double   plan_ms       = 0.0;
    double   io_scatter_ms = 0.0;
    double   total_ms      = 0.0;
    size_t   unique_pages  = 0u;
    size_t   runs          = 0u;
    uint64_t gap_pages     = 0u;
    uint64_t bytes_read    = 0u;
    uint64_t sqes          = 0u;
    bool     bit_exact     = false;
};

// Exact replica of current ExternalEngramStore unordered_map + CSR 4 KiB read_batch path
BenchResult run_unordered_baseline(RawUringEngramReader& reader,
                                   SlabLease& lease,
                                   const std::vector<CoalescedPageTask>& tasks,
                                   std::vector<uint8_t>& out_rows) {
    struct MissTask {
        uint32_t raw_idx;
        uint32_t page_idx;
        uint16_t in_page;
    };

    const size_t U = tasks.size();
    const size_t max_slab_pages = lease.bytes() / kPageBytes;
    out_rows.assign(U * kRowBytes, 0u);
    reader.reset_stats();

    const auto t0 = Clock::now();
    std::vector<MissTask> miss_tasks;
    miss_tasks.reserve(U);
    std::unordered_map<uint64_t, uint32_t> page_to_slot;
    page_to_slot.reserve(U);
    std::vector<uint64_t> unique_pages;
    unique_pages.reserve(U);
    std::vector<uint32_t> page_counts;
    page_counts.reserve(U);

    for (const auto& t : tasks) {
        uint32_t pidx = 0u;
        auto it = page_to_slot.find(t.page_offset);
        if (it == page_to_slot.end()) {
            pidx = static_cast<uint32_t>(unique_pages.size());
            page_to_slot.emplace(t.page_offset, pidx);
            unique_pages.push_back(t.page_offset);
            page_counts.push_back(1u);
        } else {
            pidx = it->second;
            ++page_counts[pidx];
        }
        miss_tasks.push_back({t.raw_idx, pidx, t.in_page});
    }

    const size_t num_pages = unique_pages.size();
    std::vector<uint32_t> page_offs(num_pages + 1u, 0u);
    for (size_t p = 0; p < num_pages; ++p) {
        page_offs[p + 1u] = page_offs[p] + page_counts[p];
    }
    std::vector<uint32_t> write_cur = page_offs;
    std::vector<MissTask> bucketed(U);
    for (const auto& mt : miss_tasks) {
        bucketed[write_cur[mt.page_idx]++] = mt;
    }
    const auto t1 = Clock::now();

    std::vector<ReadRequest> reqs;
    const auto* slab_base = static_cast<const uint8_t*>(lease.data());
    for (size_t p0 = 0; p0 < num_pages; p0 += max_slab_pages) {
        const size_t pn = std::min(max_slab_pages, num_pages - p0);
        reqs.resize(pn);
        for (size_t j = 0; j < pn; ++j) {
            reqs[j].file_offset = unique_pages[p0 + j];
            reqs[j].dst_buf     = lease.slice(j * kPageBytes, kPageBytes);
            reqs[j].byte_len    = static_cast<uint32_t>(kPageBytes);
        }
        if (!reader.read_batch(reqs.data(), static_cast<uint32_t>(pn), ReadMode::Auto)) {
            std::fprintf(stderr, "ERROR: unordered baseline read_batch failed!\n");
            std::exit(1);
        }
        const uint32_t t_beg = page_offs[p0];
        const uint32_t t_end = page_offs[p0 + pn];
        for (uint32_t ti = t_beg; ti < t_end; ++ti) {
            const auto& mt = bucketed[ti];
            const uint8_t* src = slab_base + static_cast<size_t>(mt.page_idx - p0) * kPageBytes + mt.in_page;
            std::memcpy(out_rows.data() + static_cast<size_t>(mt.raw_idx) * kRowBytes, src, kRowBytes);
        }
    }
    const auto t2 = Clock::now();

    const ReaderStats st = reader.stats();
    BenchResult res{};
    res.plan_ms       = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.io_scatter_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    res.total_ms      = std::chrono::duration<double, std::milli>(t2 - t0).count();
    res.unique_pages  = num_pages;
    res.runs          = num_pages;
    res.gap_pages     = 0u;
    res.bytes_read    = st.bytes_read;
    res.sqes          = st.sqes_submitted > 0u ? st.sqes_submitted : st.pread_ops;
    res.bit_exact     = true;
    return res;
}

BenchResult run_coalesced(RawUringEngramReader& reader,
                          SlabLease& lease,
                          EngramCoalescingPlan& plan,
                          const std::vector<CoalescedPageTask>& tasks,
                          uint32_t max_run_bytes,
                          uint32_t gap_pages,
                          const std::vector<uint8_t>& ref_rows,
                          std::vector<uint8_t>& out_rows) {
    out_rows.assign(tasks.size() * kRowBytes, 0u);
    reader.reset_stats();

    const auto t0 = Clock::now();
    if (!plan.build(tasks.data(), tasks.size(), max_run_bytes, gap_pages)) {
        std::fprintf(stderr, "ERROR: plan.build failed!\n");
        std::exit(1);
    }
    const auto t1 = Clock::now();
    if (!plan.execute_and_scatter(reader, lease, out_rows.data(), kRowBytes,
                                  static_cast<uint32_t>(kRowBytes), ReadMode::Auto, tasks.size())) {
        std::fprintf(stderr, "ERROR: plan.execute_and_scatter failed!\n");
        std::exit(1);
    }
    const auto t2 = Clock::now();

    const ReaderStats st = reader.stats();
    BenchResult res{};
    res.plan_ms       = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.io_scatter_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    res.total_ms      = std::chrono::duration<double, std::milli>(t2 - t0).count();
    res.unique_pages  = plan.stats().unique_pages;
    res.runs          = plan.stats().coalesced_runs;
    res.gap_pages     = plan.stats().gap_pages_read;
    res.bytes_read    = st.bytes_read;
    res.sqes          = st.sqes_submitted > 0u ? st.sqes_submitted : st.pread_ops;
    res.bit_exact     = (std::memcmp(out_rows.data(), ref_rows.data(), ref_rows.size()) == 0);
    return res;
}

template <typename Fn>
BenchResult median_of_3(Fn&& fn) {
    BenchResult r[3] = {fn(), fn(), fn()};
    std::sort(r, r + 3, [](const BenchResult& a, const BenchResult& b) {
        return a.total_ms < b.total_ms;
    });
    return r[1];
}

void run_workload(const char* name,
                  RawUringEngramReader& reader,
                  SlabLease& lease,
                  EngramCoalescingPlan& plan,
                  const std::vector<CoalescedPageTask>& tasks) {
    std::printf("\n=== Workload: %s (%zu tasks) ===\n", name, tasks.size());
    std::printf("%-20s | %7s | %7s | %7s | %6s | %6s | %6s | %7s | %6s | %s\n",
                "Mode", "Plan ms", "IO ms", "Tot ms", "UniqPg", "Runs", "SQEs", "ReadMiB", "Spdup", "0-ULP");
    std::printf("---------------------+---------+---------+---------+--------+--------+--------+---------+--------+------\n");

    std::vector<uint8_t> ref_rows;
    std::vector<uint8_t> coal_rows;

    const BenchResult base = median_of_3([&]() {
        return run_unordered_baseline(reader, lease, tasks, ref_rows);
    });
    std::printf("%-20s | %7.2f | %7.2f | %7.2f | %6zu | %6zu | %6llu | %7.2f | %5.2fx | %s\n",
                "unordered_4K_dedup",
                base.plan_ms, base.io_scatter_ms, base.total_ms,
                base.unique_pages, base.runs,
                static_cast<unsigned long long>(base.sqes),
                static_cast<double>(base.bytes_read) / (1024.0 * 1024.0),
                1.0,
                base.bit_exact ? "EXACT" : "FAIL");

    const uint32_t gaps[] = {0u, 1u, 2u, 4u};
    for (uint32_t g : gaps) {
        const BenchResult r = median_of_3([&]() {
            return run_coalesced(reader, lease, plan, tasks, reader.max_sqe_bytes(), g, ref_rows, coal_rows);
        });
        char label[32];
        std::snprintf(label, sizeof(label), "coalesced_gap=%u", g);
        const double speedup = (r.total_ms > 0.0) ? (base.total_ms / r.total_ms) : 0.0;
        const double iops_red = (base.sqes > 0u)
            ? (100.0 * (1.0 - static_cast<double>(r.sqes) / static_cast<double>(base.sqes)))
            : 0.0;
        std::printf("%-20s | %7.2f | %7.2f | %7.2f | %6zu | %6zu | %6llu | %7.2f | %5.2fx | %s (IOPS %+.1f%%, gapPg=%llu)\n",
                    label,
                    r.plan_ms, r.io_scatter_ms, r.total_ms,
                    r.unique_pages, r.runs,
                    static_cast<unsigned long long>(r.sqes),
                    static_cast<double>(r.bytes_read) / (1024.0 * 1024.0),
                    speedup,
                    r.bit_exact ? "EXACT" : "FAIL",
                    -iops_red,
                    static_cast<unsigned long long>(r.gap_pages));
        if (!r.bit_exact) {
            std::fprintf(stderr, "FATAL: 0-ULP mismatch on %s gap=%u!\n", name, g);
            std::exit(2);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <engram_shard.bin> [n_rows=24576]\n", argv[0]);
        return 1;
    }
    const std::string path   = argv[1];
    const size_t      n_rows = (argc >= 3) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 24576u;

    ReaderOptions opts;
    opts.use_o_direct            = true;
    opts.allow_o_direct_fallback = true;
    opts.enable_io_uring         = true;
    opts.register_staging_slab   = true;
    opts.ring_depth              = 256u;
    opts.max_sqe_bytes           = kDefaultMdtsBytes; // 128 KiB
    opts.slab_bytes              = 4u * 1024u * 1024u;

    RawUringEngramReader reader;
    if (!reader.open(path, opts)) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        return 1;
    }
    const uint64_t num_pages = reader.file_size() / kPageBytes;
    if (num_pages < 1024u) {
        std::fprintf(stderr, "Shard too small (%llu pages)\n", static_cast<unsigned long long>(num_pages));
        return 1;
    }

    SlabLease lease = reader.acquire_slab_lease();
    std::printf("Shard: %s (%.2f GiB, %llu pages)\n",
                path.c_str(),
                static_cast<double>(reader.file_size()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(num_pages));
    std::printf("Reader: io_uring=%s, READ_FIXED=%s, O_DIRECT=%s, MDTS=%u KiB, slab=%.1f MiB, ring=%u\n",
                reader.using_io_uring() ? "ON" : "OFF",
                reader.buffers_registered() ? "ON" : "OFF",
                reader.is_o_direct() ? "ON" : "OFF",
                reader.max_sqe_bytes() / 1024u,
                static_cast<double>(lease.bytes()) / (1024.0 * 1024.0),
                reader.sq_entries());

    // Warm NVMe out of APST sleep into PS0
    {
        ReadRequest wake{0u, lease.slice(0u, kPageBytes), static_cast<uint32_t>(kPageBytes)};
        (void)reader.read_batch(&wake, 1u);
    }

    EngramCoalescingPlan plan;
    plan.reserve(n_rows, n_rows);

    // 1. Cold Uniform Random across entire 25 GiB shard (worst-case cold 4K prefill)
    auto uniform_full = gen_uniform_tasks(n_rows, num_pages, 0x1111222233334444ULL);
    run_workload("Cold Uniform Full-25GiB", reader, lease, plan, uniform_full);

    // 2. Realistic Zipf s=1.07 over 2M rows (~133K pages = 520 MiB band, cold miss tail)
    auto zipf_2m = gen_zipf_tasks(n_rows, 2000000u, 100000u, num_pages, 1.07, 0x5555666677778888ULL);
    run_workload("Zipf s=1.07 (2M-row / 520MiB band)", reader, lease, plan, zipf_2m);

    // 3. Moderate-density Cold Cluster (uniform over 40K pages = 160 MiB active band)
    auto cluster_40k = gen_uniform_tasks(n_rows, 40000u, 0x9999AAAABBBBCCCCULL);
    for (auto& t : cluster_40k) t.page_offset += (num_pages / 2u) * kPageBytes;
    run_workload("Cold Cluster (40K pages / 160MiB)", reader, lease, plan, cluster_40k);

    // 4. Shuffled Contiguous / Sequential Band (12,288 contiguous pages in random discovery order)
    {
        std::vector<CoalescedPageTask> seq_tasks(n_rows);
        SplitMix64 srng(0xABCDEF0123456789ULL);
        for (size_t i = 0; i < n_rows; ++i) {
            const uint64_t page = 200000u + (i / 2u);
            seq_tasks[i] = CoalescedPageTask{
                page * kPageBytes,
                static_cast<uint32_t>(i),
                static_cast<uint16_t>((i % kRowsPerPage) * kRowBytes),
                static_cast<uint16_t>(i / 6u)
            };
        }
        // Shuffle discovery order to simulate hash-table discovery of contiguous hot band
        for (size_t i = n_rows - 1u; i > 0u; --i) {
            std::swap(seq_tasks[i], seq_tasks[srng.next() % (i + 1u)]);
        }
        for (size_t i = 0; i < n_rows; ++i) seq_tasks[i].raw_idx = static_cast<uint32_t>(i);
        run_workload("Shuffled Contiguous Band (12K pages / 48MiB)", reader, lease, plan, seq_tasks);
    }

    std::printf("\nALL BENCHMARK RUNS 100%% 0-ULP BIT-EXACT!\n");
    return 0;
}
