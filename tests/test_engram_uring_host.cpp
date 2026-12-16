// ============================================================================
// tests/test_engram_uring_host.cpp — Portable Mac + Linux Unit Test for
//                                    ds41::engram::RawUringEngramReader &
//                                    ds41::engram::EngramApstKeepalive
//
// Build & run on macOS:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude tests/test_engram_uring_host.cpp -o build/test_engram_uring_host && ./build/test_engram_uring_host
//
// Build & run on Linux:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -Iinclude tests/test_engram_uring_host.cpp -o build/test_engram_uring_host && ./build/test_engram_uring_host
// ============================================================================

#include "ds41_engram_uring.hpp"
#include "ds41_engram_hot_cache.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
            return;                                                                        \
        }                                                                                  \
    } while (0)

uint8_t pattern_byte(uint64_t file_offset) {
    uint64_t x = file_offset ^ 0x9E3779B97F4A7C15ULL;
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    return static_cast<uint8_t>(x & 0xFFu);
}

bool verify_pattern(const void* buf, uint64_t file_offset, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    for (size_t i = 0; i < len; ++i) {
        if (p[i] != pattern_byte(file_offset + i)) return false;
    }
    return true;
}

std::string create_temp_shard_file(size_t total_bytes) {
    std::string path = "/tmp/ds41_test_engram_uring_" + std::to_string(::getpid()) + ".bin";
    int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) return {};

    constexpr size_t kChunk = 65536;
    std::vector<uint8_t> buf(kChunk);
    for (size_t off = 0; off < total_bytes; off += kChunk) {
        const size_t n = std::min(kChunk, total_bytes - off);
        for (size_t i = 0; i < n; ++i) {
            buf[i] = pattern_byte(static_cast<uint64_t>(off + i));
        }
        size_t written = 0;
        while (written < n) {
            ssize_t w = ::write(fd, buf.data() + written, n - written);
            if (w <= 0) {
                ::close(fd);
                ::unlink(path.c_str());
                return {};
            }
            written += static_cast<size_t>(w);
        }
    }
    (void)::fsync(fd);
    ::close(fd);
    return path;
}

void test_mdts_splitter() {
    using namespace ds41::engram;
    std::vector<uint8_t> dummy_buf(1600u * 1024u, 0);
    uint8_t* dummy = dummy_buf.data();
    std::vector<ReadSegment> segs;

    // 1. Exact 128 KiB -> 1 segment
    {
        ReadRequest r{4096u, dummy, 128u * 1024u};
        CHECK(split_requests_for_mdts(&r, 1u, kDefaultMdtsBytes, segs), "128K split ok");
        CHECK(segs.size() == 1u, "128K produces 1 segment");
        CHECK(segs[0].file_offset == 4096u && segs[0].byte_len == 128u * 1024u, "128K exact");
    }

    // 2. 132 KiB -> 128 KiB + 4 KiB
    {
        ReadRequest r{8192u, dummy, 132u * 1024u};
        CHECK(split_requests_for_mdts(&r, 1u, kDefaultMdtsBytes, segs), "132K split ok");
        CHECK(segs.size() == 2u, "132K produces 2 segments");
        CHECK(segs[0].file_offset == 8192u && segs[0].byte_len == 128u * 1024u, "132K seg0");
        CHECK(segs[1].file_offset == 8192u + 128u * 1024u && segs[1].byte_len == 4u * 1024u, "132K seg1");
        CHECK(static_cast<uint8_t*>(segs[1].dst_buf) == dummy + 128u * 1024u, "132K dst advance");
    }

    // 3. 1520 KiB -> 11 x 128 KiB + 1 x 112 KiB = 12 segments
    {
        ReadRequest r{0u, dummy, 1520u * 1024u};
        CHECK(split_requests_for_mdts(&r, 1u, kDefaultMdtsBytes, segs), "1520K split ok");
        CHECK(segs.size() == 12u, "1520K produces 12 segments");
        uint64_t total = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            CHECK(segs[i].byte_len <= kDefaultMdtsBytes, "every segment <= MDTS");
            CHECK(segs[i].file_offset == total, "contiguous file_offset");
            total += segs[i].byte_len;
        }
        CHECK(total == 1520u * 1024u, "1520K sum exact");
        CHECK(segs.back().byte_len == 112u * 1024u, "1520K tail is 112 KiB");
    }

    // 4. Mixed batch with zero-length request
    {
        ReadRequest reqs[4] = {
            {0u, dummy, 16u * 1024u},
            {65536u, dummy, 300u * 1024u}, // 128 + 128 + 44 = 3 segs
            {131072u, nullptr, 0u},        // 0 segs
            {524288u, dummy, 256u * 1024u} // 128 + 128 = 2 segs
        };
        CHECK(split_requests_for_mdts(reqs, 4u, kDefaultMdtsBytes, segs), "mixed split ok");
        CHECK(segs.size() == 6u, "mixed produces 6 segments");
        CHECK(segs[0].parent_req_idx == 0u, "parent 0");
        CHECK(segs[1].parent_req_idx == 1u && segs[3].parent_req_idx == 1u, "parent 1");
        CHECK(segs[4].parent_req_idx == 3u && segs[5].parent_req_idx == 3u, "parent 3");
    }

    // 5. Invalid inputs rejected
    {
        ReadRequest bad_null{0u, nullptr, 4096u};
        CHECK(!split_requests_for_mdts(&bad_null, 1u, kDefaultMdtsBytes, segs), "null dst rejected");

        ReadRequest bad_ovf{std::numeric_limits<uint64_t>::max() - 1024u, dummy, 4096u};
        CHECK(!split_requests_for_mdts(&bad_ovf, 1u, kDefaultMdtsBytes, segs), "offset overflow rejected");

        ReadRequest ok_req{0u, dummy, 4096u};
        CHECK(!split_requests_for_mdts(&ok_req, 1u, 0u, segs), "zero mdts rejected");
    }

    std::printf("[PASS] test_mdts_splitter\n");
}

void test_reader_reads_and_slab(const std::string& shard_path) {
    using namespace ds41::engram;

    ReaderOptions opts;
    opts.use_o_direct            = true;
    opts.allow_o_direct_fallback = true;
    opts.enable_io_uring         = true;
    opts.register_staging_slab   = true;
    opts.ring_depth              = 64u;
    opts.max_sqe_bytes           = kDefaultMdtsBytes;
    opts.slab_bytes              = 2u * 1024u * 1024u; // 2 MiB

    RawUringEngramReader reader;
    CHECK(reader.open(shard_path, opts), "reader.open succeeded");
    CHECK(reader.is_open(), "reader.is_open");
    CHECK(reader.file_size() == 2u * 1024u * 1024u, "file_size matches 2 MiB");

    // Verify 64 KiB alignment of registered staging slab
    const auto slab_addr = reinterpret_cast<uintptr_t>(reader.slab_data());
    CHECK(slab_addr != 0u && (slab_addr % kSlabAlignBytes) == 0u, "slab is 64 KiB aligned");
    CHECK(reader.slab_bytes() == 2u * 1024u * 1024u, "slab size matches 2 MiB");

    // Bounds checks on is_in_slab
    auto* base = static_cast<uint8_t*>(reader.slab_data());
    CHECK(reader.is_in_slab(base, 16384u), "start of slab in bounds");
    CHECK(reader.is_in_slab(base + reader.slab_bytes() - 4096u, 4096u), "end of slab in bounds");
    CHECK(reader.is_in_slab(base, reader.slab_bytes()), "full slab in bounds");
    CHECK(!reader.is_in_slab(base + reader.slab_bytes() - 4096u, 8192u), "past end rejected");
    CHECK(!reader.is_in_slab(nullptr, 4096u), "nullptr rejected");

    // 1. QD=12 x 16 KiB Engram lookup (C1) into registered slab
    constexpr uint32_t kRowBytes = 16u * 1024u;
    {
        std::vector<ReadRequest> reqs(12);
        for (uint32_t i = 0; i < 12; ++i) {
            const uint64_t off = ((static_cast<uint64_t>(i) * 37u + 3u) % 120u) * kRowBytes;
            reqs[i]            = ReadRequest{off, reader.slab_slice(i * kRowBytes, kRowBytes), kRowBytes};
        }
        CHECK(reader.read_batch(reqs.data(), static_cast<uint32_t>(reqs.size()), ReadMode::Auto),
              "QD=12 Auto read_batch succeeded");
        for (uint32_t i = 0; i < 12; ++i) {
            CHECK(verify_pattern(reqs[i].dst_buf, reqs[i].file_offset, kRowBytes), "QD=12 bit-exact");
        }
    }

    // 2. QD=64 x 16 KiB Engram lookup into registered slab & compare byte-for-byte with Pread
    {
        std::vector<ReadRequest> reqs(64);
        std::vector<uint8_t>     ref(64 * kRowBytes, 0);
        for (uint32_t i = 0; i < 64; ++i) {
            const uint64_t off = ((static_cast<uint64_t>(i) * 53u + 7u) % 128u) * kRowBytes;
            reqs[i]            = ReadRequest{off, reader.slab_slice(i * kRowBytes, kRowBytes), kRowBytes};
        }
        CHECK(reader.read_batch(reqs.data(), static_cast<uint32_t>(reqs.size()), ReadMode::Auto),
              "QD=64 Auto read_batch succeeded");

        std::vector<uint8_t> auto_copy(64 * kRowBytes, 0);
        std::memcpy(auto_copy.data(), reader.slab_data(), auto_copy.size());

        // Overwrite slab with sentinel before Pread check
        std::memset(reader.slab_data(), 0xA5, auto_copy.size());
        CHECK(reader.read_batch(reqs.data(), static_cast<uint32_t>(reqs.size()), ReadMode::Pread),
              "QD=64 Pread read_batch succeeded");
        CHECK(std::memcmp(auto_copy.data(), reader.slab_data(), auto_copy.size()) == 0,
              "QD=64 Auto matches Pread bit-for-bit");
        for (uint32_t i = 0; i < 64; ++i) {
            CHECK(verify_pattern(reqs[i].dst_buf, reqs[i].file_offset, kRowBytes), "QD=64 pattern exact");
        }
    }

    // 3. Large MDTS-split read: 3 x 300 KiB = 900 KiB -> 9 segments of <= 128 KiB
    {
        reader.reset_stats();
        constexpr uint32_t kBigLen = 300u * 1024u;
        ReadRequest reqs[3] = {
            {0u,              reader.slab_slice(0u,          kBigLen), kBigLen},
            {512u * 1024u,    reader.slab_slice(kBigLen,     kBigLen), kBigLen},
            {1024u * 1024u,   reader.slab_slice(2 * kBigLen, kBigLen), kBigLen}
        };
        std::memset(reader.slab_data(), 0, 3u * kBigLen);
        CHECK(reader.read_batch(reqs, 3u, ReadMode::Auto), "3x300K MDTS split read succeeded");
        const ReaderStats st = reader.stats();
        CHECK(st.last_batch_segments == 9u, "3x300K split into 9 segments");
        CHECK(st.mdts_splits == 6u, "3x300K generated 6 extra split segments");
        for (int i = 0; i < 3; ++i) {
            CHECK(verify_pattern(reqs[i].dst_buf, reqs[i].file_offset, kBigLen), "3x300K bit-exact");
        }
    }

    // 4. Linux-specific explicit UringRead & UringReadFixed verification
    if (reader.using_io_uring()) {
        const uint64_t ud0 = reader.stats().last_user_data;
        ReadRequest r{65536u, reader.slab_slice(0, kRowBytes), kRowBytes};
        std::memset(r.dst_buf, 0, kRowBytes);
        CHECK(reader.read_batch(&r, 1u, ReadMode::UringRead), "explicit UringRead succeeded");
        CHECK(verify_pattern(r.dst_buf, r.file_offset, kRowBytes), "UringRead bit-exact");
        const uint64_t ud1 = reader.stats().last_user_data;
        CHECK(ud1 > ud0, "monotonic user_data advanced");

        if (reader.buffers_registered()) {
            std::memset(r.dst_buf, 0, kRowBytes);
            CHECK(reader.read_batch(&r, 1u, ReadMode::UringReadFixed), "explicit UringReadFixed succeeded");
            CHECK(verify_pattern(r.dst_buf, r.file_offset, kRowBytes), "UringReadFixed bit-exact");
            CHECK(reader.stats().last_user_data > ud1, "monotonic user_data advanced on READ_FIXED");

            // External non-slab pointer must be rejected by explicit UringReadFixed
            void* ext = nullptr;
            CHECK(::posix_memalign(&ext, 4096, kRowBytes) == 0 && ext != nullptr, "ext alloc");
            ReadRequest ext_req{65536u, ext, kRowBytes};
            CHECK(!reader.read_batch(&ext_req, 1u, ReadMode::UringReadFixed),
                  "UringReadFixed rejects external non-slab pointer");
            std::free(ext);
        }
    }

    // 5. Multi-chunk drain when segments > ring_depth
    {
        ReaderOptions small_opts = opts;
        small_opts.ring_depth    = 8u;
        small_opts.slab_bytes    = 512u * 1024u;
        RawUringEngramReader small_reader;
        CHECK(small_reader.open(shard_path, small_opts), "small_reader open");
        std::vector<ReadRequest> reqs(20);
        for (uint32_t i = 0; i < 20; ++i) {
            reqs[i] = ReadRequest{static_cast<uint64_t>(i) * kRowBytes,
                                  small_reader.slab_slice(i * kRowBytes, kRowBytes),
                                  kRowBytes};
        }
        CHECK(small_reader.read_batch(reqs.data(), 20u, ReadMode::Auto), "20-req multi-chunk batch ok");
        for (uint32_t i = 0; i < 20; ++i) {
            CHECK(verify_pattern(reqs[i].dst_buf, reqs[i].file_offset, kRowBytes), "multi-chunk bit-exact");
        }
    }

    // 6. Error handling: read past EOF fails cleanly & reader remains usable
    {
        ReadRequest bad{2u * 1024u * 1024u, reader.slab_slice(0, kRowBytes), kRowBytes};
        CHECK(!reader.read_batch(&bad, 1u, ReadMode::Auto), "read past EOF returns false");

        ReadRequest good{4096u, reader.slab_slice(0, 4096u), 4096u};
        std::memset(good.dst_buf, 0, 4096u);
        CHECK(reader.read_batch(&good, 1u, ReadMode::Auto), "reader still usable after EOF error");
        CHECK(verify_pattern(good.dst_buf, 4096u, 4096u), "recovery read bit-exact");
    }

    std::printf("[PASS] test_reader_reads_and_slab (io_uring=%s, fixed=%s, o_direct=%s)\n",
                reader.using_io_uring() ? "ON" : "OFF(pread)",
                reader.buffers_registered() ? "ON" : "OFF",
                reader.is_o_direct() ? "ON" : "OFF");
}

void test_apst_keepalive(const std::string& shard_path) {
    using namespace ds41::engram;

    // 1. Interval clamping [5, 10]
    CHECK(EngramApstKeepalive::clamp_interval_ms(1) == kMinApstIntervalMs, "clamp low -> 5");
    CHECK(EngramApstKeepalive::clamp_interval_ms(7) == 7, "7 unchanged");
    CHECK(EngramApstKeepalive::clamp_interval_ms(25) == kMaxApstIntervalMs, "clamp high -> 10");

    // 2. Active ticks with 5 ms interval
    {
        EngramApstKeepalive ka;
        CHECK(ka.start(shard_path, 5, true), "keepalive start(5ms) succeeded");
        CHECK(ka.is_running(), "keepalive running");
        CHECK(ka.interval_ms() == 5, "interval is 5ms");
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const uint64_t ticks = ka.ticks_completed();
        const uint64_t errs  = ka.read_errors();
        ka.stop();
        CHECK(!ka.is_running(), "keepalive stopped");
        CHECK(ticks >= 3u, "at least 3 ticks completed in 40ms");
        CHECK(errs == 0u, "zero read errors");
        // Double stop is safe no-op
        ka.stop();
    }

    // 3. RAII destructor wakes immediately via condition_variable (no 10 ms sleep hang!)
    {
        auto t0 = std::chrono::steady_clock::now();
        {
            EngramApstKeepalive ka;
            CHECK(ka.start(shard_path, 10, true), "keepalive start(10ms) succeeded");
            // Wait until initial tick finishes so worker is parked in cv_.wait_for(10ms)
            while (ka.ticks_completed() == 0u) {
                std::this_thread::yield();
            }
            t0 = std::chrono::steady_clock::now();
            // Scope exit invokes ~EngramApstKeepalive() -> stop()
        }
        const double stop_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(stop_ms < 5.0, "RAII destructor woke in < 5 ms (no 10 ms sleep hang)");
        std::printf("[PASS] test_apst_keepalive (RAII stop latency = %.3f ms)\n", stop_ms);
    }
}

void test_fence_and_pin() {
    using namespace ds41::engram;
    host_to_gpu_dma_fence();
    CHECK(!pin_thread_x925(-1), "pin_thread_x925(-1) safely returns false");
    std::printf("[PASS] test_fence_and_pin\n");
}

void test_astra63_uring_p0_p1_regressions(const std::string& shard_path) {
    using namespace ds41::engram;

    // P0-09: Independent per-SQE CQE tracking (duplicate & foreign CQEs do NOT advance matched_count)
    {
        detail::CqeBatchTracker tr;
        tr.reset(1000u, 3u);
        tr.set_expected_len(0u, 4096u);
        tr.set_expected_len(1u, 4096u);
        tr.set_expected_len(2u, 4096u);
        uint64_t bytes = 0u;

        // Out-of-order valid completion for idx 2
        CHECK(tr.record_cqe(1002u, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::MatchedOk,
              "idx 2 matched ok");
        CHECK(tr.matched_count() == 1u && !tr.poison_required(), "matched_count == 1");

        // Duplicate CQE for idx 2 MUST NOT increment matched_count and MUST require poison!
        CHECK(tr.record_cqe(1002u, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::Duplicate,
              "duplicate CQE detected");
        CHECK(tr.matched_count() == 1u, "duplicate did not inflate matched_count");
        CHECK(tr.poison_required(), "duplicate requires ring poison");

        // Foreign/stale CQE outside [1000, 1003) MUST NOT increment matched_count!
        CHECK(tr.record_cqe(999u, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::Foreign,
              "stale CQE < base_id rejected");
        CHECK(tr.record_cqe(1003u, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::Foreign,
              "foreign CQE >= base_id+count rejected");
        CHECK(tr.matched_count() == 1u && !tr.all_seen(3u), "still only 1 unique SQE matched");

        // Complete remaining idx 0 (ok) and idx 1 (I/O error)
        CHECK(tr.record_cqe(1000u, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::MatchedOk,
              "idx 0 matched ok");
        CHECK(tr.record_cqe(1001u, -EIO, bytes) == detail::CqeBatchTracker::CqeOutcome::MatchedIoError,
              "idx 1 io error recorded");
        CHECK(tr.matched_count() == 3u && tr.all_seen(3u) && tr.any_io_error(),
              "all 3 unique SQEs tracked independently");
        CHECK(bytes == 8192u, "bytes counted only valid matched CQEs");

        // Healthy batch without duplicates/foreigns does NOT require poisoning on clean IO error
        detail::CqeBatchTracker clean_err;
        clean_err.reset(2000u, 1u);
        clean_err.set_expected_len(0u, 4096u);
        uint64_t b2 = 0u;
        CHECK(clean_err.record_cqe(2000u, 0, b2) == detail::CqeBatchTracker::CqeOutcome::MatchedIoError,
              "EOF short read recorded as IO error");
        CHECK(clean_err.all_seen(1u) && !clean_err.poison_required(),
              "clean EOF does not poison healthy ring");
    }

    // P1-01: O_DIRECT 4 KiB alignment validation & MDTS >= 4096 / 4 KiB multiple enforcement
    {
        std::vector<uint8_t> tmp(8192u, 0u);
        std::vector<ReadSegment> segs;
        ReadRequest r{0u, tmp.data(), 4096u};
        CHECK(!split_requests_for_mdts(&r, 1u, 2048u, segs), "mdts < 4096 rejected");
        CHECK(!split_requests_for_mdts(&r, 1u, 6144u, segs), "non-4K-aligned mdts rejected");
        CHECK(split_requests_for_mdts(&r, 1u, 4096u, segs) && segs.size() == 1u, "4K mdts accepted");

        RawUringEngramReader bad_mdts;
        ReaderOptions bad_opts;
        bad_opts.max_sqe_bytes = 2048u;
        CHECK(!bad_mdts.open(shard_path, bad_opts), "open rejects mdts < 4096");
        bad_opts.max_sqe_bytes = 6144u;
        CHECK(!bad_mdts.open(shard_path, bad_opts), "open rejects non-4K mdts");

        // Open reader with strict O_DIRECT alignment enforcement (works on both macOS & Linux)
        ReaderOptions strict_opts;
        strict_opts.use_o_direct               = true;
        strict_opts.allow_o_direct_fallback    = true;
        strict_opts.enforce_o_direct_alignment = true;
        strict_opts.slab_bytes                 = 256u * 1024u;
        RawUringEngramReader strict_reader;
        CHECK(strict_reader.open(shard_path, strict_opts), "strict alignment reader opened");
        CHECK(!strict_reader.is_ring_poisoned(), "fresh ring not poisoned");

        auto* base = static_cast<uint8_t*>(strict_reader.slab_data());
        // Unaligned file_offset -> rejected
        ReadRequest bad_off{512u, base, 4096u};
        CHECK(!strict_reader.read_batch(&bad_off, 1u, ReadMode::Auto), "unaligned file_offset rejected");
        // Unaligned byte_len -> rejected
        ReadRequest bad_len{4096u, base, 512u};
        CHECK(!strict_reader.read_batch(&bad_len, 1u, ReadMode::Auto), "unaligned byte_len rejected");
        // Unaligned dst_buf -> rejected
        ReadRequest bad_dst{4096u, base + 64u, 4096u};
        CHECK(!strict_reader.read_batch(&bad_dst, 1u, ReadMode::Auto), "unaligned dst_buf rejected");
        // Properly 4 KiB-aligned request -> succeeds bit-exact
        ReadRequest good{4096u, base, 4096u};
        std::memset(base, 0, 4096u);
        CHECK(strict_reader.read_batch(&good, 1u, ReadMode::Auto), "aligned O_DIRECT read succeeds");
        CHECK(verify_pattern(base, 4096u, 4096u), "aligned O_DIRECT read bit-exact");
    }

    // P1-02: Checked slab size rounding (reject raw_bytes > SIZE_MAX - 65535)
    {
        size_t out_sz = 0u;
        const size_t max_sz = std::numeric_limits<size_t>::max();
        CHECK(!detail::round_up_size_checked(max_sz, kSlabAlignBytes, out_sz), "SIZE_MAX overflows");
        CHECK(!detail::round_up_size_checked(max_sz - 65534u, kSlabAlignBytes, out_sz),
              "SIZE_MAX - 65534 overflows");
        CHECK(detail::round_up_size_checked(max_sz - 65535u, kSlabAlignBytes, out_sz) &&
                  out_sz == max_sz - 65535u,
              "SIZE_MAX - 65535 exact multiple succeeds");

        RawUringEngramReader ovf_reader;
        ReaderOptions ovf_opts;
        ovf_opts.slab_bytes = max_sz - 128u;
        CHECK(!ovf_reader.open(shard_path, ovf_opts), "open rejects slab_bytes overflow");
        CHECK(!ovf_reader.is_open() && ovf_reader.slab_data() == nullptr && ovf_reader.slab_bytes() == 0u,
              "failed open leaves reader cleanly closed");
    }

    // P0-10: Concurrent start()/stop() lifecycle stress test on EngramApstKeepalive
    {
        EngramApstKeepalive ka;
        std::vector<std::thread> threads;
        constexpr int kThreads = 4;
        constexpr int kIters   = 25;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t]() {
                for (int i = 0; i < kIters; ++i) {
                    if (((t + i) & 1) == 0) {
                        (void)ka.start(shard_path, 5 + (i % 6), true);
                    } else {
                        ka.stop();
                    }
                    (void)ka.is_running();
                    (void)ka.interval_ms();
                    (void)ka.ticks_completed();
                }
            });
        }
        for (auto& th : threads) th.join();
        ka.stop();
        CHECK(!ka.is_running(), "keepalive stopped cleanly after concurrent start/stop stress");
        CHECK(ka.read_errors() == 0u, "zero read errors during concurrent start/stop stress");
    }

    std::printf("[PASS] test_astra63_uring_p0_p1_regressions (P0-09, P0-10 concurrent stress, P1-01, P1-02)\n");
}

void test_engram_coalesce_env_and_validation(const std::string& shard_path) {
    using namespace ds41::engram;

    // 1. Env parser helpers
    CHECK(parse_engram_coalesce_enabled(nullptr), "null defaults to enabled");
    CHECK(parse_engram_coalesce_enabled(""), "empty defaults to enabled");
    CHECK(parse_engram_coalesce_enabled("1"), "1 enabled");
    CHECK(parse_engram_coalesce_enabled("true"), "true enabled");
    CHECK(parse_engram_coalesce_enabled("TRUE"), "TRUE enabled");
    CHECK(parse_engram_coalesce_enabled("on"), "on enabled");
    CHECK(parse_engram_coalesce_enabled("yes"), "yes enabled");
    CHECK(!parse_engram_coalesce_enabled("0"), "0 disabled");
    CHECK(!parse_engram_coalesce_enabled("false"), "false disabled");
    CHECK(!parse_engram_coalesce_enabled("FALSE"), "FALSE disabled");
    CHECK(!parse_engram_coalesce_enabled("off"), "off disabled");
    CHECK(!parse_engram_coalesce_enabled("no"), "no disabled");
    CHECK(parse_engram_coalesce_enabled("garbage"), "unrecognized defaults to enabled");

    CHECK(parse_engram_coalesce_gap_pages(nullptr, 0u) == 0u, "null gap -> default 0");
    CHECK(parse_engram_coalesce_gap_pages("", 2u) == 2u, "empty gap -> custom default 2");
    CHECK(parse_engram_coalesce_gap_pages("0", 3u) == 0u, "explicit 0");
    CHECK(parse_engram_coalesce_gap_pages("3", 0u) == 3u, "explicit 3");
    CHECK(parse_engram_coalesce_gap_pages("-5", 1u) == 1u, "negative -> default");
    CHECK(parse_engram_coalesce_gap_pages("xyz", 2u) == 2u, "non-numeric -> default");
    CHECK(parse_engram_coalesce_gap_pages("999999", 0u) == kMaxCoalesceGapPages, "clamped to max");

    // Verify getenv wrappers
    ::setenv("DS41_ENGRAM_COALESCE", "0", 1);
    CHECK(!engram_coalesce_enabled_from_env(), "env DS41_ENGRAM_COALESCE=0");
    ::setenv("DS41_ENGRAM_COALESCE", "1", 1);
    CHECK(engram_coalesce_enabled_from_env(), "env DS41_ENGRAM_COALESCE=1");
    ::unsetenv("DS41_ENGRAM_COALESCE");
    CHECK(engram_coalesce_enabled_from_env(), "unset DS41_ENGRAM_COALESCE defaults true");

    ::setenv("DS41_ENGRAM_COALESCE_GAP_PAGES", "2", 1);
    CHECK(engram_coalesce_gap_pages_from_env() == 2u, "env gap=2");
    ::unsetenv("DS41_ENGRAM_COALESCE_GAP_PAGES");
    CHECK(engram_coalesce_gap_pages_from_env() == kDefaultCoalesceGapPages, "unset gap default");

    // 2. Empty batch & invalid arguments
    ReaderOptions opts;
    opts.enforce_o_direct_alignment = true;
    opts.slab_bytes                 = 256u * 1024u;
    RawUringEngramReader reader;
    CHECK(reader.open(shard_path, opts), "coalesce validation reader open");
    SlabLease lease = reader.acquire_slab_lease();
    CHECK(static_cast<bool>(lease), "lease valid");

    EngramCoalescingPlan plan;
    CHECK(plan.build(nullptr, 0u), "empty build succeeds");
    CHECK(plan.empty() && plan.runs().empty() && plan.sorted_tasks().empty(), "empty plan state");
    std::vector<uint8_t> dst(264u, 0xCCu);
    CHECK(plan.execute_and_scatter(reader, lease, dst.data(), 264u, 264u), "empty execute succeeds");
    CHECK(dst[0] == 0xCCu && dst.back() == 0xCCu, "empty execute does not touch dst");

    // Invalid build args
    CoalescedPageTask good_task{4096u, 0u, 264u, 0u};
    CHECK(!plan.build(nullptr, 1u), "null tasks with n>0 rejected");
    CHECK(!plan.build(&good_task, 1u, 0u, 0u), "max_run_bytes=0 rejected");
    CHECK(!plan.build(&good_task, 1u, 2048u, 0u), "max_run_bytes<4K rejected");
    CHECK(!plan.build(&good_task, 1u, 6144u, 0u), "non-4K max_run_bytes rejected");

    CoalescedPageTask bad_unaligned{512u, 0u, 0u, 0u};
    CHECK(!plan.build(&bad_unaligned, 1u), "unaligned page_offset rejected");
    CoalescedPageTask bad_in_page{4096u, 0u, 4096u, 0u};
    CHECK(!plan.build(&bad_in_page, 1u), "in_page >= 4096 rejected");
    CoalescedPageTask bad_ovf{std::numeric_limits<uint64_t>::max() - 4095u, 0u, 0u, 0u};
    CHECK(!plan.build(&bad_ovf, 1u), "page_offset uint64 wrap rejected");

    // Invalid execute args (no OOB writes!)
    CoalescedPageTask straddle_task{4096u, 0u, 4000u, 0u};
    CHECK(plan.build(&straddle_task, 1u), "in_page=4000 builds");
    std::fill(dst.begin(), dst.end(), 0xEEu);
    CHECK(!plan.execute_and_scatter(reader, lease, dst.data(), 264u, 264u),
          "in_page + slice_bytes > 4096 rejected");
    CHECK(dst[0] == 0xEEu, "rejected execute leaves dst untouched");

    CHECK(plan.build(&good_task, 1u), "single valid task builds");
    CHECK(!plan.execute_and_scatter(reader, lease, dst.data(), 128u, 264u), "slice_bytes > row_bytes rejected");
    CHECK(!plan.execute_and_scatter(reader, lease, dst.data(), 264u, 264u, ReadMode::Auto, 0u),
          "raw_idx >= dst_row_capacity rejected");
    CHECK(!plan.execute_and_scatter(reader, lease, nullptr, 264u, 264u), "null dst rejected");

    // EOF rejection
    CoalescedPageTask eof_task{2u * 1024u * 1024u, 0u, 0u, 0u};
    CHECK(plan.build(&eof_task, 1u), "eof task builds");
    CHECK(!plan.execute_and_scatter(reader, lease, dst.data(), 264u, 264u), "EOF run rejected cleanly");

    std::printf("[PASS] test_engram_coalesce_env_and_validation\n");
}

void test_engram_coalesce_parity_and_patterns(const std::string& shard_path) {
    using namespace ds41::engram;

    static constexpr size_t   kRowBytes     = 264u;
    static constexpr size_t   kRowsPerPage  = kPageBytes / kRowBytes; // 15
    static constexpr uint64_t kTotalPages   = (2u * 1024u * 1024u) / kPageBytes; // 512
    static constexpr uint8_t  kGuardByte    = 0x5Au;
    static constexpr size_t   kGuardBytes   = 4096u;

    ReaderOptions opts;
    opts.use_o_direct               = true;
    opts.allow_o_direct_fallback    = true;
    opts.enforce_o_direct_alignment = true;
    opts.max_sqe_bytes              = kDefaultMdtsBytes; // 128 KiB
    opts.slab_bytes                 = 256u * 1024u;
    RawUringEngramReader reader;
    CHECK(reader.open(shard_path, opts), "parity reader open");
    SlabLease lease = reader.acquire_slab_lease();

    // Naive per-page pread reference (mirrors ExternalEngramStore unordered_map path)
    auto run_naive_reference = [&](const std::vector<CoalescedPageTask>& tasks,
                                   size_t n_rows,
                                   size_t row_stride,
                                   uint32_t slice_bytes,
                                   std::vector<uint8_t>& out_ref) {
        out_ref.assign(n_rows * row_stride, kGuardByte);
        std::unordered_map<uint64_t, std::vector<uint8_t>> page_bufs;
        std::vector<uint8_t> aligned_storage;
        void* page_mem = nullptr;
        if (::posix_memalign(&page_mem, kPageBytes, kPageBytes) != 0 || !page_mem) {
            CHECK(false, "posix_memalign ref failed");
        }
        for (const auto& t : tasks) {
            auto it = page_bufs.find(t.page_offset);
            if (it == page_bufs.end()) {
                ReadRequest req{t.page_offset, page_mem, static_cast<uint32_t>(kPageBytes)};
                CHECK(reader.read_batch(&req, 1u, ReadMode::Pread), "naive pread succeeded");
                std::vector<uint8_t> copy(static_cast<uint8_t*>(page_mem),
                                          static_cast<uint8_t*>(page_mem) + kPageBytes);
                it = page_bufs.emplace(t.page_offset, std::move(copy)).first;
            }
            std::memcpy(out_ref.data() + static_cast<size_t>(t.raw_idx) * row_stride,
                        it->second.data() + t.in_page,
                        slice_bytes);
        }
        std::free(page_mem);
    };

    auto verify_coalesced_exact = [&](const char* label,
                                      const std::vector<CoalescedPageTask>& tasks,
                                      size_t n_rows,
                                      uint32_t max_run_bytes,
                                      uint32_t max_gap_pages,
                                      RawUringEngramReader& exec_reader,
                                      SlabLease& exec_lease,
                                      EngramCoalescingPlan& plan,
                                      size_t row_stride = 264u,
                                      uint32_t slice_bytes = 264u) {
        std::vector<uint8_t> ref;
        run_naive_reference(tasks, n_rows, row_stride, slice_bytes, ref);

        // Allocate padded destination buffer with leading and trailing guard zones for OOB detection
        std::vector<uint8_t> guarded(kGuardBytes + n_rows * row_stride + kGuardBytes, kGuardByte);
        uint8_t* dst = guarded.data() + kGuardBytes;

        CHECK(plan.build(tasks.data(), tasks.size(), max_run_bytes, max_gap_pages), label);
        for (const auto& run : plan.runs()) {
            CHECK((run.file_offset % kPageBytes) == 0u, "run file_offset 4K aligned");
            CHECK(run.byte_len >= kPageBytes && run.byte_len <= max_run_bytes &&
                      (run.byte_len % kPageBytes) == 0u,
                  "run byte_len valid and <= max_run_bytes");
        }
        CHECK(plan.execute_and_scatter(exec_reader, exec_lease, dst, row_stride, slice_bytes,
                                       ReadMode::Auto, n_rows),
              label);

        CHECK(std::memcmp(dst, ref.data(), ref.size()) == 0, "0-ULP bit-exact parity vs naive pread");
        for (size_t g = 0; g < kGuardBytes; ++g) {
            CHECK(guarded[g] == kGuardByte, "no leading OOB write");
            CHECK(guarded[kGuardBytes + n_rows * row_stride + g] == kGuardByte, "no trailing OOB write");
        }
    };

    EngramCoalescingPlan plan;

    // 1. Single row at offset 0 and last page
    {
        std::vector<CoalescedPageTask> t0 = {{0u, 0u, 0u, 0u}};
        verify_coalesced_exact("single row page 0", t0, 1u, 128u * 1024u, 0u, reader, lease, plan);
        std::vector<CoalescedPageTask> tlast = {{(kTotalPages - 1u) * kPageBytes, 0u, 14u * 264u, 0u}};
        verify_coalesced_exact("single row last page", tlast, 1u, 128u * 1024u, 0u, reader, lease, plan);
    }

    // 2. Heavy duplicates: 150 rows landing on just 10 unique non-contiguous pages
    {
        std::vector<CoalescedPageTask> tasks;
        tasks.reserve(150u);
        for (uint32_t i = 0u; i < 150u; ++i) {
            const uint64_t page = ((i * 7u) % 10u) * 20u; // spaced by 20 pages -> 10 isolated pages
            const uint16_t in_p = static_cast<uint16_t>((i % kRowsPerPage) * kRowBytes);
            tasks.push_back({page * kPageBytes, i, in_p, static_cast<uint16_t>(i)});
        }
        verify_coalesced_exact("duplicate pages", tasks, 150u, 128u * 1024u, 0u, reader, lease, plan);
        CHECK(plan.stats().unique_pages == 10u, "deduped to 10 unique pages");
        CHECK(plan.stats().coalesced_runs == 10u, "10 isolated runs");
        CHECK(plan.stats().total_read_bytes == 10u * kPageBytes, "reads only 10 pages");
    }

    // 3. Contiguous 100-page range (400 KiB) clamped to MDTS = 128 KiB -> 128 + 128 + 128 + 16 = 4 runs
    {
        std::vector<CoalescedPageTask> tasks;
        for (uint32_t i = 0u; i < 100u; ++i) {
            // Reverse/shuffled insertion order to prove physical-offset sorting!
            const uint64_t page = 50u + ((i * 37u) % 100u);
            const uint16_t in_p = static_cast<uint16_t>(((i * 5u) % kRowsPerPage) * kRowBytes);
            tasks.push_back({page * kPageBytes, i, in_p, 0u});
        }
        reader.reset_stats();
        verify_coalesced_exact("contiguous MDTS split", tasks, 100u, 128u * 1024u, 0u, reader, lease, plan);
        CHECK(plan.stats().unique_pages == 100u, "100 unique contiguous pages");
        CHECK(plan.stats().coalesced_runs == 4u, "100 pages @ 128KiB -> 4 runs (32+32+32+4)");
        CHECK(plan.runs()[0].byte_len == 128u * 1024u &&
                  plan.runs()[1].byte_len == 128u * 1024u &&
                  plan.runs()[2].byte_len == 128u * 1024u &&
                  plan.runs()[3].byte_len == 16u * 1024u,
              "exact run lengths 128+128+128+16 KiB");
        CHECK(plan.stats().gap_pages_read == 0u, "zero gap pages on contiguous range");
        CHECK(reader.stats().mdts_splits == 0u, "0 extra MDTS splits needed in reader");
    }

    // 4. Gap-coalesced pattern: pages at {0, 2, 4, 8, 9, 13, 20} (gaps = 1, 1, 3, 0, 3, 6)
    {
        const uint64_t pages[] = {20u, 4u, 9u, 0u, 13u, 8u, 2u};
        std::vector<CoalescedPageTask> tasks;
        for (uint32_t i = 0u; i < 7u; ++i) {
            tasks.push_back({pages[i] * kPageBytes, i, static_cast<uint16_t>((i % kRowsPerPage) * kRowBytes), 0u});
        }
        // gap=0: {0}, {2}, {4}, {8,9}, {13}, {20} -> 6 runs, 0 gap pages
        verify_coalesced_exact("gap=0", tasks, 7u, 128u * 1024u, 0u, reader, lease, plan);
        CHECK(plan.stats().coalesced_runs == 6u && plan.stats().gap_pages_read == 0u, "gap=0 -> 6 runs");

        // gap=1: {0..4}, {8,9}, {13}, {20} -> 4 runs, 2 gap pages (pages 1 and 3)
        verify_coalesced_exact("gap=1", tasks, 7u, 128u * 1024u, 1u, reader, lease, plan);
        CHECK(plan.stats().coalesced_runs == 4u && plan.stats().gap_pages_read == 2u, "gap=1 -> 4 runs, 2 gaps");

        // gap=3: {0..13}, {20} -> 2 runs, 8 gap pages (1,3,5,6,7,10,11,12)
        verify_coalesced_exact("gap=3", tasks, 7u, 128u * 1024u, 3u, reader, lease, plan);
        CHECK(plan.stats().coalesced_runs == 2u && plan.stats().gap_pages_read == 8u, "gap=3 -> 2 runs, 8 gaps");
    }

    // 5. Large random + multi-slab overflow (small 64 KiB slab reading > 1 MiB total!)
    //    AND oversized single run (256 KiB run on 64 KiB slab -> sub-windowed Case B!)
    {
        ReaderOptions small_slab_opts = opts;
        small_slab_opts.slab_bytes    = 64u * 1024u; // 16 pages
        small_slab_opts.max_sqe_bytes = 64u * 1024u;
        RawUringEngramReader small_reader;
        CHECK(small_reader.open(shard_path, small_slab_opts), "64KiB slab reader open");
        SlabLease small_lease = small_reader.acquire_slab_lease();
        CHECK(small_lease.bytes() == 64u * 1024u, "64KiB slab exact");

        std::vector<CoalescedPageTask> rand_tasks;
        rand_tasks.reserve(2000u);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto next_rng = [&]() -> uint64_t {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        for (uint32_t i = 0u; i < 2000u; ++i) {
            const uint64_t page = next_rng() % kTotalPages;
            const uint16_t in_p = static_cast<uint16_t>((next_rng() % kRowsPerPage) * kRowBytes);
            rand_tasks.push_back({page * kPageBytes, i, in_p, static_cast<uint16_t>(i)});
        }

        // Multi-slab paging with max_run_bytes = 64 KiB (total read > 1.5 MiB -> >24 slab batches!)
        small_reader.reset_stats();
        verify_coalesced_exact("random multi-slab gap=0", rand_tasks, 2000u, 64u * 1024u, 0u,
                               small_reader, small_lease, plan);
        CHECK(small_reader.stats().batches_completed > 10u, "multi-slab issued >10 batches");

        // Oversized single run (> slab_bytes): max_run_bytes = 256 KiB on 64 KiB slab with gap=2
        verify_coalesced_exact("random oversized-run on 64KiB slab gap=2", rand_tasks, 2000u,
                               256u * 1024u, 2u, small_reader, small_lease, plan);

        // Partial slice scatter: row_bytes=264, slice_bytes=256 (leaves last 8 bytes of every row untouched!)
        verify_coalesced_exact("partial slice 256/264", rand_tasks, 2000u, 128u * 1024u, 1u,
                               reader, lease, plan, 264u, 256u);
    }

    // 6. Deadline-striped partitioning (build_striped + execute_stripe_and_scatter)
    {
        constexpr uint32_t kNumTasks    = 512u;
        constexpr uint32_t kStripeRows  = 64u; // 8 stripes: deadlines [0..63], [64..127], ..., [448..511]
        std::vector<CoalescedPageTask> tasks;
        tasks.reserve(kNumTasks);
        uint64_t rng = 0xCAFEBABE13370001ULL;
        auto next_rng = [&]() -> uint64_t {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        for (uint32_t i = 0u; i < kNumTasks; ++i) {
            // Scramble insertion order so deadlines are thoroughly unsorted on input
            const uint32_t raw_i    = (i * 197u + 13u) % kNumTasks;
            const uint64_t page     = next_rng() % kTotalPages;
            const uint16_t in_p     = static_cast<uint16_t>((next_rng() % kRowsPerPage) * kRowBytes);
            const uint16_t deadline = static_cast<uint16_t>(raw_i);
            tasks.push_back({page * kPageBytes, raw_i, in_p, deadline});
        }

        std::vector<uint8_t> ref;
        run_naive_reference(tasks, kNumTasks, kRowBytes, static_cast<uint32_t>(kRowBytes), ref);

        EngramCoalescingPlan striped_plan;
        CHECK(striped_plan.build_striped(tasks.data(), tasks.size(), kStripeRows, 128u * 1024u, 1u),
              "build_striped succeeded");
        CHECK(striped_plan.stripes().size() == 8u, "8 deadline stripes created");
        CHECK(striped_plan.stats().stripe_count == 8u, "stats.stripe_count == 8");

        // Verify strict stripe ordering & non-crossing runs
        for (size_t s = 0u; s < striped_plan.stripes().size(); ++s) {
            const auto& sr = striped_plan.stripes()[s];
            CHECK(sr.stripe_id == static_cast<uint32_t>(s), "stripes strictly ordered 0..7");
            uint64_t prev_off = 0u;
            for (uint32_t ri = sr.run_begin; ri < sr.run_end; ++ri) {
                const auto& run = striped_plan.runs()[ri];
                if (ri > sr.run_begin) {
                    CHECK(run.file_offset > prev_off, "runs within stripe strictly ascending");
                }
                prev_off = run.file_offset;
                for (uint32_t ti = run.task_begin; ti < run.task_end; ++ti) {
                    const uint32_t tid_stripe =
                        static_cast<uint32_t>(striped_plan.sorted_tasks()[ti].deadline) / kStripeRows;
                    CHECK(tid_stripe == sr.stripe_id, "no task crosses stripe boundary");
                }
            }
        }

        // Execute one stripe at a time; verify ONLY completed stripes are populated!
        std::vector<uint8_t> dst(kNumTasks * kRowBytes, kGuardByte);
        for (size_t s = 0u; s < striped_plan.stripes().size(); ++s) {
            CHECK(striped_plan.execute_stripe_and_scatter(
                      s, reader, lease, dst.data(), kRowBytes, static_cast<uint32_t>(kRowBytes),
                      ReadMode::Auto, kNumTasks),
                  "execute_stripe_and_scatter succeeded");
            // Every row in stripe <= s must match ref; every row in stripe > s must still be untouched sentinel!
            for (uint32_t r = 0u; r < kNumTasks; ++r) {
                const size_t r_stripe = r / kStripeRows;
                const uint8_t* got = dst.data() + static_cast<size_t>(r) * kRowBytes;
                const uint8_t* exp = ref.data() + static_cast<size_t>(r) * kRowBytes;
                if (r_stripe <= s) {
                    CHECK(std::memcmp(got, exp, kRowBytes) == 0, "completed stripe row bit-exact");
                } else {
                    for (size_t b = 0u; b < kRowBytes; ++b) {
                        CHECK(got[b] == kGuardByte, "future stripe untouched before its turn");
                    }
                }
            }
        }

        // Also test in-place build_striped(stripe_rows) overload using mutable_tasks()
        striped_plan.mutable_tasks() = tasks;
        CHECK(striped_plan.build_striped(kStripeRows, 128u * 1024u, 0u), "in-place build_striped ok");
        std::fill(dst.begin(), dst.end(), kGuardByte);
        CHECK(striped_plan.execute_and_scatter(reader, lease, dst.data(), kRowBytes,
                                               static_cast<uint32_t>(kRowBytes), ReadMode::Auto, kNumTasks),
              "full execute after in-place build_striped ok");
        CHECK(std::memcmp(dst.data(), ref.data(), ref.size()) == 0, "in-place build_striped 0-ULP exact");
    }

    // 7. Zero per-step heap churn once warmed via reserve()
    {
        EngramCoalescingPlan warm_plan;
        warm_plan.reserve(1024u, 1024u);

        std::vector<CoalescedPageTask> tasks(512u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            tasks[i] = {((i * 19u) % kTotalPages) * kPageBytes, i,
                        static_cast<uint16_t>((i % kRowsPerPage) * kRowBytes), static_cast<uint16_t>(i)};
        }
        std::vector<uint8_t> dst(512u * kRowBytes, 0u);
        CHECK(warm_plan.build(tasks.data(), tasks.size(), 128u * 1024u, 1u), "warmup build");
        CHECK(warm_plan.execute_and_scatter(reader, lease, dst.data(), kRowBytes,
                                            static_cast<uint32_t>(kRowBytes)),
              "warmup execute");

        const void*  tasks_ptr0 = warm_plan.sorted_tasks().data();
        const size_t tasks_cap0 = warm_plan.sorted_tasks().capacity();
        const void*  runs_ptr0  = warm_plan.runs().data();
        const size_t runs_cap0  = warm_plan.runs().capacity();

        for (int iter = 0; iter < 20; ++iter) {
            for (uint32_t i = 0u; i < 512u; ++i) {
                tasks[i].page_offset = (((i * 31u + static_cast<uint32_t>(iter) * 7u) % kTotalPages)) * kPageBytes;
            }
            CHECK(warm_plan.build(tasks.data(), tasks.size(), 128u * 1024u, 1u), "steady build");
            CHECK(warm_plan.execute_and_scatter(reader, lease, dst.data(), kRowBytes,
                                                static_cast<uint32_t>(kRowBytes)),
                  "steady execute");
            CHECK(warm_plan.sorted_tasks().data() == tasks_ptr0 &&
                      warm_plan.sorted_tasks().capacity() == tasks_cap0,
                  "zero sorted_tasks reallocation");
            CHECK(warm_plan.runs().data() == runs_ptr0 &&
                      warm_plan.runs().capacity() == runs_cap0,
                  "zero runs reallocation");
        }
    }

    // 8. Verify LSD radix sort (n >= 256) matches exact std::sort order for high 64-bit offsets & >256 stripes
    {
        std::vector<CoalescedPageTask> big_tasks(1024u);
        uint64_t rng = 0xDEADBEEFCAFE1234ULL;
        auto next_rng = [&]() -> uint64_t {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        for (uint32_t i = 0u; i < 1024u; ++i) {
            // Mix low pages, 40-bit file offsets (> 1 TiB), duplicates, and deadlines across 300+ stripes
            const uint64_t page = (i % 4u == 0u) ? (next_rng() % 32u)
                                                 : ((1ULL << 28u) + (next_rng() % 500000u));
            const uint16_t in_p = static_cast<uint16_t>((next_rng() % kRowsPerPage) * kRowBytes);
            const uint16_t ddl  = static_cast<uint16_t>(next_rng() % 320u);
            big_tasks[i]        = {page * kPageBytes, i, in_p, ddl};
        }

        EngramCoalescingPlan rplan;
        CHECK(rplan.build(big_tasks.data(), big_tasks.size(), 128u * 1024u, 0u), "radix unstriped build");
        auto ref_unstriped = big_tasks;
        std::sort(ref_unstriped.begin(), ref_unstriped.end(),
                  [](const CoalescedPageTask& a, const CoalescedPageTask& b) noexcept {
                      if (a.page_offset != b.page_offset) return a.page_offset < b.page_offset;
                      if (a.in_page != b.in_page) return a.in_page < b.in_page;
                      if (a.raw_idx != b.raw_idx) return a.raw_idx < b.raw_idx;
                      return a.deadline < b.deadline;
                  });
        CHECK(rplan.sorted_tasks().size() == ref_unstriped.size(), "radix unstriped size");
        for (size_t i = 0u; i < ref_unstriped.size(); ++i) {
            const auto& a = rplan.sorted_tasks()[i];
            const auto& b = ref_unstriped[i];
            CHECK(a.page_offset == b.page_offset && a.in_page == b.in_page &&
                      a.raw_idx == b.raw_idx && a.deadline == b.deadline,
                  "radix unstriped matches std::sort exactly");
        }

        // Striped with stripe_rows = 1 -> >256 stripes (tests 2-pass stripe radix!)
        CHECK(rplan.build_striped(big_tasks.data(), big_tasks.size(), 1u, 128u * 1024u, 0u),
              "radix striped (>256 stripes) build");
        auto ref_striped = big_tasks;
        std::sort(ref_striped.begin(), ref_striped.end(),
                  [](const CoalescedPageTask& a, const CoalescedPageTask& b) noexcept {
                      if (a.deadline != b.deadline) return a.deadline < b.deadline;
                      if (a.page_offset != b.page_offset) return a.page_offset < b.page_offset;
                      if (a.in_page != b.in_page) return a.in_page < b.in_page;
                      return a.raw_idx < b.raw_idx;
                  });
        for (size_t i = 0u; i < ref_striped.size(); ++i) {
            const auto& a = rplan.sorted_tasks()[i];
            const auto& b = ref_striped[i];
            CHECK(a.page_offset == b.page_offset && a.in_page == b.in_page &&
                      a.raw_idx == b.raw_idx && a.deadline == b.deadline,
                  "radix striped matches std::sort exactly");
        }
    }

    std::printf("[PASS] test_engram_coalesce_parity_and_patterns (0-ULP exact, multi-slab, MDTS, gap, striped, 0-churn)\n");
}

void test_pass13b_reducescatter_fused_zero_copy() {
    // Verify Pass 13B Phase 1 + Fused Zero-Copy Phase 2 disjoint-owner BF16 ReduceScatter
    // across 4 ranks, multiple sizes (including non-chunk-multiple tails), and chunk limits.
    const size_t test_sizes[]  = {4u, 100u, 4096u, 12348u, 65536u};
    const size_t test_chunks[] = {1u, 17u, 1024u, 4u * 1024u * 1024u};

    uint64_t rng = 0x13B5EEDCAFE42ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    for (size_t total_elems : test_sizes) {
        const size_t q_elems = total_elems / 4u;
        std::array<std::vector<uint16_t>, 4> orig;
        std::vector<uint16_t> expected(total_elems, 0u);
        for (int r = 0; r < 4; ++r) orig[r].assign(total_elems, 0u);

        // Disjoint owner per element: exactly one rank holds a non-zero BF16 pattern.
        for (size_t i = 0u; i < total_elems; ++i) {
            const int owner = static_cast<int>(next_u64() & 3u);
            uint16_t val = static_cast<uint16_t>((next_u64() & 0xFFFFu) | 1u);
            orig[owner][i] = val;
            expected[i] = val;
        }

        for (size_t max_elems : test_chunks) {
            auto bufs = orig;
            // Phase 1: exchange s_my = r^1 on link0 -> my_q = r
            for (size_t off = 0u; off < q_elems; off += max_elems) {
                const size_t cnt = std::min(max_elems, q_elems - off);
                std::array<std::vector<uint16_t>, 4> tx0;
                for (int r = 0; r < 4; ++r) {
                    const size_t s_my = static_cast<size_t>(r ^ 1);
                    tx0[r].assign(bufs[r].begin() + static_cast<std::ptrdiff_t>(s_my * q_elems + off),
                                  bufs[r].begin() + static_cast<std::ptrdiff_t>(s_my * q_elems + off + cnt));
                }
                for (int r = 0; r < 4; ++r) {
                    const int peer0 = r ^ 1;
                    const size_t my_q = static_cast<size_t>(r);
                    uint16_t* dst = bufs[r].data() + my_q * q_elems + off;
                    for (size_t k = 0u; k < cnt; ++k) dst[k] |= tx0[peer0][k];
                }
            }
            // Phase 2: fused zero-copy link0 -> tx1 -> link1 -> my_q (peer_q is read-only!)
            for (size_t off = 0u; off < q_elems; off += max_elems) {
                const size_t cnt = std::min(max_elems, q_elems - off);
                std::array<std::vector<uint16_t>, 4> tx0, tx1;
                for (int r = 0; r < 4; ++r) {
                    const size_t s_peer = static_cast<size_t>(r ^ 3);
                    tx0[r].assign(bufs[r].begin() + static_cast<std::ptrdiff_t>(s_peer * q_elems + off),
                                  bufs[r].begin() + static_cast<std::ptrdiff_t>(s_peer * q_elems + off + cnt));
                }
                for (int r = 0; r < 4; ++r) {
                    const int peer0 = r ^ 1;
                    const size_t peer_q = static_cast<size_t>(r ^ 2);
                    tx1[r].resize(cnt);
                    const uint16_t* peer_src = bufs[r].data() + peer_q * q_elems + off;
                    for (size_t k = 0u; k < cnt; ++k) tx1[r][k] = static_cast<uint16_t>(peer_src[k] | tx0[peer0][k]);
                }
                for (int r = 0; r < 4; ++r) {
                    const int peer1 = r ^ 2;
                    const size_t my_q = static_cast<size_t>(r);
                    uint16_t* dst = bufs[r].data() + my_q * q_elems + off;
                    for (size_t k = 0u; k < cnt; ++k) dst[k] |= tx1[peer1][k];
                }
            }
            // Verify 0-ULP bit-exact match on every rank's owned quarter AND peer_q untouched!
            for (int r = 0; r < 4; ++r) {
                const size_t my_q = static_cast<size_t>(r);
                const size_t peer_q = static_cast<size_t>(r ^ 2);
                for (size_t k = 0u; k < q_elems; ++k) {
                    CHECK(bufs[r][my_q * q_elems + k] == expected[my_q * q_elems + k],
                          "fused zero-copy reducescatter 0-ULP exact on rank quarter");
                    CHECK(bufs[r][peer_q * q_elems + k] == orig[r][peer_q * q_elems + k],
                          "fused zero-copy avoids intermediate DRAM write to peer_q");
                }
            }
        }
    }
    std::printf("[PASS] test_pass13b_reducescatter_fused_zero_copy\n");
}

void test_pass13b_prio_l1_and_deferred_commit() {
    // Verify Priority L1-before-L14 scheduling, deferred commit lifecycle, and cancel safety.
    struct Harness {
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<bool> cancel{false};
        bool stopping = false;
        bool prio_l1 = true;
        bool cur_fused = false;
        int cur_M = 0;
        uint64_t job_gen = 0u;
        std::array<bool, 2> ready{{false, false}};
        std::array<bool, 2> active{{false, false}};
        std::array<int, 2> start_order{{-1, -1}};
        std::array<int, 2> ready_order{{-1, -1}};
        std::array<int, 2> commit_done{{0, 0}};
        std::atomic<int> seq{0};
        std::array<std::thread, 2> threads;

        void start() {
            for (int li = 0; li < 2; ++li) {
                threads[li] = std::thread([this, li]() { loop(li); });
            }
        }
        void stop() {
            {
                std::lock_guard<std::mutex> lk(mu);
                cancel.store(true, std::memory_order_release);
                stopping = true;
                ++job_gen;
            }
            cv.notify_all();
            for (auto& t : threads) {
                if (t.joinable()) t.join();
            }
        }
        void launch(int M, bool fused, bool prio) {
            wait_idle();
            {
                std::lock_guard<std::mutex> lk(mu);
                cur_M = M;
                cur_fused = fused;
                prio_l1 = prio;
                ready = {false, false};
                active = {true, true};
                start_order = {-1, -1};
                ready_order = {-1, -1};
                commit_done = {0, 0};
                seq.store(0, std::memory_order_release);
                cancel.store(false, std::memory_order_release);
                ++job_gen;
            }
            cv.notify_all();
        }
        void finish_batch() {
            {
                std::lock_guard<std::mutex> lk(mu);
                cancel.store(true, std::memory_order_release);
            }
            cv.notify_all();
            wait_idle();
        }
        void wait_ready(int li) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return ready[li] || !active[li]; });
        }
        void wait_idle() {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return !active[0] && !active[1]; });
        }
        void loop(int li) {
            uint64_t seen = 0u;
            for (;;) {
                int M = 0;
                bool fused = false;
                bool prio = true;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return job_gen != seen || stopping; });
                    seen = job_gen;
                    if (stopping) return;
                    M = cur_M;
                    fused = cur_fused;
                    prio = prio_l1;
                }
                bool skip = cancel.load(std::memory_order_acquire);
                if (!skip && li == 1 && prio && !fused && M >= 256) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() {
                        return ready[0] || !active[0] || stopping ||
                               cancel.load(std::memory_order_acquire) || job_gen != seen;
                    });
                    if (stopping) return;
                    skip = cancel.load(std::memory_order_acquire) || (job_gen != seen);
                }
                bool need_defer = false;
                if (!skip) {
                    start_order[li] = seq.fetch_add(1, std::memory_order_acq_rel);
                    std::this_thread::sleep_for(std::chrono::milliseconds(li == 0 ? 12 : 4));
                    need_defer = (!fused && M >= 256);
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    ready_order[li] = seq.fetch_add(1, std::memory_order_acq_rel);
                    ready[li] = true;
                    if (!need_defer) active[li] = false;
                }
                cv.notify_all();
                if (need_defer) {
                    if (!cancel.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(6));
                        commit_done[li] = 1;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        active[li] = false;
                    }
                    cv.notify_all();
                }
            }
        }
    };

    Harness h;
    h.start();

    // 1. Prefill M=8192 with prio_l1=true: L1 MUST reach ready before L14 even starts!
    h.launch(8192, /*fused=*/false, /*prio=*/true);
    h.wait_ready(0);
    h.wait_ready(1);
    h.wait_idle();
    CHECK(h.ready_order[0] < h.start_order[1], "prio_l1 ensures L1 ready strictly before L14 starts");
    CHECK(h.commit_done[0] == 1 && h.commit_done[1] == 1, "deferred commit completed before wait_idle");

    // 2. Early finish_batch cancellation during L1 must wake L14 immediately without deadlock!
    h.launch(8192, /*fused=*/false, /*prio=*/true);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    h.finish_batch();
    CHECK(h.start_order[1] == -1, "cancelled batch skipped L14 work cleanly");

    // 3. Decode M=32 with prio_l1=true stays concurrent (L14 does not wait on L1)
    h.launch(32, /*fused=*/true, /*prio=*/true);
    h.wait_idle();
    CHECK(h.start_order[1] >= 0 && h.start_order[1] < h.ready_order[0],
          "fused decode keeps L1 & L14 concurrent");

    h.stop();
    std::printf("[PASS] test_pass13b_prio_l1_and_deferred_commit\n");
}

void test_pass13b_zero_alloc_epoch_dedup() {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> gens;
    uint32_t epoch = 0xFFFFFFFEu; // Force wraparound during test!

    auto run_epoch = [&](const std::vector<uint64_t>& in) -> std::vector<uint64_t> {
        size_t cap = 256u;
        const size_t min_cap = in.size() * 2u;
        while (cap < min_cap) cap <<= 1u;
        if (keys.size() < cap) {
            keys.assign(cap, 0u);
            gens.assign(cap, 0u);
            epoch = 0u;
        }
        const size_t mask = keys.size() - 1u;
        if (++epoch == 0u) {
            std::fill(gens.begin(), gens.end(), 0u);
            epoch = 1u;
        }
        std::vector<uint64_t> out;
        out.reserve(in.size());
        auto mix64 = [](uint64_t x) noexcept -> uint64_t {
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        };
        for (uint64_t gid : in) {
            size_t slot = static_cast<size_t>(mix64(gid)) & mask;
            bool dup = false;
            for (;;) {
                if (gens[slot] != epoch) {
                    gens[slot] = epoch;
                    keys[slot] = gid;
                    break;
                }
                if (keys[slot] == gid) {
                    dup = true;
                    break;
                }
                slot = (slot + 1u) & mask;
            }
            if (!dup) out.push_back(gid);
        }
        return out;
    };

    // Prime capacity first, then set epoch to near-wraparound to test wraparound reset!
    std::vector<uint64_t> batch(1024u);
    for (size_t i = 0u; i < batch.size(); ++i) batch[i] = (i * 37u) % 211u;
    (void)run_epoch(batch);
    epoch = 0xFFFFFFFEu;
    const void* ptr0 = keys.data();

    for (int iter = 0; iter < 5; ++iter) {
        for (size_t i = 0u; i < batch.size(); ++i) {
            batch[i] = ((i * 53u + static_cast<size_t>(iter) * 19u) % 317u) * 1000003ULL;
        }
        auto got = run_epoch(batch);
        std::unordered_set<uint64_t> ref_seen;
        std::vector<uint64_t> ref_out;
        for (uint64_t g : batch) {
            if (ref_seen.insert(g).second) ref_out.push_back(g);
        }
        CHECK(got == ref_out, "epoch dedup matches std::unordered_set exact order");
        CHECK(keys.data() == ptr0, "epoch dedup zero reallocation across steady chunks & wraparound");
    }
    std::printf("[PASS] test_pass13b_zero_alloc_epoch_dedup\n");
}

void test_pass14b_engram_sparse_a2a_exact() {
    using namespace ds41::engram;

    // 1. Wire codec bounds & fail-closed validation
    {
        uint32_t hdr = 0u;
        CHECK(pack_sparse_a2a_header(0u, 0u, hdr) && hdr == 0u, "pack (0, 0)");
        CHECK(pack_sparse_a2a_header(2047u, 23u, hdr), "pack (2047, 23)");
        uint32_t lm = 0u, hi = 0u;
        CHECK(unpack_sparse_a2a_header(hdr, 2048u, lm, hi) && lm == 2047u && hi == 23u, "unpack (2047, 23)");
        CHECK(!unpack_sparse_a2a_header(hdr, 2047u, lm, hi), "unpack rejects local_m >= sp_rows");
        CHECK(!pack_sparse_a2a_header(0u, 24u, hdr), "pack rejects head_idx == 24");
        CHECK(!pack_sparse_a2a_header(kSparseA2aMaxLocalM + 1u, 0u, hdr), "pack rejects local_m overflow");

        uint32_t bad_head_hdr = (5u << 5u) | 24u;
        CHECK(!unpack_sparse_a2a_header(bad_head_hdr, 100u, lm, hi), "unpack rejects head_idx == 24");

        uint8_t raw264[kPhysicalRowBytes]{};
        uint8_t ent268[kSparseA2aEntryBytes]{};
        CHECK(!write_sparse_a2a_entry(nullptr, 0u, 0u, raw264), "write rejects null dst");
        CHECK(!write_sparse_a2a_entry(ent268, 0u, 0u, nullptr), "write rejects null src");
        CHECK(!read_sparse_a2a_entry_header(nullptr, 10u, lm, hi), "read rejects null entry");
    }

    // 2. Env var parsers (default ON, explicit 0/false/off/no -> OFF, restore afterward)
    {
        const auto test_bool_env = [&](const char* name, bool (*fn)() noexcept) -> bool {
            const char* prev = std::getenv(name);
            std::string saved = prev ? std::string(prev) : std::string();
            const bool had_prev = (prev != nullptr);
            ::unsetenv(name);
            bool ok = fn();
            ::setenv(name, "0", 1);
            ok = ok && !fn();
            ::setenv(name, "false", 1);
            ok = ok && !fn();
            ::setenv(name, "off", 1);
            ok = ok && !fn();
            ::setenv(name, "1", 1);
            ok = ok && fn();
            ::setenv(name, "true", 1);
            ok = ok && fn();
            if (had_prev) {
                ::setenv(name, saved.c_str(), 1);
            } else {
                ::unsetenv(name);
            }
            return ok;
        };
        CHECK(test_bool_env("DS41_ENGRAM_SPARSE_A2A", &engram_sparse_a2a_enabled_from_env),
              "DS41_ENGRAM_SPARSE_A2A env parsing");
        CHECK(test_bool_env("DS41_STARTUP_PRETOUCH", &startup_pretouch_enabled_from_env),
              "DS41_STARTUP_PRETOUCH env parsing");
    }

    // 3. Build deterministic 256x256 FP8-e4m3 x UE8M0 -> BF16 LUT (matches ExternalEngramStore::dequant_lut_)
    static uint16_t lut[256][256];
    auto fp8_e4m3_to_f32 = [](uint8_t b) noexcept -> float {
        const uint32_t sign = (b >> 7u) & 1u;
        const uint32_t exp  = (b >> 3u) & 0xFu;
        const uint32_t man  = b & 0x7u;
        if (exp == 15u && man == 7u) return 0.0f;
        float v = 0.0f;
        if (exp == 0u) {
            v = static_cast<float>(man) * (1.0f / 512.0f);
        } else {
            const float m = 1.0f + static_cast<float>(man) * 0.125f;
            const int e = static_cast<int>(exp) - 7;
            v = (e >= 0) ? (m * static_cast<float>(1u << e)) : (m / static_cast<float>(1u << (-e)));
        }
        return sign ? -v : v;
    };
    auto ue8m0_to_f32 = [](uint8_t s) noexcept -> float {
        if (s == 255u) return 0.0f;
        const uint32_t bits = static_cast<uint32_t>(s) << 23u;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    auto f32_to_bf16_rn = [](float f) noexcept -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
        const uint32_t lsb = (u >> 16u) & 1u;
        return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
    };
    for (int s = 0; s < 256; ++s) {
        const float sc = ue8m0_to_f32(static_cast<uint8_t>(s));
        for (int w = 0; w < 256; ++w) {
            lut[s][w] = f32_to_bf16_rn(fp8_e4m3_to_f32(static_cast<uint8_t>(w)) * sc);
        }
    }
    auto dequant264 = [&](const uint8_t* r264, uint16_t* dst256) noexcept {
        const uint8_t* w256 = r264;
        const uint8_t* s8   = r264 + kPhysicalFp8Bytes;
        for (int blk = 0; blk < 8; ++blk) {
            const uint16_t* row_lut = lut[s8[blk]];
            const uint8_t* w = w256 + blk * 32;
            uint16_t* d = dst256 + blk * 32;
            for (int j = 0; j < 32; ++j) d[j] = row_lut[w[j]];
        }
    };

    // 4. Full 4-rank bit-exact comparison vs dense `hypercube_reducescatter_disjoint_bf16` reference
    //    across M = 256, 1028, 2048, 3769, 8192 (+ multi-chunk cap = 64 KiB on M = 2048!).
    struct CaseCfg {
        int M;
        size_t max_chunk_bytes;
        double min_wire_ratio;
    };
    const CaseCfg cases[] = {
        {256,  8u * 1024u * 1024u, 7.10},
        {1028, 8u * 1024u * 1024u, 7.40},
        {2048, 64u * 1024u,        7.50}, // forces multi-chunk (~13 chunks/peer phase!)
        {3769, 8u * 1024u * 1024u, 7.50}, // asymmetric rank-3 tail padding (sp_rows=940 < stride=943)
        {8192, 16u * 1024u * 1024u, 7.50}, // full 8K prefill target (75.5 MB -> ~9.88 MB!)
    };

    constexpr size_t kHeads = kRowsPerTokenPerLayer; // 24
    constexpr size_t kHeadDimLocal = kPhysicalFp8Bytes; // 256
    constexpr size_t kFlatDim = kHeads * kHeadDimLocal; // 6144

    for (const auto& tc : cases) {
        const int M = tc.M;
        const int m_sp_stride = (M + 3) / 4;
        const size_t q_elems = static_cast<size_t>(m_sp_stride) * kFlatDim;
        const size_t total_elems = 4u * q_elems;

        // Per-rank dense BF16 buffers (reference) and sparse quarter buffers (candidate)
        std::array<std::vector<uint16_t>, 4> dense_buf;
        std::array<std::vector<uint16_t>, 4> sparse_out;
        std::array<std::array<std::vector<uint8_t>, 4>, 4> sparse_tx;
        std::array<size_t, 4> local_own_cnt{{0u, 0u, 0u, 0u}};
        std::array<int, 4> sp_row_off{};
        std::array<int, 4> sp_rows{};

        for (int r = 0; r < 4; ++r) {
            sp_row_off[r] = r * m_sp_stride;
            sp_rows[r] = std::max(0, std::min(m_sp_stride, M - sp_row_off[r]));
            dense_buf[r].assign(total_elems, 0u);
            // Fill sparse_out with sentinel 0xBEEF on owned rows to prove ZERO uninitialized holes!
            sparse_out[r].assign(q_elems, 0xBEEFu);
            if (sp_rows[r] < m_sp_stride) {
                std::memset(
                    sparse_out[r].data() + static_cast<size_t>(sp_rows[r]) * kFlatDim,
                    0,
                    static_cast<size_t>(m_sp_stride - sp_rows[r]) * kFlatDim * sizeof(uint16_t));
            }
        }

        // Populate disjoint row ownership across ranks [0..3] with realistic 264 B MXFP8+UE8M0 rows
        uint8_t raw_row[kPhysicalRowBytes]{};
        for (int m = 0; m < M; ++m) {
            const int dst_q = m / m_sp_stride;
            const uint32_t local_m = static_cast<uint32_t>(m - dst_q * m_sp_stride);
            for (size_t h = 0; h < kHeads; ++h) {
                const uint64_t seed = ds41::engram::detail::splitmix64(
                    (static_cast<uint64_t>(M) << 40u) ^
                    (static_cast<uint64_t>(m) << 8u) ^
                    static_cast<uint64_t>(h));
                const int owner = static_cast<int>(seed & 3u);

                // Synthesize 256 FP8 weights + 8 UE8M0 scales (avoid 0xFF/NaN)
                uint64_t st = seed;
                for (size_t b = 0; b < kPhysicalFp8Bytes; b += 8u) {
                    st = ds41::engram::detail::splitmix64(st + b);
                    std::memcpy(raw_row + b, &st, 8u);
                }
                for (size_t sb = 0; sb < kPhysicalScaleBytes; ++sb) {
                    raw_row[kPhysicalFp8Bytes + sb] = static_cast<uint8_t>(118u + ((seed >> (sb * 4u)) & 15u));
                }

                // Reference: owner dequantizes into dense_buf[owner] at global (m, h)
                const size_t global_row_idx = static_cast<size_t>(m) * kHeads + h;
                dequant264(raw_row, dense_buf[owner].data() + global_row_idx * kHeadDimLocal);

                // Sparse A2A: if dst_q == owner, dequant directly into sparse_out[owner];
                // else pack 268 B entry into sparse_tx[owner][dst_q]!
                if (dst_q == owner) {
                    const size_t dst_row_idx = static_cast<size_t>(local_m) * kHeads + h;
                    dequant264(raw_row, sparse_out[owner].data() + dst_row_idx * kHeadDimLocal);
                    ++local_own_cnt[owner];
                } else {
                    auto& vec = sparse_tx[owner][dst_q];
                    const size_t off = vec.size();
                    vec.resize(off + kSparseA2aEntryBytes);
                    CHECK(write_sparse_a2a_entry(
                              vec.data() + off, local_m, static_cast<uint32_t>(h), raw_row),
                          "write_sparse_a2a_entry ok");
                }
            }
        }

        // Reference collective: exact 2-phase hypercube disjoint BF16 ReduceScatter (0.75 * S wire/rank)
        std::array<std::vector<uint16_t>, 4> dense_ref_q;
        {
            std::array<std::vector<uint16_t>, 4> p1_tx, p2_tx0, p2_tx1;
            // Phase 1: exchange quarter (r^1) with peer (r^1)
            for (int r = 0; r < 4; ++r) {
                const size_t s_my = static_cast<size_t>(r ^ 1);
                p1_tx[r].assign(
                    dense_buf[r].data() + s_my * q_elems,
                    dense_buf[r].data() + (s_my + 1u) * q_elems);
            }
            for (int r = 0; r < 4; ++r) {
                uint16_t* my_base = dense_buf[r].data() + static_cast<size_t>(r) * q_elems;
                const uint16_t* rem0 = p1_tx[r ^ 1].data();
                for (size_t i = 0; i < q_elems; ++i) my_base[i] |= rem0[i];
            }
            // Phase 2: exchange (r^3) with (r^1), OR with (r^2), exchange with (r^2), OR into r
            for (int r = 0; r < 4; ++r) {
                const size_t s_peer = static_cast<size_t>(r ^ 3);
                p2_tx0[r].assign(
                    dense_buf[r].data() + s_peer * q_elems,
                    dense_buf[r].data() + (s_peer + 1u) * q_elems);
            }
            for (int r = 0; r < 4; ++r) {
                const size_t peer_q = static_cast<size_t>(r ^ 2);
                const uint16_t* peer_base = dense_buf[r].data() + peer_q * q_elems;
                const uint16_t* rem0 = p2_tx0[r ^ 1].data();
                p2_tx1[r].resize(q_elems);
                for (size_t i = 0; i < q_elems; ++i) p2_tx1[r][i] = peer_base[i] | rem0[i];
            }
            for (int r = 0; r < 4; ++r) {
                uint16_t* my_base = dense_buf[r].data() + static_cast<size_t>(r) * q_elems;
                const uint16_t* rem1 = p2_tx1[r ^ 2].data();
                for (size_t i = 0; i < q_elems; ++i) my_base[i] |= rem1[i];
                dense_ref_q[r].assign(my_base, my_base + q_elems);
            }
        }
        const uint64_t dense_wire_per_rank = 3ULL * static_cast<uint64_t>(q_elems) * sizeof(uint16_t);

        // Pass 14B collective: 3-phase 1-factorization pairwise symmetric chunked 268 B exchange
        std::array<uint64_t, 4> sparse_wire_bytes{{0ULL, 0ULL, 0ULL, 0ULL}};
        std::array<size_t, 4> rx_total_cnt{{0u, 0u, 0u, 0u}};
        const size_t max_chunk_entries = tc.max_chunk_bytes / kSparseA2aEntryBytes;
        CHECK(max_chunk_entries > 0u, "max_chunk_entries > 0");

        for (int phase = 0; phase < 3; ++phase) {
            for (int r = 0; r < 4; ++r) {
                const int peer = r ^ (phase + 1);
                if (r > peer) continue; // process each unordered pair (r, peer) once in full-duplex

                const uint64_t tx_r_cnt = static_cast<uint64_t>(sparse_tx[r][peer].size() / kSparseA2aEntryBytes);
                const uint64_t tx_p_cnt = static_cast<uint64_t>(sparse_tx[peer][r].size() / kSparseA2aEntryBytes);
                // Step A: 8-byte exact entry count header
                sparse_wire_bytes[r] += sizeof(uint64_t);
                sparse_wire_bytes[peer] += sizeof(uint64_t);

                // Step B: Symmetric chunked 268 B exchange
                const uint64_t sym_cnt = std::max(tx_r_cnt, tx_p_cnt);
                for (uint64_t off_e = 0u; off_e < sym_cnt; off_e += static_cast<uint64_t>(max_chunk_entries)) {
                    const size_t chunk_e = static_cast<size_t>(
                        std::min<uint64_t>(static_cast<uint64_t>(max_chunk_entries), sym_cnt - off_e));
                    const uint64_t chunk_bytes = static_cast<uint64_t>(chunk_e) * kSparseA2aEntryBytes;
                    sparse_wire_bytes[r] += chunk_bytes;
                    sparse_wire_bytes[peer] += chunk_bytes;

                    // Deliver peer -> r directly into sparse_out[r]
                    if (off_e < tx_p_cnt) {
                        const size_t valid_e = static_cast<size_t>(
                            std::min<uint64_t>(static_cast<uint64_t>(chunk_e), tx_p_cnt - off_e));
                        const uint8_t* base = sparse_tx[peer][r].data() + off_e * kSparseA2aEntryBytes;
                        for (size_t i = 0; i < valid_e; ++i) {
                            const uint8_t* ent = base + i * kSparseA2aEntryBytes;
                            uint32_t lm = 0u, hi = 0u;
                            CHECK(read_sparse_a2a_entry_header(ent, static_cast<uint32_t>(sp_rows[r]), lm, hi),
                                  "peer->r sparse header valid");
                            dequant264(
                                ent + kSparseA2aHeaderBytes,
                                sparse_out[r].data() + (static_cast<size_t>(lm) * kHeads + hi) * kHeadDimLocal);
                        }
                        rx_total_cnt[r] += valid_e;
                    }
                    // Deliver r -> peer directly into sparse_out[peer]
                    if (off_e < tx_r_cnt) {
                        const size_t valid_e = static_cast<size_t>(
                            std::min<uint64_t>(static_cast<uint64_t>(chunk_e), tx_r_cnt - off_e));
                        const uint8_t* base = sparse_tx[r][peer].data() + off_e * kSparseA2aEntryBytes;
                        for (size_t i = 0; i < valid_e; ++i) {
                            const uint8_t* ent = base + i * kSparseA2aEntryBytes;
                            uint32_t lm = 0u, hi = 0u;
                            CHECK(read_sparse_a2a_entry_header(ent, static_cast<uint32_t>(sp_rows[peer]), lm, hi),
                                  "r->peer sparse header valid");
                            dequant264(
                                ent + kSparseA2aHeaderBytes,
                                sparse_out[peer].data() + (static_cast<size_t>(lm) * kHeads + hi) * kHeadDimLocal);
                        }
                        rx_total_cnt[peer] += valid_e;
                    }
                }
            }
        }

        // Verify 0 BIT DIFFS across ALL 4 ranks + exact completeness + >= 7.5x wire reduction!
        uint64_t max_sparse_wire = 0ULL;
        for (int r = 0; r < 4; ++r) {
            const size_t expected_entries = static_cast<size_t>(sp_rows[r]) * kHeads;
            CHECK(local_own_cnt[r] + rx_total_cnt[r] == expected_entries,
                  "sparse A2A exact local + rx completeness");
            CHECK(sparse_out[r].size() == dense_ref_q[r].size(), "quarter size matches");
            size_t bit_diffs = 0u;
            for (size_t i = 0; i < q_elems; ++i) {
                if (sparse_out[r][i] != dense_ref_q[r][i]) ++bit_diffs;
            }
            CHECK(bit_diffs == 0u, "0 BIT DIFFS vs dense hypercube_reducescatter_disjoint_bf16");
            if (sparse_wire_bytes[r] > max_sparse_wire) max_sparse_wire = sparse_wire_bytes[r];
        }
        const double ratio = static_cast<double>(dense_wire_per_rank) / static_cast<double>(max_sparse_wire);
        CHECK(ratio >= tc.min_wire_ratio, "sparse A2A wire reduction meets target");
        std::printf("  [OK] M=%4d (chunk=%zu KiB): dense=%.2f MiB -> sparse=%.2f MiB (%.2fx less RoCE, 0 bit diffs!)\n",
                    M, tc.max_chunk_bytes / 1024u,
                    static_cast<double>(dense_wire_per_rank) / (1024.0 * 1024.0),
                    static_cast<double>(max_sparse_wire) / (1024.0 * 1024.0),
                    ratio);
    }

    std::printf("[PASS] test_pass14b_engram_sparse_a2a_exact\n");
}

void test_pass15o_uring_pad_and_dma_guard(const std::string& shard_path) {
    using namespace ds41::engram;

    // 1. Mod-8 padding math for n = 0..64 and qd boundary cases
    {
        CHECK(pad_count_mod8(0u) == 0u, "pad_count_mod8(0) == 0");
        for (uint32_t n = 1u; n <= 64u; ++n) {
            const uint32_t p = pad_count_mod8(n, kDefaultRingDepth);
            if ((n % 8u) == 0u) {
                CHECK(p == 0u, "multiple of 8 needs 0 pad");
            } else {
                CHECK(p == (8u - (n % 8u)), "non-multiple of 8 pads to next multiple of 8");
                CHECK(((n + p) % 8u) == 0u, "(n + pad) % 8 == 0");
            }
        }
        CHECK(pad_count_mod8(1u, 8u) == 7u, "n=1, qd=8 -> pad=7");
        CHECK(pad_count_mod8(4u, 8u) == 4u, "n=4, qd=8 -> pad=4");
        CHECK(pad_count_mod8(7u, 8u) == 1u, "n=7, qd=8 -> pad=1");
        CHECK(pad_count_mod8(8u, 8u) == 0u, "n=8, qd=8 -> pad=0");
        CHECK(pad_count_mod8(5u, 6u) == 0u, "n=5, qd=6 -> 0 (8 exceeds qd)");
        CHECK(pad_count_mod8(4u, 4u) == 0u, "n=4, qd=4 -> 0");
        CHECK(pad_count_mod8(255u, 256u) == 1u, "n=255, qd=256 -> pad=1");
        CHECK(pad_count_mod8(256u, 256u) == 0u, "n=256, qd=256 -> pad=0");
        CHECK(pad_count_mod8(300u, 256u) == 0u, "n>qd -> pad=0");
    }

    // 2. Auto-probe decision rule: t(n=4) > 2.5 * t(n=8) && t(n=4) > 80 us
    {
        CHECK(should_enable_pad_mod8(200.0, 21.8), "Samsung cliff 200us vs 21.8us enables");
        CHECK(should_enable_pad_mod8(296.2, 21.8), "Samsung cliff 296.2us vs 21.8us enables");
        CHECK(should_enable_pad_mod8(81.0, 32.0), "81us vs 32us (2.53x > 2.5x) enables");
        CHECK(!should_enable_pad_mod8(79.9, 10.0), "t(n=4) <= 80us stays off");
        CHECK(!should_enable_pad_mod8(80.0, 10.0), "t(n=4) == 80us stays off");
        CHECK(!should_enable_pad_mod8(100.0, 40.0), "exact 2.5x ratio stays off");
        CHECK(!should_enable_pad_mod8(22.0, 25.0), "non-coalescing NVMe stays off");
        CHECK(!should_enable_pad_mod8(400.0, 450.0), "slow non-cliff device stays off");
        CHECK(!should_enable_pad_mod8(200.0, 0.0), "zero n8_us stays off");
        CHECK(!should_enable_pad_mod8(200.0, -5.0), "negative n8_us stays off");
    }

    // 3. DS41_ENGRAM_URING_PAD env toggle (0 / 1 / auto + aliases + restore)
    {
        CHECK(parse_engram_uring_pad_mode(nullptr) == UringPadMode::Auto, "null -> Auto");
        CHECK(parse_engram_uring_pad_mode("") == UringPadMode::Auto, "empty -> Auto");
        CHECK(parse_engram_uring_pad_mode("auto") == UringPadMode::Auto, "auto -> Auto");
        CHECK(parse_engram_uring_pad_mode("AUTO") == UringPadMode::Auto, "AUTO -> Auto");
        CHECK(parse_engram_uring_pad_mode("0") == UringPadMode::Off, "0 -> Off");
        CHECK(parse_engram_uring_pad_mode("false") == UringPadMode::Off, "false -> Off");
        CHECK(parse_engram_uring_pad_mode("off") == UringPadMode::Off, "off -> Off");
        CHECK(parse_engram_uring_pad_mode("no") == UringPadMode::Off, "no -> Off");
        CHECK(parse_engram_uring_pad_mode("1") == UringPadMode::On, "1 -> On");
        CHECK(parse_engram_uring_pad_mode("true") == UringPadMode::On, "true -> On");
        CHECK(parse_engram_uring_pad_mode("on") == UringPadMode::On, "on -> On");
        CHECK(parse_engram_uring_pad_mode("yes") == UringPadMode::On, "yes -> On");
        CHECK(parse_engram_uring_pad_mode("8") == UringPadMode::On, "8 -> On");
        CHECK(parse_engram_uring_pad_mode("garbage") == UringPadMode::Auto, "garbage -> Auto");

        const char* prev = std::getenv("DS41_ENGRAM_URING_PAD");
        const bool had_prev = (prev != nullptr);
        const std::string saved = had_prev ? std::string(prev) : std::string();

        ::unsetenv("DS41_ENGRAM_URING_PAD");
        CHECK(engram_uring_pad_mode_from_env() == UringPadMode::Auto, "unset env -> Auto");
        CHECK(resolve_engram_uring_pad_mode(UringPadMode::Off) == UringPadMode::Off, "unset env honors opt Off");
        CHECK(resolve_engram_uring_pad_mode(UringPadMode::On) == UringPadMode::On, "unset env honors opt On");

        ::setenv("DS41_ENGRAM_URING_PAD", "0", 1);
        CHECK(engram_uring_pad_mode_from_env() == UringPadMode::Off, "env=0 -> Off");
        CHECK(resolve_engram_uring_pad_mode(UringPadMode::On) == UringPadMode::Off, "env=0 overrides opt On");

        ::setenv("DS41_ENGRAM_URING_PAD", "1", 1);
        CHECK(engram_uring_pad_mode_from_env() == UringPadMode::On, "env=1 -> On");
        CHECK(resolve_engram_uring_pad_mode(UringPadMode::Off) == UringPadMode::On, "env=1 overrides opt Off");

        ::setenv("DS41_ENGRAM_URING_PAD", "auto", 1);
        CHECK(engram_uring_pad_mode_from_env() == UringPadMode::Auto, "env=auto -> Auto");
        CHECK(resolve_engram_uring_pad_mode(UringPadMode::Off) == UringPadMode::Auto, "env=auto overrides opt Off");

        if (had_prev) {
            ::setenv("DS41_ENGRAM_URING_PAD", saved.c_str(), 1);
        } else {
            ::unsetenv("DS41_ENGRAM_URING_PAD");
        }
    }

    // 4. kPadTag CQE discrimination: pad CQEs ignored cleanly without corrupting real counts/bytes/errors
    {
        CHECK(kPadTag == (1ULL << 63), "kPadTag == 1ULL << 63");

        detail::CqeBatchTracker tr;
        tr.reset(500u, 3u, 5u); // 3 real + 5 pad = 8 SQEs
        tr.set_expected_len(0u, 4096u);
        tr.set_expected_len(1u, 8192u);
        tr.set_expected_len(2u, 4096u);
        uint64_t bytes = 0u;

        // Interleave pad CQEs (including error/short-read res) with real CQEs
        CHECK(tr.record_cqe(kPadTag, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::PadIgnored,
              "pad 1 ignored");
        CHECK(tr.record_cqe(501u, 8192, bytes) == detail::CqeBatchTracker::CqeOutcome::MatchedOk,
              "real idx 1 ok");
        CHECK(tr.record_cqe(kPadTag, -EIO, bytes) == detail::CqeBatchTracker::CqeOutcome::PadIgnored,
              "pad 2 with error ignored cleanly");
        CHECK(tr.record_cqe(kPadTag, 0, bytes) == detail::CqeBatchTracker::CqeOutcome::PadIgnored,
              "pad 3 with 0 res ignored cleanly");
        CHECK(tr.record_cqe(500u, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::MatchedOk,
              "real idx 0 ok");
        CHECK(tr.record_cqe(502u, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::MatchedOk,
              "real idx 2 ok");
        CHECK(tr.matched_count() == 3u && tr.pad_reaped() == 3u && tr.total_completed() == 6u,
              "counts real and pad separately");
        CHECK(!tr.all_seen(3u, 5u), "not complete until all 5 pad CQEs drained");
        CHECK(!tr.any_io_error() && !tr.poison_required(), "pad errors do not poison or fail batch");

        CHECK(tr.record_cqe(kPadTag, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::PadIgnored,
              "pad 4 ignored");
        CHECK(tr.record_cqe(kPadTag, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::PadIgnored,
              "pad 5 ignored");
        CHECK(tr.all_seen(3u, 5u), "all 3 real + 5 pad seen");
        CHECK(tr.total_completed() == 8u && tr.total_reaped() == 8u, "8 total CQEs reaped");
        CHECK(bytes == 16384u, "bytes counts ONLY real SQE payloads (4096+8192+4096)");

        // Extra unexpected kPadTag beyond expected_pad MUST be flagged as Foreign & require poison
        CHECK(tr.record_cqe(kPadTag, 4096, bytes) == detail::CqeBatchTracker::CqeOutcome::Foreign,
              "excess kPadTag rejected as Foreign");
        CHECK(tr.poison_required(), "excess kPadTag triggers poison");

        // kPadTag when expected_pad == 0 MUST be rejected as Foreign
        detail::CqeBatchTracker tr_nopad;
        tr_nopad.reset(600u, 2u, 0u);
        tr_nopad.set_expected_len(0u, 4096u);
        tr_nopad.set_expected_len(1u, 4096u);
        uint64_t b2 = 0u;
        CHECK(tr_nopad.record_cqe(kPadTag, 4096, b2) == detail::CqeBatchTracker::CqeOutcome::Foreign,
              "unexpected kPadTag with expected_pad=0 rejected");
        CHECK(tr_nopad.poison_required() && b2 == 0u, "unexpected kPadTag poisons without adding bytes");
    }

    // 5. End-to-end RawUringEngramReader with pad_mod8_mode = On / Off / Auto (zero caller corruption!)
    {
        const char* prev = std::getenv("DS41_ENGRAM_URING_PAD");
        const bool had_prev = (prev != nullptr);
        const std::string saved = had_prev ? std::string(prev) : std::string();
        ::unsetenv("DS41_ENGRAM_URING_PAD");

        auto verify_reader_mode = [&](UringPadMode mode, const char* label) {
            ReaderOptions opts;
            opts.use_o_direct            = true;
            opts.allow_o_direct_fallback = true;
            opts.enable_io_uring         = true;
            opts.register_staging_slab   = true;
            opts.ring_depth              = 64u;
            opts.slab_bytes              = 512u * 1024u;
            opts.pad_mod8_mode           = mode;

            RawUringEngramReader rdr;
            CHECK(rdr.open(shard_path, opts), label);
            if (rdr.using_io_uring()) {
                if (mode == UringPadMode::On) {
                    CHECK(rdr.pad_mod8_active(), "pad_mod8_active true when forced On on Linux");
                    if (rdr.buffers_registered()) {
                        CHECK(rdr.pad_buffer_registered(), "pad scratch buffer registered in fixed buffers");
                    }
                } else if (mode == UringPadMode::Off) {
                    CHECK(!rdr.pad_mod8_active(), "pad_mod8_active false when forced Off");
                }
            }

            constexpr uint32_t kRowLen = 4096u;
            const uint32_t test_ns[]   = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 16u, 17u};
            for (uint32_t n : test_ns) {
                rdr.reset_stats();
                // Fill entire slab with sentinel 0xA5 so any stray write to untouched pages is caught!
                std::memset(rdr.slab_data(), 0xA5, rdr.slab_bytes());
                std::vector<ReadRequest> reqs(n);
                for (uint32_t i = 0u; i < n; ++i) {
                    // Use strictly non-zero file offsets so offset-0 dummy reads would corrupt if misrouted!
                    const uint64_t off = (static_cast<uint64_t>(i) * 7u + 11u) * kRowLen;
                    reqs[i]            = ReadRequest{off, rdr.slab_slice(static_cast<size_t>(i) * kRowLen, kRowLen), kRowLen};
                }
                CHECK(rdr.read_batch(reqs.data(), n, ReadMode::Auto), "read_batch succeeded");
                for (uint32_t i = 0u; i < n; ++i) {
                    CHECK(verify_pattern(reqs[i].dst_buf, reqs[i].file_offset, kRowLen),
                          "caller payload bit-exact with mod-8 padding");
                }
                // Guard check: untouched trailing page in slab must still be 0xA5!
                const auto* guard_page = static_cast<const uint8_t*>(
                    rdr.slab_slice(static_cast<size_t>(n) * kRowLen, kRowLen));
                for (size_t b = 0u; b < kRowLen; ++b) {
                    CHECK(guard_page[b] == 0xA5u, "no corruption of adjacent slab page");
                }
                const ReaderStats st = rdr.stats();
                CHECK(st.bytes_read == static_cast<uint64_t>(n) * kRowLen,
                      "bytes_read counts strictly real caller bytes (never pad bytes)");
                if (rdr.using_io_uring()) {
                    const uint32_t exp_pad = rdr.pad_mod8_active() ? pad_count_mod8(n, rdr.sq_entries()) : 0u;
                    CHECK(st.pad_sqes_submitted == exp_pad, "exact pad_sqes_submitted");
                    CHECK(st.pad_cqes_ignored == exp_pad, "exact pad_cqes_ignored");
                    CHECK(st.sqes_submitted == n + exp_pad, "sqes_submitted == real + pad");
                    CHECK(st.cqes_reaped == n + exp_pad, "cqes_reaped == real + pad");
                }
            }
        };

        verify_reader_mode(UringPadMode::On, "reader open pad=On");
        verify_reader_mode(UringPadMode::Off, "reader open pad=Off");
        verify_reader_mode(UringPadMode::Auto, "reader open pad=Auto");

        if (had_prev) {
            ::setenv("DS41_ENGRAM_URING_PAD", saved.c_str(), 1);
        } else {
            ::unsetenv("DS41_ENGRAM_URING_PAD");
        }
    }

    // 6. CpuDmaLatencyGuard RAII open/close safety & DS41_CPU_DMA_LATENCY_ZERO env toggle
    {
        CHECK(parse_cpu_dma_latency_zero_enabled(nullptr), "null -> enabled");
        CHECK(parse_cpu_dma_latency_zero_enabled(""), "empty -> enabled");
        CHECK(parse_cpu_dma_latency_zero_enabled("1"), "1 -> enabled");
        CHECK(parse_cpu_dma_latency_zero_enabled("true"), "true -> enabled");
        CHECK(!parse_cpu_dma_latency_zero_enabled("0"), "0 -> disabled");
        CHECK(!parse_cpu_dma_latency_zero_enabled("false"), "false -> disabled");
        CHECK(!parse_cpu_dma_latency_zero_enabled("off"), "off -> disabled");

        const char* prev = std::getenv("DS41_CPU_DMA_LATENCY_ZERO");
        const bool had_prev = (prev != nullptr);
        const std::string saved = had_prev ? std::string(prev) : std::string();

        // Disabled via env -> must not acquire
        ::setenv("DS41_CPU_DMA_LATENCY_ZERO", "0", 1);
        CHECK(!cpu_dma_latency_zero_enabled_from_env(), "env=0 disables CpuDmaLatencyGuard");
        {
            CpuDmaLatencyGuard g_off;
            CHECK(!g_off.is_active() && g_off.fd() < 0, "disabled guard stays inactive");
        }

        // Default enabled -> non-fatal on macOS and non-root Linux
        ::unsetenv("DS41_CPU_DMA_LATENCY_ZERO");
        CHECK(cpu_dma_latency_zero_enabled_from_env(), "unset env enables CpuDmaLatencyGuard");
        {
            CpuDmaLatencyGuard g_default;
#if !defined(__linux__)
            CHECK(!g_default.is_active() && g_default.last_errno() == ENOTSUP,
                  "macOS default /dev/cpu_dma_latency cleanly inactive (ENOTSUP)");
#else
            // On Linux: active if root/writable, or cleanly inactive with EACCES/ENOENT if non-root
            CHECK(g_default.is_active() || g_default.last_errno() != 0,
                  "Linux default guard either active or recorded non-fatal errno");
#endif
        }

        // Invalid path / args fail cleanly
        {
            CpuDmaLatencyGuard g(false);
            CHECK(!g.acquire(nullptr, 0), "null path rejected");
            CHECK(!g.acquire("", 0), "empty path rejected");
            CHECK(!g.acquire("/nonexistent/ds41/cpu_dma_latency", 0), "missing path rejected");
            CHECK(!g.acquire(shard_path.c_str(), -1), "negative latency_us rejected");
            CHECK(!g.is_active(), "failed acquires keep guard inactive");
        }

        // Portable RAII write + move + close verification against a temp file
        {
            const std::string tmp_qos =
                "/tmp/ds41_test_cpu_dma_latency_" + std::to_string(::getpid()) + ".bin";
            int cfd = ::open(tmp_qos.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            CHECK(cfd >= 0, "create temp pm_qos file");
            ::close(cfd);

            {
                CpuDmaLatencyGuard g1(false);
                CHECK(g1.acquire(tmp_qos.c_str(), 0), "acquire temp pm_qos file with 0us");
                CHECK(g1.is_active() && g1.fd() >= 0 && g1.latency_us() == 0 && g1.last_errno() == 0,
                      "g1 active with 0us");

                // Move constructor transfers ownership cleanly
                CpuDmaLatencyGuard g2(std::move(g1));
                CHECK(!g1.is_active() && g1.fd() < 0, "moved-from g1 inactive");
                CHECK(g2.is_active() && g2.fd() >= 0 && g2.latency_us() == 0, "moved-to g2 active");

                // Move assignment transfers ownership cleanly
                CpuDmaLatencyGuard g3(false);
                g3 = std::move(g2);
                CHECK(!g2.is_active() && g2.fd() < 0, "moved-from g2 inactive");
                CHECK(g3.is_active() && g3.fd() >= 0 && g3.latency_us() == 0, "moved-to g3 active");

                // Explicit release closes fd cleanly; double-release is safe no-op
                g3.release();
                CHECK(!g3.is_active() && g3.fd() < 0, "released g3 inactive");
                g3.release();
            }

            // Verify exact int32_t(0) (4 bytes) was written
            int rfd = ::open(tmp_qos.c_str(), O_RDONLY);
            CHECK(rfd >= 0, "reopen temp pm_qos file");
            int32_t val = 0x12345678;
            const ssize_t nr = ::read(rfd, &val, sizeof(val));
            ::close(rfd);
            ::unlink(tmp_qos.c_str());
            CHECK(nr == static_cast<ssize_t>(sizeof(int32_t)) && val == 0,
                  "temp pm_qos file contains exact int32_t(0)");
        }

        if (had_prev) {
            ::setenv("DS41_CPU_DMA_LATENCY_ZERO", saved.c_str(), 1);
        } else {
            ::unsetenv("DS41_CPU_DMA_LATENCY_ZERO");
        }
    }

    std::printf("[PASS] test_pass15o_uring_pad_and_dma_guard (mod-8 math, kPadTag, env 0/1/auto, CpuDmaLatencyGuard)\n");
}

} // namespace

int main() {
    const std::string shard_path = create_temp_shard_file(2u * 1024u * 1024u);
    if (shard_path.empty()) {
        std::fprintf(stderr, "Failed to create temp shard file\n");
        return 1;
    }

    test_mdts_splitter();
    test_reader_reads_and_slab(shard_path);
    test_apst_keepalive(shard_path);
    test_fence_and_pin();
    test_astra63_uring_p0_p1_regressions(shard_path);
    test_engram_coalesce_env_and_validation(shard_path);
    test_engram_coalesce_parity_and_patterns(shard_path);
    test_pass13b_reducescatter_fused_zero_copy();
    test_pass13b_prio_l1_and_deferred_commit();
    test_pass13b_zero_alloc_epoch_dedup();
    test_pass14b_engram_sparse_a2a_exact();
    test_pass15o_uring_pad_and_dma_guard(shard_path);

    ::unlink(shard_path.c_str());

    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL HOST ENGRAM URING TESTS PASSED (0 failures)\n");
    return 0;
}
