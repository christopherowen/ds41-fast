#include "ds41_decode_graph.hpp"
#include "ds41_longctx_decode.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace ds41;
using namespace ds41::longctx;
namespace {
constexpr int stride = 2049;
constexpr int src = 3;
constexpr int seed = kDecodeSeedKeys;
constexpr uint32_t untouched = UINT32_MAX;
using Scores = std::vector<uint32_t>;

uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}
uint32_t ordered(float x) {
    const auto u = x == 0 ? 0u : bits(x);
    return u ^ (u >> 31 ? UINT32_MAX : 0x80000000u);
}
template<size_t N>
int envelope(const uint8_t (&scales)[N][4]) {
    int code = 0;
    for (const auto& row : scales)
        for (auto s : row) code = std::max(code, decode_scale_code(s));
    return code;
}
struct Query {
    PackedIndexQuery q{};
    float w[kIndexHeads]{};
    int slot, n;

    int cutoff(const Scores& scores, int k) const {
        if (n <= seed) return 0;
        int e = -32;
        for (float weight : w) e = std::max(e, decode_weight_exp(bits(weight)));
        std::array<int, 2048> hist{};
        for (int i = 0; i < seed; ++i) {
            if (scores[i] < 0x00800000u || scores[i] >= 0xff800000u) return 0;
            ++hist[scores[i] >> 21];
        }
        int bin = 2047;
        while (hist[bin] < k) k -= hist[bin--];
        return decode_scale_cutoff(uint32_t(bin) << 21, envelope(q.scales), e);
    }
};

// The host oracle uses exact integer products in quarter units per block.
// Two heads are active, the remaining 30 have zero weights. CUDA tests
// separately exercise the native MMA and full 32-head reduction tree.
int dot_byte(uint8_t a, uint8_t b) {
    constexpr int fp4[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    return fp4[a & 15] * fp4[b & 15] + fp4[a >> 4] * fp4[b >> 4];
}
uint32_t score(const Query& q, const PackedIndexPage& page, int i) {
    float dot[2]{};
    for (int h = 0; h < 2; ++h) {
        for (int b = 0; b < 4; ++b) {
            int sum = 0;
            for (int d = b * 16; d < (b + 1) * 16; ++d)
                sum += dot_byte(q.q.values[h][d], page.values[i][d]);
            dot[h] += std::ldexp(float(sum), q.q.scales[h][b] + page.scales[i][b] - 256);
        }
    }
    return ordered(std::max(dot[0], 0.f) * q.w[0] + std::max(dot[1], 0.f) * q.w[1]);
}
std::vector<int> select(const Scores& scores, int n, int k) {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    k = std::min(n, k);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    idx.resize(k);
    return idx;
}
struct Stats { size_t independent = 0, staged = 0, skipped = 0; };
enum class Data { random, ties, negative, skew, outlier, random_skew };
Stats check(const std::vector<PackedIndexPage>& pages, const std::vector<int32_t>& table,
            int m, int n, bool mixed, Data data, std::mt19937& rng, int k = kIndexTopK) {
    std::vector<Query> rows(m);
    std::vector<Scores> ref(m, Scores(n + 64, untouched)), got = ref, pruned = ref;
    Stats stats;
    for (int r = 0; r < m; ++r) {
        auto& row = rows[r];
        row.slot = mixed ? r % 3 : 0;
        row.n = n + r;
        if (mixed && r == 3) row.n = 63;
        std::memset(row.q.scales, 127, sizeof(row.q.scales));
        std::memset(row.q.values, 0x22, sizeof(row.q.values));
        row.w[0] = data == Data::negative ? -1.f : 1.f;
        if (data == Data::random_skew) row.w[1] = -0.125f * (r % 4);
        if (data == Data::random) {
            for (auto& head : row.q.values) for (auto& v : head) v = rng();
            row.w[1] = -0.8125f;
        }
        // Independent, direct addressing with no grouping helpers.
        for (int i = 0; i < row.n; ++i) {
            int id = table[(row.slot * kNumKvSources + src) * stride + i / 64];
            ref[r][i] = score(row, pages.at(id), i % 64);
        }
        stats.independent += (row.n + 63) / 64;
    }
    std::array<int, 8> cutoffs{};
    for (int pg = 0; pg * 64 < n + m; ++pg) {
        if (pg * 64 == seed)
            for (int r = 0; r < m; ++r) cutoffs[r] = rows[r].cutoff(got[r], k);
        std::array<int, 8> ids{};
        unsigned pending = 0;
        for (int r = 0; r < m; ++r) {
            ids[r] = decode_page_id(table.data(), rows[r].slot, src, stride, pg, rows[r].n);
            if (ids[r] >= 0) pending |= 1u << r;
        }
        while (pending) {
            const int id = ids[__builtin_ctz(pending)];
            unsigned members = 0;
            int limit = 255;
            for (int r = 0; r < m; ++r) {
                if (ids[r] != id) continue;
                members |= 1u << r;
                limit = std::min(limit, rows[r].n >= (pg + 1) * 64 ? cutoffs[r] : 0);
            }
            pending &= ~members;
            const PackedIndexPage page = pages.at(id);
            const bool skip = pg * 64 >= seed && envelope(page.scales) < limit;
            ++stats.staged;
            stats.skipped += skip;
            for (int r = 0; r < m; ++r) if (members & (1u << r)) {
                for (int j = 0; j < 64 && pg * 64 + j < rows[r].n; ++j) {
                    const int i = pg * 64 + j;
                    got[r][i] = score(rows[r], page, j);
                    pruned[r][i] = skip ? 0u : got[r][i];
                }
            }
        }
    }
    assert(ref == got); // includes all causal canaries
    for (int r = 0; r < m; ++r) {
        const auto top = select(ref[r], rows[r].n, k);
        assert(top == select(pruned[r], rows[r].n, k));
        for (int i : top) assert(pruned[r][i] == ref[r][i]);
        if (data == Data::ties || data == Data::negative)
            for (size_t j = 0; j < top.size(); ++j) assert(top[j] == int(j));
        if (data == Data::outlier && rows[r].n > seed + 63) assert(top[0] == seed + 63);
    }
    if (!mixed) assert(stats.staged == size_t((n + m - 1 + 63) / 64));
    if (data == Data::negative || data == Data::ties) assert(!stats.skipped);
    return stats;
}
} // namespace

int main() {
    static_assert(kIndexTopK == 512 && kCandidateTopKBlocks == 2048);
    runtime::DecodeGraphKey graph;
    std::unordered_set<runtime::DecodeGraphKey, runtime::DecodeGraphKeyHash> keys;
    for (int flags = 0; flags < 4; ++flags) {
        graph.longctx_flags = flags;
        assert(keys.insert(graph).second);
    }
    assert(decode_scale_code(255) == 255 && decode_scale_code(0) == 255);
    assert(decode_scale_cutoff(ordered(-1.f), 127, 1) == 0);
    assert(decode_scale_cutoff(ordered(0.f), 127, 1) == 0);
    assert(decode_scale_cutoff(ordered(INFINITY), 127, 1) == 0);
    assert(decode_scale_cutoff(ordered(1.f), 255, 1) == 0);
    assert(decode_scale_cutoff(ordered(1.f), 127, decode_weight_exp(bits(NAN))) == 0);
    // UB == tau must fail. The immediately lower exponent may pass.
    assert(decode_scale_cutoff(ordered(1.f), 127, 1) == 107);
    assert(decode_scale_cutoff(ordered(std::nextafter(1.f, 0.f)), 127, 1) == 106);

    // Check the strict exponent comparison against an independent double
    // calculation at the greatest scale the certificate admits.
    for (int q = -32; q <= 32; ++q) for (int w = -32; w <= 32; ++w) {
        for (int t = -126; t <= 127; ++t) {
            const float tau = std::ldexp(1.f, t);
            const int limit = decode_scale_cutoff(ordered(tau), q + 127, w);
            if (limit > 95) {
                const int k = std::min(limit - 1, 159) - 127;
                const double bound = 2. * 32 * 128 * 8 * 8 * std::ldexp(1., q + k + w);
                assert(bound < tau);
            }
        }
    }

    // Exactly K strong seeds permit a positive threshold even though
    // K+1 would cross zero. Reject nonfinite outliers and invalid scales.
    Query query{};
    query.n = 131072;
    std::memset(query.q.scales, 127, sizeof(query.q.scales));
    query.w[0] = 1.f;
    Scores mixed(seed, ordered(-1.f));
    std::fill_n(mixed.begin(), kIndexTopK, ordered(1.f));
    assert(query.cutoff(mixed, kIndexTopK) == 107);
    assert(query.cutoff(mixed, seed) == 0);
    mixed[0] = ordered(0.f);
    assert(query.cutoff(mixed, kIndexTopK) == 0);
    mixed[0] = ordered(INFINITY);
    assert(query.cutoff(mixed, kIndexTopK) == 0);

    std::mt19937 rng(33);
    std::vector<PackedIndexPage> pages(3 * stride);
    std::vector<int32_t> table(3 * kNumKvSources * stride, -1);
    for (int s = 0; s < 3; ++s) for (int pg = 0; pg < stride; ++pg) {
        // Interleave private and shared physical pages, including COW tails.
        table[(s * kNumKvSources + src) * stride + pg] =
            pg + ((pg % 7 == 0 || pg >= 1023) ? s * stride : 0);
    }
    for (auto& p : pages) {
        for (auto& row : p.values) for (auto& v : row) v = rng();
        for (auto& row : p.scales) for (auto& v : row) v = 124 + rng() % 7;
    }
    for (int m : {1, 2, 4, 6, 8}) for (bool mixed : {false, true})
        for (int n : {63,64,65,511,512,513,2047,2048,2049,16384,65536,131072}) {
            auto stats = check(pages, table, m, n, mixed, Data::random, rng);
            check(pages, table, m, n, mixed, Data::random, rng, seed);
            if (m == 6 && n == 65536 && !mixed) {
                assert(stats.staged < stats.independent);
                std::printf("P33D random M6 64K: %zu -> %zu page loads, %zu logical bytes saved, %zu pruned\n",
                    stats.independent, stats.staged, (stats.independent - stats.staged) * sizeof(PackedIndexPage),
                    stats.skipped);
            }
        }
    for (Data data : {Data::ties, Data::negative, Data::skew, Data::outlier}) {
        for (int i = 0; i < int(pages.size()); ++i) {
            auto& p = pages[i];
            std::memset(p.values, 0x22, sizeof(p.values));
            const bool cold = (data == Data::skew || data == Data::outlier) && i % stride >= 32;
            std::memset(p.scales, cold ? 104 : 127, sizeof(p.scales));
            if (data == Data::outlier && i % stride == 32) p.scales[63][3] = 132;
        }
        auto stats = check(pages, table, 6, 16384, true, data, rng);
        check(pages, table, 6, 16384, true, data, rng, seed);
        if (data == Data::skew) {
            // 512 positive seeds, 1536 zero scores, followed by small
            // positive scores. Only K=512 may skip the cold pages.
            for (int pg = 8; pg < 32; ++pg)
                std::memset(pages[pg].values, 0, sizeof(pages[pg].values));
            for (int n : {65536, 131072}) {
                const auto small = check(pages, table, 6, n, false, data, rng);
                const auto large = check(pages, table, 6, n, false, data, rng, seed);
                assert(small.skipped == size_t((n - seed) / 64) && large.skipped == 0);
                std::printf("P37C mixed seed %d: top-512 skips %zu pages, top-2048 skips %zu\n",
                            n, small.skipped, large.skipped);
            }
        }
        if (data == Data::skew || data == Data::outlier) {
            assert(stats.skipped > 0);
            std::printf("P33D %s: %zu/%zu pages pruned (%.1f%%), %zu additional logical bytes saved\n",
                data == Data::skew ? "skew" : "outlier", stats.skipped, stats.staged,
                100. * stats.skipped / stats.staged, stats.skipped * sizeof(PackedIndexPage::values));
        }
    }
    // Random cold pages interspersed with hot needles and exact seed ties.
    // Exercise both sides of the cutoff with signed mixtures of heads.
    for (int trial = 0; trial < 8; ++trial) {
        for (int slot = 0; slot < 3; ++slot) for (int pg = 0; pg < 129; ++pg) {
            auto& p = pages[slot * stride + pg];
            std::memset(p.values, 0x22, sizeof(p.values));
            std::memset(p.scales, 127, sizeof(p.scales));
            if (pg < seed / 64) continue;
            for (auto& key : p.values) for (auto& v : key) v = rng();
            std::memset(p.scales, 99 + rng() % 17, sizeof(p.scales));
            if (rng() % 4 == 0) p.scales[rng() % 64][rng() % 4] = 135;
        }
        const auto stats = check(pages, table, 8, 8192, trial % 2, Data::random_skew, rng);
        check(pages, table, 8, 8192, trial % 2, Data::random_skew, rng, seed);
        assert(stats.skipped > 0 && stats.skipped < stats.staged - seed / 64);
    }
    std::puts("P33D host PASS: exact scores, top-512/2048, causal tails and zero false negatives");
}
