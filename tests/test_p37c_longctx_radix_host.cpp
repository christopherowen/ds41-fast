#include "ds41_longctx_radix_cand.hpp"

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
uint32_t bits(float score) {
    uint32_t word;
    std::memcpy(&word, &score, sizeof(word));
    return word;
}

// Replay the cyclic scoring grid into two canaried planes, then the
// four descending histograms and stable, packed two-count scan.
std::vector<int> check(int m, int len, const std::vector<int>& blocks,
                       const std::vector<float>& scores) {
    const int splits = std::min(8, 48 / m);
    assert(m * cand::stride_a <= cand::plane_words);
    assert(m * cand::stride_b <= cand::plane_words);
    std::array<uint32_t, cand::stride_a> a;
    std::array<uint32_t, cand::stride_b> b;
    a.fill(UINT32_MAX);
    b.fill(UINT32_MAX);
    auto at = [&](int ev) -> uint32_t& {
        return ev < cand::stride_a ? a.at(ev) : b.at(ev - cand::stride_a);
    };
    std::vector<int> positions;
    for (int block : blocks) for (int j = 0; j < 8; ++j) {
        if (block * 8 + j < len) positions.push_back(block * 8 + j);
    }
    const int n = cand::visible(int(blocks.size()), len);
    assert(n == int(positions.size()));
    const int k = std::min(n, kIndexTopK);
    std::vector<int> ref(n);
    std::iota(ref.begin(), ref.end(), 0);
    std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), [&](int x, int y) {
        const float a = std::isnan(scores[x]) ? -INFINITY : scores[x];
        const float b = std::isnan(scores[y]) ? -INFINITY : scores[y];
        return a == b ? positions[x] < positions[y] : a > b;
    });
    ref.resize(k);
    std::sort(ref.begin(), ref.end());
    for (int& i : ref) i = positions[i];

    for (int s = splits - 1; s >= 0; --s) {
        for (int base = 64 * s; base < int(blocks.size()) * 8; base += 64 * splits) {
            for (int r = 0; r < 64 && base + r < int(blocks.size()) * 8; ++r) {
                const int i = base + r;
                assert(at(i) == UINT32_MAX);
                at(i) = cand::ordinal(bits(i < n ? scores.at(i) : INFINITY));
            }
        }
    }
    std::vector<int> got(k, -1);
    if (n <= k) {
        for (int i = 0; i < n; ++i) got[i] = cand::position(blocks.data(), i);
    } else {
        uint32_t pivot = 0, mask = 0, need = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            unsigned hist[256]{};
            for (int i = 0; i < n; ++i) {
                assert(at(i) != UINT32_MAX && at(i) != 0);
                if ((at(i) & mask) == pivot) ++hist[(at(i) >> shift) & 255u];
            }
            int d = 255;
            while (hist[d] < need) {
                need -= hist[d--];
                assert(d >= 0);
            }
            pivot |= uint32_t(d) << shift;
            mask |= 255u << shift;
        }
        std::array<uint32_t, cand::groups> greater{}, equal{}, prefix{};
        for (int group = 0; group * 32 < n; ++group) {
            auto& gt = greater.at(group);
            auto& eq = equal.at(group);
            for (int lane = 0; lane < 32; ++lane) {
                const int i = group * 32 + lane;
                const uint32_t key = i < n ? at(i) : 0u;
                if (key > pivot) gt |= 1u << lane;
                if (key == pivot) eq |= 1u << lane;
            }
        }
        uint32_t total = 0;
        for (int tid = 0; tid < cand::threads; ++tid) {
            uint32_t packed = 0;
            for (int j = 0; j < cand::groups_per_thread; ++j) {
                const int g = tid * cand::groups_per_thread + j;
                prefix.at(g) = total + packed;
                packed += cand::counts(__builtin_popcount(greater.at(g)), __builtin_popcount(equal.at(g)));
            }
            total += packed;
        }
        assert(cand::offset(total, need) == unsigned(k));
        for (int group = 0; group * 32 < n; ++group) {
            const uint32_t gt = greater[group], eq = equal[group];
            for (int lane = 31; lane >= 0; --lane) {
                const uint32_t bit = 1u << lane;
                const uint32_t before = prefix[group] +
                    cand::counts(__builtin_popcount(gt & (bit - 1)), __builtin_popcount(eq & (bit - 1)));
                if ((gt & bit) || ((eq & bit) && (before >> 16) < need)) {
                    auto& dst = got.at(cand::offset(before, need));
                    assert(dst == -1);
                    dst = cand::position(blocks.data(), group * 32 + lane);
                }
            }
        }
    }
    assert(got == ref);
    return got;
}
// Independent teacher reference: causal max-pool, force the final block,
// select the best 2048 maxima, discard -inf, expand in position order.
std::vector<int> teacher(const std::vector<float>& scores, int len) {
    std::vector<float> maxima((len + 7) / 8, -INFINITY);
    for (int i = 0; i < len; ++i) maxima[i / 8] = std::fmax(maxima[i / 8], scores[i]);
    maxima.back() = INFINITY;
    std::vector<int> order(maxima.size());
    std::iota(order.begin(), order.end(), 0);
    const int last = int(order.size()) - 1;
    const int k = std::min(int(order.size()), kCandidateTopKBlocks);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
        if (a == last || b == last) return a == last && b != last;
        return maxima[a] == maxima[b] ? a < b : maxima[a] > maxima[b];
    });
    order.resize(k);
    while (!order.empty() && maxima[order.back()] == -INFINITY) order.pop_back();
    std::sort(order.begin(), order.end());
    return order;
}

// Mirror the device's four radix passes and tile-local packed scans.
// A global 16-bit tie count would wrap on a uniform 1M row.
std::vector<int> select_blocks(const std::vector<float>& scores, int len) {
    std::vector<uint32_t> ord(scores.size());
    std::transform(scores.begin(), scores.end(), ord.begin(), [](float v) { return cand::ordinal(bits(v)); });
    const int last = (len - 1) / 8;
    std::vector<uint32_t> keys(last + 1);
    for (int b = 0; b <= last; ++b) keys[b] = cand::block_score(ord.data(), b, last);
    uint32_t pivot = 0, mask = 0, need = cand::max_blocks;
    for (int shift = 24; shift >= 0; shift -= 8) {
        unsigned hist[256]{};
        for (auto v : keys) if ((v & mask) == pivot) ++hist[(v >> shift) & 255];
        int digit = 255;
        while (need > hist[digit]) {
            need -= hist[digit--];
            assert(digit >= 0);
        }
        pivot |= uint32_t(digit) << shift;
        mask |= 255u << shift;
    }
    std::vector<int> out(cand::max_blocks, -1);
    uint32_t written = 0;
    for (int base = 0; base <= last; base += cand::threads) {
        uint32_t before = 0;
        for (int b = base; b < base + cand::threads && b <= last; ++b) {
            const uint32_t v = keys[b];
            if (v > pivot || (v && v == pivot && (before >> 16) < need)) {
                int& dst = out.at(written + cand::offset(before, need));
                assert(dst == -1);
                dst = b;
            }
            before += cand::counts(v > pivot, v && v == pivot);
        }
        written += cand::offset(before, need);
        need -= std::min(need, before >> 16);
    }
    out.resize(written);
    assert(out == teacher(scores, len));
    assert(out.back() == last);
    assert(cand::visible(int(out.size()), len) <= cand::max_keys);
    return out;
}

void check_l20(std::mt19937& rng) {
    for (int len : {16384, 16385, 65536, 131072, 262144, 524288, 1048544, kMaxCtx}) {
        // Poison future keys, including those in the last partial block.
        std::vector<float> scores(len + 64, INFINITY);
        for (int i = 0; i < len; ++i) scores[i] = -float(i);
        const auto blocks = select_blocks(scores, len);
        assert(blocks.size() == 2048);
        for (int b = 0; b < 2047; ++b) assert(blocks[b] == b);
        assert(blocks[2047] == (len - 1) / 8);
        assert(cand::position(blocks.data(), 512) == 512);
        // A later layer can make the first key missed by the old selector win.
        std::vector<float> later(cand::max_keys, -1.f);
        later[512] = 100.f;
        const auto winners = check(8, len, blocks, later);
        assert(winners.back() == 512);
        for (int i = 0; i < len; ++i) scores[i] = float(int(rng() % 100000) - 50000);
        assert(select_blocks(scores, len).size() == 2048);
        std::fill_n(scores.begin(), len, -0.f);
        assert(select_blocks(scores, len) == blocks);
        std::fill_n(scores.begin(), len, -INFINITY);
        scores[0] = NAN;
        scores[7] = -2.f;
        scores[23] = INFINITY;
        assert((select_blocks(scores, len) == std::vector<int>{0, 2, (len - 1) / 8}));
    }
    for (int len = 16385; len <= 16448; ++len) {
        std::vector<float> scores(len + 64, INFINITY);
        for (int i = 0; i < len; ++i) scores[i] = float(int(rng() % 19) - 9);
        assert(select_blocks(scores, len).size() == 2048);
    }
}

void check_projection() {
    // BF16 round-to-nearest-even before multiplying by 1/sqrt(32*128).
    auto weight = [](float x) {
        uint32_t u = bits(x);
        u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        std::memcpy(&x, &u, sizeof(x));
        return x / 64.f;
    };
    const float a = 1.f + 1.f / 512.f, b = 1.f;
    assert(a * 1024.f > b * 1025.f);
    assert(weight(a) * 1024.f == 16.f && weight(b) * 1025.f == 16.015625f);
    assert(weight(1.f + 1.f / 256.f) == weight(1.f));
    assert(weight(1.f + 3.f / 256.f) == weight(1.f + 1.f / 64.f));
    std::vector<int> blocks(2048);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::vector<float> cutoff(cand::max_keys, 0.f);
    std::fill_n(cutoff.begin(), 511, 20.f);
    cutoff[511] = weight(a) * 1024.f;
    cutoff[512] = weight(b) * 1025.f;
    assert(check(1, 16384, blocks, cutoff).back() == 512);
    cutoff[511] = a * 1024.f / 64.f;
    assert(check(1, 16384, blocks, cutoff).back() == 511);

    // 2046 better blocks plus a forced last block leave one place.
    std::vector<float> scores(16385, 0.f);
    for (int i = 0; i < 2046; ++i) scores[i * 8 + 7] = 20.f;
    scores[2046 * 8] = weight(a) * 1024.f;
    scores[2047 * 8] = weight(b) * 1025.f;
    assert(select_blocks(scores, int(scores.size()))[2046] == 2047);
    scores[2046 * 8] = a * 1024.f / 64.f;
    assert(select_blocks(scores, int(scores.size()))[2046] == 2046);
}
} // namespace

int main() {
    static_assert(cand::max_keys == 16384 && cand::groups == 512 && cand::groups_per_thread == 2);
    static_assert(cand::ordinal(0xffffffffu) == cand::ordinal(0xff800000u));
    static_assert(cand::ordinal(0x7fc00000u) == cand::ordinal(0xff800000u));
    static_assert(cand::visible(0, 16383) == 16383 && cand::position(nullptr, 511) == 511);
    static_assert(cand::ordinal(0x80000000u) == cand::ordinal(0));
    std::mt19937 rng(37);
    check_l20(rng);
    check_projection();
    std::vector<float> scores(cand::max_keys);
    int trials = 0;
    for (int m = 1; m <= 8; ++m) {
        for (int count : {64, 65, 66, 127, 384, 385, 511, 512, 513, 1023, 1024, 1025, 2047, 2048}) {
            for (int tail = 1; tail <= 8; ++tail) {
                const int len = (m % 2 ? 65536 : kMaxCtx) - 8 + tail;
                std::vector<int> blocks;
                int block = 0;
                for (int i = 1; i < count; ++i) blocks.push_back(block += 1 + rng() % 6);
                blocks.push_back((len - 1) / 8);
                for (int mode = 0; mode < 6; ++mode) {
                    for (int i = 0; i < cand::max_keys; ++i) {
                        auto& f = scores[i];
                        if (mode == 0) f = i & 1 ? -0.f : 0.f;
                        if (mode == 1) f = float(int(rng() % 9) - 5);
                        if (mode == 2) f = (i % 5 == 0 ? -INFINITY : float(i));
                        if (mode == 3) f = i < 511 ? INFINITY : -1.f;
                        if (mode >= 4) {
                            uint32_t word = mode == 4 ? 0xbf800000u + rng() % 256 : uint32_t(rng());
                            std::memcpy(&f, &word, sizeof(f));
                        }
                    }
                    check(m, len, blocks, scores);
                    ++trials;
                }
            }
        }
    }
    std::printf("P37C PASS: independent L20 top-2048 through 1M, BF16 cutoff, %d radix rows vs FP32 partial_sort, M1-8, all causal tails\n", trials);
}
