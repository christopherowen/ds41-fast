#include "ds41_prefill_w2_p42a_resw2.cuh"
#include "ds41_prefill_w2_dual_mb_plan.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace ds41::prefill_p42a;

void geometry() {
    static_assert(M == 64 && N == 256 && K == 576 && Blocks == 18);
    static_assert(Threads == 512 && Warps == 16 && Accumulators == 32);
    static_assert(sizeof(Shared::w) == 72 * 1024 && sizeof(Shared::sfb) == 5 * 1024);
    static_assert(sizeof(Shared::a) == 16384 && sizeof(Shared::out) == sizeof(Shared::a));
    static_assert(offsetof(Shared, a) == offsetof(Shared, out) && sizeof(Shared) <= 99 * 1024);
    static_assert(supported(12, 1, 99 * 1024) && !supported(12, 0, 99 * 1024));
    static_assert(!supported(12, 1, sizeof(Shared) - 1));
    std::array<int, N * Blocks> weights{};
    std::array<int, M * 8> acts{};
    std::array<int, Warps * N> strip{};
    for (int tid = 0; tid < Threads; ++tid) {
        assert(++acts.at(act_vec(tid / 8, tid % 8)) == 1);
        for (int pos = tid; pos < N * Blocks; pos += Threads)
            assert(++weights.at(weight_vec(pos / Blocks, pos % Blocks)) == 1);
        for (int j = 0; j < 2; ++j) {
            const int c = tid / 32 * 16 + j * 8 + tid % 4 * 2;
            for (int r : {tid % 32 / 4, tid % 32 / 4 + 8}) {
                const int idx = out_vec(r, c / 4) * 4 + c % 4;
                assert(strip.at(idx) == 0 && strip.at(idx + 1) == 0);
                strip[idx] = r * N + c + 1;
                strip[idx + 1] = r * N + c + 2;
            }
        }
    }
    for (int r = 0; r < Warps; ++r)
        for (int c = 0; c < N; ++c)
            assert(strip.at(4 * out_vec(r, c / 4) + c % 4) == r * N + c + 1);
}

void gates() {
    const char* key = "DS41_W2_P42A_RESW2";
    unsetenv(key);
    assert(!enabled());
    for (const char* v : {"0", "2", "1x", "", "1"}) {
        setenv(key, v, 1);
        assert(enabled() == (std::strcmp(v, "1") == 0));
    }
    for (int mode : {0, 1, 2, 3, 4}) {
        assert(eligible(true, mode, 1, 4096, 5120, 576, 16, 2) == (mode == 1 || mode == 4));
    }
    assert(eligible(true, 4, 1, 16384, 5120, 576, 16, 2));
    assert(!eligible(false, 4, 1, 16384, 5120, 576, 16, 2));
    assert(!eligible(true, 4, 0, 16384, 5120, 576, 16, 2));
    assert(!eligible(true, 4, 1, 16385, 5120, 576, 16, 2));
    assert(!eligible(true, 1, 1, 4096, 5120, 512, 16, 2));
    assert(!eligible(true, 1, 1, 4096, 4096, 576, 16, 2));
    assert(!eligible(true, 1, 1, 4096, 5120, 576, 15, 2));
    assert(!eligible(true, 1, 1, 4096, 5120, 576, 16, 0));
    for (const Band& bad : {Band{0, 5, 5120, 0, false, false}, Band{19, 2, 512, 4864, true, true},
                            Band{2, 2, 512, 256, false, true}, Band{0, 1, 256, 256, true, false}})
        assert(!bad.valid());
    for (int bands : {5, 10, 20}) {
        const auto plan = ds41::prefill_dual_mb::plan_p24a(9344, 7040, 12u << 20, bands);
        assert(plan.valid);
        int covered = 0;
        for (int i = 0; i < plan.transfers(); i += 2) {
            const int start = plan.band(i) * plan.a.tiles_per_band;
            for (int j = 0; j < plan.a.tiles_per_band; j += plan.a_cols / N) {
                const Band b{start + j, plan.a_cols / N, plan.a.band_cols, start * N, false, true};
                assert(b.valid() && b.first == covered && b.first < 32);
                covered += b.count;
            }
        }
        assert(covered == 20);
    }
}

// Use exactly representable block dots so lane reconstruction can be
// checked independently of tensor-core rounding. The GPU test covers MMA.
float fp4(unsigned x) {
    constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return (x & 8 ? -1.f : 1.f) * mag[x & 7];
}

void projection() {
    std::mt19937 rng(42);
    Shared s{};
    for (int col = 0; col < N; ++col) {
        std::array<uint8_t, K / 2> w{};
        std::array<uint8_t, Blocks> scales{};
        const int mode = col % 4 - 1;
        std::array<uint8_t, Blocks + 1> encoded{};
        encoded[0] = uint8_t(mode);
        encoded[1] = 123;
        for (int b = 0; b < Blocks; ++b) {
            if (mode > 0) {
                const unsigned delta = rng() % (1 << mode);
                encoded[2 + b * mode / 8] |= uint8_t(delta << (b * mode % 8));
                scales[b] = 123 + delta;
            } else {
                scales[b] = 115 + rng() % 24;
                encoded[b + 1] = scales[b];
            }
            for (int i = 0; i < 16; ++i) w[b * 16 + i] = uint8_t(rng());
            std::memcpy(s.w + weight_vec(col, b) * 16, w.data() + b * 16, 16);
        }
        for (int i = 0; i < Groups; ++i) {
            s.sfb[i][col] = scale_word(mode < 0 ? scales.data() : encoded.data(), mode >= 0, i);
            assert(s.sfb[i][col] == scale_word(scales.data(), false, i));
        }
        assert((s.sfb[4][col] >> 16) == 0x7f7f);
        float ref = 0, result = 0;
        for (int b = 0; b < Blocks; ++b) {
            float dot = 0, fragment = 0;
            for (int i = 0; i < 32; ++i) {
                const int k = b * 32 + i;
                dot += float(k % 7 - 3) * fp4(w[k / 2] >> (4 * (k % 2)));
            }
            const auto* p = s.w + weight_vec(col, b) * 16;
            for (int t = 0; t < 4; ++t)
                for (int half : {0, 16})
                    for (int j = 0; j < 4; ++j) {
                        const int i = half + 4 * t + j;
                        fragment += float((b * 32 + i) % 7 - 3) * fp4(p[i / 2] >> (4 * (j % 2)));
                    }
            const int sc = (s.sfb[b / 4][col] >> (8 * (b % 4))) & 255;
            ref += std::ldexp(dot, scales[b] - 127);
            result += std::ldexp(fragment, sc - 127);
            assert(std::memcmp(&ref, &result, sizeof(float)) == 0);
        }
    }
}

void ordered_scatter() {
    constexpr int rows = 513;
    for (bool shared : {true, false}) {
        const float routed[6] = {0x1p25f, 1.f, -0x1p25f, -0.f, 3.f, -1.f};
        std::vector<float> output(rows), scratch(rows, 1.f);
        std::vector<unsigned> tickets(rows);
        for (unsigned slot = 0; slot < 6; ++slot) {
            for (int start = 0; start < rows; start += M)
                for (int t = start; t < std::min(start + M, rows); ++t) {
                    assert(tickets[t] == slot);
                    const float x = t ? routed[slot] : -0.f;
                    (slot == 5 ? output : scratch)[t] = slot || shared ? scratch[t] + x : x;
                    tickets[t] = (slot + 1) % 6;
                }
        }
        for (int t = 0; t < rows; ++t) {
            const float ref = t ? 2.f : (shared ? 1.f : -0.f);
            assert(!tickets[t] && std::memcmp(&output[t], &ref, sizeof(float)) == 0);
        }
    }
}
} // namespace

int main() {
    geometry();
    gates();
    projection();
    ordered_scatter();
    std::printf("P42C ResW2 host OK (%zu B/CTA)\n", sizeof(Shared));
}
