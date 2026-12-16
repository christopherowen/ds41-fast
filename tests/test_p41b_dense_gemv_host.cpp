#include "ds41_decode_fused.cuh"

#include <array>
#include <cassert>
#include <cstdio>

namespace {
using namespace ds41::decode_fused;
using ds41::sharded::dense_vector_col;

void test_dispatch() {
    constexpr auto base = DenseLoad::P12, wide = DenseLoad::Wide, async = DenseLoad::Async;
    static_assert(parse_dense_load(nullptr) == wide && parse_dense_load("") == wide);
    static_assert(parse_dense_load("0") == base && parse_dense_load("1") == async);
    static_assert(parse_dense_load("2") == wide && parse_dense_load("21") == base);
    static_assert(parse_dense_load("-1") == base && parse_dense_load("3") == base);

    for (int m = 0; m <= 128; ++m) {
        const bool small = 1 <= m && m <= 8;
        for (int k : {1280, 4096, 5120}) {
            const int step = k == 1280 ? 8 : 16;
            for (auto mode : {base, async, wide}) {
                assert(dense_load_for(mode, m, k, step, 16, 32, 8) == (small ? mode : base));
                assert(dense_load_for(mode, m, k, step, 16, 48, 8) ==
                       (small && mode != base ? async : base));
                assert(dense_load_for(mode, m, k, step, 16, 40, 8) == base);
                assert(dense_load_for(mode, m, k, step, 8, 32, 8) == base);
                assert(dense_load_for(mode, m, k, step, 16, 32, 4) == base);
                assert(dense_load_for(mode, m, k - 32, step, 16, 32, 8) == base);
            }
        }
    }
    assert(dense_load_for(wide, 6, 0, 8, 16, 32, 8) == base);
    assert(dense_load_for(wide, 6, 1280, 0, 16, 32, 8) == base);
    assert(dense_load_for(wide, 6, 1280, 16, 16, 32, 8) == base);
    alignas(32) uint8_t buffers[128]{};
    auto pair = [&](int off, int sc) {
        return dense_load_for_buffers(wide, 6, 5120, 16, buffers + 16, buffers + 8,
                                      buffers, buffers + 24, buffers + off, buffers + sc);
    };
    assert(pair(32, 8) == wide);
    assert(pair(48, 8) == async);
    assert(pair(32, 9) == base);
    assert(pair(40, 8) == base);
}

// Model the vector stores and the two m8n8 address groups independently.
// Each group of eight 16-byte requests must cover all 32 banks exactly once.
void test_tile(int rows, int step, bool wide) {
    std::array<int, 32 * 32> shared{};
    const int width = step * 2;
    const int halves = wide ? 2 : 1;
    const int vectors = width / halves;
    for (int u = 0; u < rows * vectors; u += 8) {
        for (int h = 0; h < halves; ++h) {
            unsigned mask = 0;
            for (int i = 0; i < 8; ++i) {
                const int r = (u + i) / vectors, c = ((u + i) % vectors) * halves + h;
                const int dest = dense_vector_col(r, c, wide);
                assert(dest >= 0 && dest < width);
                assert(!shared[r * width + dest]);
                shared[r * width + dest] = r * width + c + 1;
                mask |= 1u << (dest & 7);
            }
            assert(mask == 255u);
        }
    }
    for (int warp = 0; warp < rows / 8; ++warp) {
        for (int k = 0; k < step; ++k) {
            for (int half = 0; half < 2; ++half) {
                unsigned mask = 0;
                for (int i = 0; i < 8; ++i) {
                    const int lane = half * 8 + i;
                    const int r = warp * 8 + (lane & 7);
                    const int col = dense_vector_col(r, k * 2 + (lane >> 3), wide);
                    mask |= 1u << (col & 7);
                    assert(shared[r * width + col] == r * width + k * 2 + half + 1);
                }
                assert(mask == 255u);
            }
        }
    }
}
} // namespace

int main() {
    test_dispatch();
    for (int rows : {8, 32})
        for (int step : {8, 16})
            for (bool wide : {false, true}) test_tile(rows, step, wide);
    std::puts("Pass 41B dense GEMV dispatch, alignment and shared tile mapping passed");
}
