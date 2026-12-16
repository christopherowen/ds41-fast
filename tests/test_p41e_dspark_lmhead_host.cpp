#include "ds41_dspark_packed_head.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>

namespace p = ds41::p37d;

static void exact_head(int cols) {
    constexpr int n = 67;
    std::vector<int8_t> w(n*cols);
    std::mt19937 rng(41);
    for (auto& x : w) x = int8_t(int(rng()%256)-128);
    std::fill_n(w.begin(),cols,0);
    for (int v = 1; v < n; ++v) w[v*cols-1] = -128;
    const auto original = w;
    p::PackedHead h;
    assert(p::pack_head(w.data(),n,cols,7,h) && p::valid_head(h));
    assert(w == original && h.tiles.size() == n*10);
    auto view = h.view();
    for (int v = 0; v < n; ++v) {
        for (int i = 0; i < 320; ++i) {
            const auto q = p::decode_lane<7>(view,v*10+i/32,i%32);
            if (i*16 < cols) assert(std::memcmp(&q,w.data()+v*cols+i*16,16) == 0);
            else assert(!(q.x | q.y | q.z | q.w));
        }
    }
    h.patches.pop_back();
    assert(!p::valid_head(h));
}

// Independent scalar reconstruction and exhaustive error minimization.
static void draft_codec() {
    std::mt19937 rng(141);
    p::Draft5Tile tile{};
    for (int it = 0; it < 4096; ++it) {
        int8_t a[16], b[16];
        for (auto& x : a) x = int8_t(int(rng()%256)-128);
        if (it < 256) std::fill_n(a,16,int8_t(it-128));
        if (it >= 256 && it < 272) {
            std::fill_n(a,16,0);
            a[it-256] = -128;
        }
        const int lane = it%32;
        p::pack_draft5_lane(a,tile,lane);
        const auto q = p::decode_draft5_lane(tile,lane);
        std::memcpy(b,&q,16);
        const int esc = (tile.meta[lane] >> 4) & 15;
        assert(b[esc] == a[esc]);
        int err = 0, best = INT32_MAX;
        for (int j = 0; j < 16; ++j) err += (a[j]-b[j])*(a[j]-b[j]);
        for (int s = 1; s <= 16; ++s) {
            int sum = 0, peak = 0;
            for (int x : a) {
                const int d = x - s*std::clamp(int(std::round(double(x)/s)),-8,7);
                sum += d*d;
                peak = std::max(peak,d*d);
            }
            best = std::min(best,sum-peak);
        }
        assert(err == best);
    }
}

// Deterministic synthetic ranking experiment. Use actual quantized dot
// products and the same per-stripe rescore policy as the CUDA launcher.
static void parity() {
    constexpr int n = 8195, k = 512, trials = 1024;
    std::mt19937 rng(41);
    std::normal_distribution<float> normal(0,23);
    std::vector<int8_t> w(n*k), approx(n*k);
    for (auto& x : w) x = int8_t(std::clamp(int(std::round(normal(rng))),-127,127));
    p::Draft5Tile tile{};
    for (int i = 0; i < n*k; i += 16) {
        p::pack_draft5_lane(w.data()+i,tile,0);
        const auto q = p::decode_draft5_lane(tile,0);
        std::memcpy(approx.data()+i,&q,16);
    }
    std::vector<int> ref(n), scores(n), ids(n), order(n);
    int winners = 0, matches = 0;
    for (int it = 0; it < trials; ++it) {
        int8_t x[k];
        for (auto& a : x) a = int8_t(int(rng()%63)-31);
        for (int v = 0; v < n; ++v) {
            int r = 0, s = 0;
            for (int j = 0; j < k; ++j) {
                r += x[j]*w[v*k+j];
                s += x[j]*approx[v*k+j];
            }
            ref[v] = r;
            scores[v] = s;
        }
        auto top = [](const std::vector<int>& vals, auto first, auto last, int count) {
            std::partial_sort(first,first+count,last,[&](int a, int b) {
                return vals[a] > vals[b] || (vals[a] == vals[b] && a < b);
            });
        };
        std::iota(ids.begin(),ids.end(),0);
        order = ids;
        for (int i = 0; i < n; i += p::kDraftStripe) {
            const int end = std::min(n,i+p::kDraftStripe);
            const int count = std::min(end-i,p::kDraftRefine);
            top(scores,ids.begin()+i,ids.begin()+end,count);
            for (int j = i; j < i+count; ++j) scores[ids[j]] = ref[ids[j]];
        }
        top(ref,order.begin(),order.end(),8);
        top(scores,ids.begin(),ids.end(),8);
        winners += order[0] == ids[0];
        for (int i = 0; i < 8; ++i) matches += order[i] == ids[i];
    }
    std::printf("P41E synthetic packed5 argmax %d/%d, ordered top-8 %d/%d\n",
                winners,trials,matches,8*trials);
    assert(winners*1000 > 997*trials && matches*1000 > 997*8*trials);
}

int main() {
    static_assert(std::is_standard_layout_v<p::ProposalHead>);
    static_assert(sizeof(p::Draft5Tile)*8 == 5*512);
    constexpr auto flag = "DS41_DSPARK_HEAD_PACKED5";
    unsetenv(flag);
    assert(p::env_dspark_head_packed5());
    for (auto s : {"", "0", "1junk", "2", "1"}) {
        setenv(flag,s,1);
        assert(p::env_dspark_head_packed5() == (s[0] == '\0' || std::strcmp(s,"1")==0));
    }
    unsetenv(flag);
    assert(!p::can_launch_packed7(1,32320,p::kPbRem,false,false));
    assert(!p::head_shape(32,p::kPbRem,6) && !p::head_shape(1,5055,7));
    exact_head(5120);
    exact_head(p::kPbRem);
    draft_codec();
    parity();
}
