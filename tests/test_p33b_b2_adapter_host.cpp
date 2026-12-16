#include "ds41_dspark_b2_adapter.hpp"
#include "ds41_spec.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "B2 failed line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

using namespace ds41::b2;
using ds41::gumbel_top8::Top8Cand;
using ds41::gumbel_top8::RankTop12LseCand;

static void verifier(const Adapter& model, const float* ctx, const Top8Cand* candidates) {
    RankTop12LseCand ranks[4];
    for (int i = 0; i < N; ++i) {
        const int r = candidates[i].id / (V/4);
        const int j = i < 12 ? i : (i < 14 ? i-12 : 0);
        ranks[r].id[j] = candidates[i].id;
        ranks[r].v[j] = candidates[i].logit;
        ranks[r].res_lse = -2.f;
    }
    // Enumerate the target support with dyadic probabilities. Each proposal
    // sees the exact same target winners, including mismatches and continuations.
    using Tree = ds41::MarkovConditionalTreeForker;
    int changed = 0, accepted = 0, rejected = 0;
    for (int seed = 0; seed < 256; ++seed) {
        const auto proposed = pick(model, ctx, ranks, 4, seed, 123, 3);
        CHECK(proposed.primary_id >= 0 && proposed.fork_alt_id != proposed.primary_id);
        changed += proposed.primary_id != 0;
        for (int perturb = 0; perturb < 2; ++perturb) {
            const int tok = perturb ? proposed.fork_alt_id : proposed.primary_id;
            auto plan = Tree::build_plan(42, {tok, tok, tok, tok, tok}, {}, {}, {});
            std::array<double, N> reference{}, emitted{};
            for (int i = 0; i < N; ++i) {
                const int winner = candidates[i].id;
                const double mass = i == 0 ? 17./32 : 1./32;
                const auto out = Tree::verify_exact_tree(plan, {winner, 123, 42, 42, 42, 42});
                CHECK(out[0] == winner);
                if (winner == tok) {
                    ++accepted;
                    CHECK(out.size() == 2 && out[1] == 123);
                } else {
                    ++rejected;
                    CHECK(out.size() == 1);
                }
                reference[i] += mass;
                for (int j = 0; j < N; ++j) if (out[0] == candidates[j].id) emitted[j] += mass;
            }
            double tvd = 0;
            for (int i = 0; i < N; ++i) tvd += 0.5 * std::abs(reference[i]-emitted[i]);
            CHECK(tvd == 0.);
        }
    }
    CHECK(accepted && rejected && changed);
    std::printf("B2 exact tree TVD=0.0 accepted=%d rejected=%d\n", accepted, rejected);
}

int main() {
    for (float conf : {-1.f, 0.f, .5f, 1.f, NAN}) {
        for (int j = 0; j < 8; ++j) {
            for (double p : {0., .1, .7, .99999, 1., double(NAN)}) {
                const auto v = tree_probs(j, conf, p, .2, .1);
                CHECK(v.primary >= 0. && v.second >= 0. && v.third >= 0.);
                CHECK(v.primary + v.second + v.third <= 1.+1e-14);
                CHECK(continuation_prob(j, p) >= 0. && continuation_prob(j, p) <= 1.);
            }
            const auto v = tree_probs(j, conf, .8, 0., 0.);
            CHECK(v.second == 0. && v.third == 0.);
        }
    }
    const auto low = tree_probs(1, .1f, .8, .1, .05);
    const auto high = tree_probs(1, .9f, .8, .1, .05);
    CHECK(low.primary < .5 && high.primary > .7 && high.primary < .8);
    CHECK(std::system("python3 -B tests/b2_adapter_reference.py") == 0);
    const char* bin = "build/test_p33b_fixture.bin";
    const char* ref = "build/test_p33b_fixture.ref";
    Adapter a;
    std::string err;
    CHECK(load(bin, a, &err));
    prepare_host(a);
    float x[H], ctx[C], logits[N], expected[N], repeated[N];
    CHECK(std::ifstream(ref, std::ios::binary).read(reinterpret_cast<char*>(expected), sizeof(expected)));
    for (int i = 0; i < H; ++i) x[i] = (i%23-11)/16.f;
    const int ids[N] = {0,1,2,3,4,5,6,7,8,9,10,11,32320,32321,64640,V-1};
    Top8Cand cand[N];
    for (int i = 0; i < N; ++i) cand[i] = {2.f-i/8.f, ids[i]};
    auto step = [&](float* out, int depth) {
        project_host(a, x, ctx);
        forward(a, ctx, cand, N, 4.25f, depth, out);
    };
    step(logits, 3);
    step(repeated, 3);
    CHECK(std::memcmp(logits, repeated, sizeof(logits)) == 0);
    float error = 0;
    for (int i = 0; i < N; ++i) {
        CHECK(std::isfinite(logits[i]) && std::isfinite(expected[i]));
        error = std::max(error, std::abs(logits[i]-expected[i]));
    }
    CHECK(error <= 1e-5f);
    verifier(a, ctx, cand);
    volatile float sink = 0;
    double times[7];
    for (double& us : times) {
        auto start = std::chrono::steady_clock::now();
        constexpr int rounds = 2000;
        for (int i = 0; i < rounds; ++i) {
            x[i%H] = (i%31-15)/16.f;
            step(logits, i%5);
            sink += logits[i%N];
        }
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/rounds;
    }
    std::sort(times, times+7);
    std::printf("B2 Python max_abs_err=%.8g host projection + 16 residuals %.3f us/step\n", error, times[3]);
    CHECK(std::isfinite(sink) && times[3] < (std::getenv("CI") ? 150. : 15.));
    for (int offset : {0, 8, 12, 16, 20, 24, 28, 32, 36, 40, 1000}) {
        std::fstream f(bin, std::ios::binary|std::ios::in|std::ios::out);
        f.seekg(offset);
        const char original = static_cast<char>(f.get());
        f.seekp(offset);
        f.put(original ^ 1).flush();
        CHECK(!load(bin, a, &err) && a.weights.empty() && !err.empty());
        f.seekp(offset);
        f.put(original);
    }
    std::ofstream(bin, std::ios::binary | std::ios::trunc).put('x');
    CHECK(!load(bin, a, &err));
    std::remove(bin);
    std::remove(ref);
}
