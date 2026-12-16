#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_request_spec_state.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

using Controller = ds41::gumbel_top8::C1BayesRenewalTreeController;
using Model = ds41::joint_survival::Model;
static_assert(sizeof(Model) < 2048);

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Pass 29E failure at line %d: %s\n", __LINE__, #expr); \
    std::exit(1); } } while (false)

static void test_plans() {
    unsetenv("DS41_JOINT_PREFIX_SURVIVAL");
    CHECK(!Controller{}.joint.enabled);
    setenv("DS41_JOINT_PREFIX_SURVIVAL", "0", 1);
    const Controller legacy{};
    setenv("DS41_JOINT_PREFIX_SURVIVAL", "1", 1);
    const Controller joint{};
    unsetenv("DS41_JOINT_PREFIX_SURVIVAL");
    CHECK(!legacy.joint.enabled && joint.joint.enabled);
    float ms[9];
    ds41::StaticSpecCostTable{}.fill_ms_by_m(ms);
    std::mt19937 rng(29);
    std::uniform_real_distribution<double> prob(0., 1.);
    int changes = 0;
    for (int i = 0; i < 4096; ++i) {
        double p[7], q[7], r[7], cont[2] = {prob(rng), prob(rng)};
        float a[7], b[7], c[7], pc[2] = {float(cont[0]), float(cont[1])};
        for (int j = 0; j < 7; ++j) {
            p[j] = i < 2 ? i : prob(rng);
            q[j] = (1-p[j])*prob(rng);
            r[j] = (1-p[j]-q[j])*prob(rng);
            a[j] = p[j];
            b[j] = q[j];
            c[j] = r[j];
        }
        const int k = i % 8, f = i % 3, m = 1 + (i / 9) % 8;
        const int d = k >= 2 ? i % (k-1) : -1;
        const int len = (i / 5) % 3;
        const float row = i % 2 ? 1.2f : -1.f;
        const auto old = legacy.plan(k, p, q, r, ms, f, m, 0, row);
        for (const Controller* ctrl : {&legacy, &joint}) {
            if (ctrl == &joint) {
                joint.joint.apply(7, a, b, c);
                float survival = 1;
                for (int j = 0; j < 7; ++j) {
                    const float next = survival * a[j];
                    CHECK(next >= 0 && next <= survival);
                    CHECK(b[j] >= 0 && c[j] >= 0 && a[j]+b[j]+c[j] <= 1.000001f);
                    if (j == 0 || j >= 5) CHECK(a[j] == float(p[j]));
                    if (j > 0 && j < 5) {
                        const double z = 1 + (joint.joint.odds[j]-1.) * p[j];
                        CHECK(std::abs(a[j] - joint.joint.odds[j]*p[j]/z) < 2e-7);
                    }
                    survival = next;
                }
            }
            const auto plan = ctrl->plan(k, p, q, r, ms, f, m, 0, row);
            const auto ref = ds41::top16_bayes::select_dynamic_renewal_tree(
                a, b, c, ms, ctrl->lambda_ema(), 0, k, f, m, row);
            CHECK(std::memcmp(&plan, &ref, sizeof(plan)) == 0);
            changes += plan.K != old.K || plan.F != old.F;
            const auto yt = ctrl->plan_ytree(k, p, q, r, d, len, cont, ms, f, m, 0, row);
            const auto yr = ds41::ytree_p28a::select_ytree_renewal_plan(
                a, b, c, d, len, len ? pc : nullptr, ms, ctrl->lambda_ema(), 0, k, f, m,
                row >= 0 ? row : ctrl->fork_row_ms);
            CHECK(std::memcmp(&yt, &yr, sizeof(yt)) == 0);
        }
    }
    CHECK(changes > 0);
}

// A prefix-dependent toy target. Every primary and fork row is sampled at
// its own absolute position, including rows on paths that will be rejected.
static int sample(int prev, int pos, uint64_t seed) {
    float z[8];
    for (int t = 0; t < 8; ++t) z[t] = float((prev*17 + t*7 + pos*3) % 13) / 4;
    return ds41::sample_token_exact(z, 8, pos, {seed, 1.f, 1.f, 0});
}

struct Stream {
    Controller ctrl;
    std::array<int, 512> tokens{};
    int pos = 0;
    int continuations = 0;

    void advance(uint64_t seed) {
        const double p[5] = {.51, .65, .71, .74, .82};
        const double q[5] = {.39, .24, .17, .15, .12};
        const double r[5] = {.08, .08, .08, .07, .03};
        const double pc[2] = {.91, .88};
        ds41::StaticSpecCostTable cost;
        float ms[9];
        cost.fill_ms_by_m(ms);
        const auto plan = ctrl.plan_ytree(5, p, q, r, 0, 2, pc, ms, 2, 8, 1, cost.fork_row_ms);
        int primary[5]{}, alt[2]{}, rows[2]{}, cont[2]{}, sampled[8]{};
        CHECK(plan.total_m <= 8);
        for (int j = 0; j < plan.K; ++j) primary[j] = (pos+j) % 8;
        const int prev = pos ? tokens[pos-1] : 0;
        for (int j = 0; j <= plan.K; ++j)
            sampled[j] = sample(j ? primary[j-1] : prev, pos+j, seed);
        int row = plan.K + 1;
        for (int f = 0; f < plan.F; ++f) {
            const int d = plan.fork_depth[f];
            rows[f] = row;
            alt[f] = (primary[d] + plan.fork_rank[f]) % 8;
            for (int j = 0; j < plan.fork_len[f]; ++j) {
                if (j) cont[j-1] = (alt[f]+j) % 8;
                sampled[row++] = sample(j ? cont[j-1] : alt[f], pos+d+1+j, seed);
            }
        }
        CHECK(row == plan.total_m);
        const auto out = ds41::ytree_p28a::verify_ytree_step_from_sampled(
            sampled, row, pos, plan.K, primary, plan.F, plan.fork_depth, alt, plan.fork_len,
            rows, cont, int(tokens.size())-pos, -1);
        CHECK(out.emitted_count > 0);
        continuations += out.win_fork_kv_len > 1;
        for (int j = 0; j < out.emitted_count; ++j) {
            CHECK(pos < int(tokens.size()));
            CHECK(out.emitted_tokens[j] == sample(pos ? tokens[pos-1] : 0, pos, seed));
            tokens[pos++] = out.emitted_tokens[j];
        }
        ctrl.observe_step(out.emitted_count, cost.step_ms(1+plan.K, plan.total_fork_rows),
                          1+plan.K, plan.total_fork_rows);
    }
};

static void test_streams() {
    Stream solo[8], batch[8];
    for (int i = 0; i < 8; ++i) {
        solo[i].ctrl.joint.enabled = batch[i].ctrl.joint.enabled = true;
        while (solo[i].pos < 512) solo[i].advance(1234+i);
    }
    int continuations = 0;
    for (int round = 0; round < 512; ++round) {
        for (int i = 0; i < 8; ++i) {
            if (batch[i].pos < 512) batch[i].advance(1234+i);
        }
    }
    for (int i = 0; i < 8; ++i) {
        CHECK(batch[i].tokens == solo[i].tokens);
        CHECK(batch[i].ctrl.steps == solo[i].ctrl.steps);
        CHECK(batch[i].ctrl.lambda_ema() == solo[i].ctrl.lambda_ema());
        continuations += batch[i].continuations;
    }
    CHECK(continuations > 0);
    std::printf("Pass 29E host GSAMPLE=2: 4096 tokens, solo == C8, 0-ULP, TVD=0.0, %d continuations\n",
                continuations);
}

template<class Fn>
static double micros(Fn fn) {
    using Clock = std::chrono::steady_clock;
    constexpr int n = 50000;
    volatile float sink = 0;
    const auto start = Clock::now();
    for (int i = 0; i < n; ++i) sink += fn(i);
    CHECK(sink > 0);
    return std::chrono::duration<double, std::micro>(Clock::now()-start).count()/n;
}

static void test_latency() {
    Controller ctrl{};
    ctrl.joint.enabled = true;
    const double adjust = micros([&](int i) {
        float a[7]{}, b[7]{}, c[7]{};
        for (int j = 1; j < 5; ++j) {
            a[j] = ((i+j)%80)*.01f;
            b[j] = .12f;
            c[j] = .07f;
        }
        ctrl.joint.apply(7, a, b, c);
        float sum = 0;
        for (int j = 1; j < 5; ++j) sum += a[j]+b[j]+c[j];
        return sum;
    });
    const double tree = micros([&](int i) {
        double p[7] = {.55, .63, .67, .71, .76, .81, .94};
        const double q[7] = {.32, .21, .16, .15, .12, .09, .04}, pc[2] = {.8, .9};
        p[1] = (i%78)*.01;
        return ctrl.plan_ytree(7, p, q, nullptr, 0, 2, pc, nullptr, 2).expected_emit;
    });
    std::printf("Pass 29E: %zu bytes, calibration %.4f us, Y-tree %.4f us\n",
                sizeof(Model), adjust, tree);
    CHECK(adjust < 1 && tree < 2);
}

int main() {
    test_plans();
    test_streams();
    test_latency();
    const char* trace_path = std::getenv("DS41_TEST_TRC2");
    if (trace_path && *trace_path) {
        CHECK(std::system("python3 tools/audit_first_rejection_oracle.py \"$DS41_TEST_TRC2\" --check") == 0);
    } else {
        std::puts("Pass 29E: optional live CV skipped (DS41_TEST_TRC2 unset)");
    }
}
