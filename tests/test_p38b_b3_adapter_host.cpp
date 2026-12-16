#include "ds41_dspark_b3_adapter.hpp"
#include "ds41_dspark_b2_adapter.hpp"
#include "ds41_ytree_cont_p28a.hpp"
#include <array>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
using namespace ds41::b3;
static const char* path = "build/test_p38b_fixture.bin";

static void write_fixture(const std::vector<uint16_t>& data) {
    Header h = {{'D','S','4','1','C','1','6','C'}, 1,V,H,N,C,E,F,M,P,W,14695981039346656037ULL};
    for (auto v : data)
        for (auto byte : {v & 255, v >> 8}) h.digest = (h.digest ^ byte)*1099511628211ULL;
    std::ofstream file(path, std::ios::binary);
    CHECK(file.write(reinterpret_cast<char*>(&h), sizeof(h)));
    CHECK(file.write(reinterpret_cast<const char*>(data.data()), data.size()*2));
}

static Adapter fixture() {
    Adapter model;
    std::string err;
    unsetenv("DS41_DSPARK_B3_ADAPTER");
    setenv("DS41_DSPARK_B2_ADAPTER", "b2.bin", 1);
    CHECK(load_env(model, &err) && !model.enabled());
    setenv("DS41_DSPARK_B3_ADAPTER", path, 1);
    CHECK(!load_env(model, &err) && !err.empty());
    unsetenv("DS41_DSPARK_B2_ADAPTER");
    std::vector<uint16_t> w(Count);
    constexpr uint16_t one = 0x3c00;
    w[Scale] = 0x4200;  // 3
    w[Projection] = one;
    w[Projection+H-1] = 0x3800;
    w[Context] = one;
    w[Embedding+E] = 0xc000;
    w[Embedding+2*E] = 0x4000;
    w[Hidden+C+5] = one;  // prev match
    w[Output] = one;
    w[Plan+1] = one;      // primary Gumbel
    w[Plan+P+24] = one;   // ConfHead
    w[Plan+2*P+30] = one; // depth 3
    for (int i = 0; i < 3; ++i) w[Classes+i*W+i] = one;
    write_fixture(w);
    CHECK(load_env(model, &err) && model.enabled() && err.empty() && model.weights == w);
    ds41::b2::Adapter older;
    CHECK(!ds41::b2::load(path, older));
    Adapter tmp = model;
    for (int offset : {0,8,12,16,20,24,28,32,36,40,44,48,1000,4799425}) {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(offset);
        const char original = static_cast<char>(f.get());
        f.seekp(offset);
        f.put(original ^ 1).flush();
        CHECK(!load_env(tmp, &err) && !tmp.enabled() && tmp.digest == 0 && !err.empty());
        f.seekp(offset);
        f.put(original);
    }
    std::ofstream(path, std::ios::app | std::ios::binary).put('x');
    CHECK(!load(path, tmp));
    std::ofstream(path, std::ios::binary).put('x');
    CHECK(!load(path, tmp));
    for (int value : {0,0x4201,0xbc00}) {
        w[Scale] = value;
        write_fixture(w);
        CHECK(!load(path, tmp));
    }
    w[Scale] = one;
    w[Embedding] = 0x7e00;
    write_fixture(w);
    CHECK(!load(path, tmp));
    std::remove(path);
    unsetenv("DS41_DSPARK_B3_ADAPTER");
    return model;
}

static Packet example() {
    Packet a{};
    a.seed = 0xfedcb98712345678ULL;
    a.pos = 0x123456789ULL;
    a.n = N;
    a.prev = 3;
    a.depth = 3;
    a.conf = .625f;
    a.lse = 4.25f;
    for (int i = 0; i < N; ++i) {
        a.v[i] = 2.f-i/8.f;
        a.id[i] = i;
    }
    return a;
}

static void check_model(const Adapter& model, bool analytic) {
    float x[H], ctx[C];
    for (int i = 0; i < H; ++i) x[i] = (i%23-11)/16.f;
    x[0] = 1.f;
    x[H-1] = .5f;
    const auto* w = model.weights.data();
    project_host(w, x, ctx);
    Packet a = example();
    Scratch s{};
    const auto out = evaluate(w, ctx, a, s);
    float sum = 0.f;
    for (float p : out.prob) {
        CHECK(p >= 0.f && p <= 1.f);
        sum += p;
    }
    CHECK(std::abs(sum-1.f) < 1e-6f);
    for (int i = 0; i < N; ++i) {
        CHECK(s.noise[i] == float(ds41::Philox4x32::gumbel_f64(a.seed, a.pos, a.id[i])));
        CHECK(std::abs(s.clean[i]-a.v[i]) <= 3.f);
        if (i) CHECK(s.score[s.order[i-1]] >= s.score[s.order[i]]);
        if (i < 3) CHECK(out.id[i] == a.id[s.order[i]]);
    }
    if (analytic) {
        CHECK(ctx[0] == float(std::tanh(1.25)));
        CHECK(s.clean[1] < a.v[1]-2.f && s.clean[2] > a.v[2]+2.f);
        CHECK(std::abs(s.clean[3]-a.v[3]-3*std::tanh(1.)) < 1e-6);
        CHECK(s.logits[0] == std::max(0.f, s.noise[out.id[0]]*.25f));
        CHECK(s.logits[1] == a.conf && s.logits[2] == 1.f && s.logits[3] == 0.f);
        CHECK(std::abs(out.prob[2]/out.prob[3]-std::exp(1.)) < 1e-6);
    }
    Scratch other{};
    Packet b = a;
    b.seed++;
    evaluate(w, ctx, b, other);
    CHECK(!std::memcmp(s.clean, other.clean, sizeof(s.clean)));
    CHECK(std::memcmp(s.noise, other.noise, sizeof(s.noise)));
    b.n = 3;
    b.conf = NAN;
    b.depth = 7;
    const auto short_row = evaluate(w, ctx, b, other);
    CHECK(short_row.id[2] >= 0 && other.feature[24] == -1.f && other.feature[31] == 1.f);
    b.n = 2;
    CHECK(evaluate(w, ctx, b, other).prob[3] == 1.f);
    b.n = N;
    b.id[4] = V;
    CHECK(evaluate(w, ctx, b, other).id[0] == -1);
    const auto repeated = evaluate(w, ctx, a, other);
    CHECK(!std::memcmp(&out, &repeated, sizeof(out)));
    if (!analytic) {
        std::printf("export check ids=%d,%d,%d probabilities", out.id[0], out.id[1], out.id[2]);
        for (float p : out.prob) std::printf(" %.9g", p);
        std::puts("");
    }
}

// Exhaust the target support including a token outside the shortlist. Sample the
// next target on the correct branch and check the existing Y verifier's emissions.
static void exact_tree(const Adapter& model) {
    Packet a = example();
    float ctx[C]{};
    Scratch scratch{};
    int primary = 0, sibling = 0, rejected = 0;
    for (int seed = 0; seed < 128; ++seed) {
        a.seed = seed;
        const auto pick = evaluate(model.weights.data(), ctx, a, scratch);
        const int depths[] = {0,0}, lens[] = {1,1}, rows[] = {2,3};
        std::array<double, N+1> mass{};
        for (int y = 0; y <= N; ++y) {
            const int targets[] = {y, 100+pick.id[0], 100+pick.id[1], 100+pick.id[2]};
            auto result = ds41::ytree_p28a::verify_ytree_step_from_sampled(
                targets, 4, 0, 1, pick.id, 2, depths, pick.id+1, lens, rows, nullptr, 2, -1);
            CHECK(result.emitted_tokens[0] == y);
            mass[result.emitted_tokens[0]] += y == N ? .5 : 1./32;
            if (result.emitted_count == 2) {
                CHECK(result.emitted_tokens[1] == 100+y);
                if (y == pick.id[0]) ++primary;
                else ++sibling;
            } else {
                CHECK(result.emitted_count == 1);
                ++rejected;
            }
        }
        double tvd = 0.;
        for (int y = 0; y <= N; ++y) tvd += .5*std::abs(mass[y]-(y == N ? .5 : 1./32));
        CHECK(tvd == 0.);
    }
    CHECK(primary == 128 && sibling == 256 && rejected == 1792);
    std::printf("B3 host TVD=0.0 primary=%d sibling=%d rejected=%d\n", primary, sibling, rejected);
}

int main(int argc, char** argv) {
    CHECK(unpack(1) == 0x1p-24f && unpack(0x5400) == 64.f);
    const auto model = fixture();
    check_model(model, true);
    exact_tree(model);
    if (argc == 2) {
        Adapter exported;
        CHECK(load(argv[1], exported));
        check_model(exported, false);
        exact_tree(exported);
    }
}
