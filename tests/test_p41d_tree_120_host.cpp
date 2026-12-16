#include "ds41_ytree_markov.hpp"
#include "ds41_res16_adapter.hpp"
#include <cstdio>
#include <fstream>
#include <random>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "41D line %d failed: %s\n", __LINE__, #x); std::exit(1); } } while (0)

#include "trc2_trace_fixture.hpp"

namespace {
using namespace ds41;
using namespace ds41::gumbel_top8;
using namespace ds41::ytree_p28a;
using Rate = top16_bayes::RenewalRate;
using Row = res16::TraceRecordHeaderV2;
using Cost = c1_dink::ProseCost;
constexpr auto prose = Cost::prices(1200);

void test_prices() {
    setenv("DS41_C1_TREE_MAX_FORKS", "4", 1);
    CHECK(env_c1_tree_max_forks() == 4 && MarkovTree::from_env().budget.forks == 4);
    unsetenv("DS41_C1_TREE_MAX_FORKS");
    const auto normal = parse_top8_switch_config_env();
    setenv("DS41_YTREE_FORK_CONT_OVERHEAD_MS", ".2", 1);
    CHECK(top8_switch_config_digest_u64(parse_top8_switch_config_env()) !=
          top8_switch_config_digest_u64(normal));
    unsetenv("DS41_YTREE_FORK_CONT_OVERHEAD_MS");
    setenv("DS41_C1_CONDITIONAL_TOP2", "1", 1);
    const auto top2 = parse_top8_switch_config_env();
    CHECK(top2.conditional_top2 && !top2.bayes_top16);
    unsetenv("DS41_C1_CONDITIONAL_TOP2");
    // Match engine call types, including the neural mask and legacy .84 price.
    double p[8]{.6, .5, .5}, q[8]{.15}, pc[]{.7, .9};
    int tokens[8]{1}, alt[8]{2};
    uint8_t neural[8]{1, 1, 1};
    auto prices = prose;
    prices.continuation_us = prices.fork_us;
    YTreeForkContConfig cfg{};
    const auto rate = Rate::from(3.f, 25000);
    auto trigger = [&](int k) {
        return check_ytree_cont_trigger(k, p, q, tokens, alt, 0.f, .84f, 8, cfg, neural,
                                        rate, prices.continuation_us);
    };
    CHECK(!trigger(2).should_run); // .15 < .12 * (1.20 + .08)
    CHECK(trigger(3).num_cont == 2); // .30 > .12 * (2*1.20 + .08)
    neural[2] = 0;
    CHECK(!trigger(3).should_run);
    neural[2] = 1;
    cfg.cont_overhead_ms = .2f;
    CHECK(!trigger(3).should_run);
    cfg.fork_cont_row_ms = .84f;
    cfg.fork_cont_row_ms_explicit = true;
    CHECK(trigger(2).should_run);
    alt[0] = tokens[0];
    CHECK(!trigger(3).should_run);
    alt[0] = 2;

    C1BayesRenewalTreeController ctrl;
    ctrl.configure_priors(23.5f, 2.01f, .84f);
    CHECK(ctrl.markov.row_us == 1200 && ctrl.markov.setup_us == 80);
    ctrl.hurdle = rate;
    auto final_plan = [&](int n) {
        return ctrl.plan_ytree(3, p, q, nullptr, 0, n, pc, nullptr, 2, 8, 1, .84f, .84f, &prices);
    };
    const auto rejected = final_plan(1);
    CHECK(rejected.fork_len[0] == 1); // .15*.7=.105, below .144
    CHECK(rejected.expected_ms == float(prose.step_us(rejected.K, rejected.F)+80)/1000);
    CHECK(final_plan(0).expected_ms == float(prose.step_us(rejected.K, rejected.F))/1000);
    q[0] = .35;
    const auto selected = final_plan(2);
    CHECK(selected.fork_len[0] == 3);
    CHECK(selected.expected_ms == float(prose.step_us(selected.K, selected.F, 2)+80)/1000);
    for (int i = 0; i < 50; ++i) ctrl.observe_step(7, 100+i, 4, 2);
    CHECK(final_plan(2).expected_ms == selected.expected_ms && final_plan(2).K == selected.K);

    MarkovTree tree;
    tree.available = 3;
    tree.prices = prices;
    tree.hurdle = rate;
    tree.primary[0] = .6f;
    tree.second[0] = .15f;
    CHECK(!tree.preflight(2, tokens, alt).should_run);
    CHECK(tree.preflight(3, tokens, alt).num_cont == 2);
    tree.config.enabled = false;
    CHECK(!tree.preflight(3, tokens, alt).should_run);
    tree.config.enabled = true;
    tree.budget = {4,4,3};
    CHECK(!tree.preflight(3, tokens, alt).should_run);
}

// Exhaust all sibling subsets for random small inputs. Dyadic probabilities
// make the oracle independent of FP addition order.
void test_geometry() {
    std::mt19937 rng(41);
    int wide = 0, y_wide = 0;
    for (int rep = 0; rep < 2000; ++rep) {
        MarkovTree t;
        t.available = 2 + rng()%4;
        t.budget = {1 + int(rng()%8), int(rng()%7), int(rng()%6)};
        t.prices = prose;
        if (rep%2) t.hurdle = Rate::from(88.36f, 1000000);
        const auto cap = t.budget.bounded(t.available);
        float reach[6]{1.f}, gain[10]{};
        for (int j = 0; j < t.available; ++j) {
            const int a = 1 + rng()%6, b = rng()%(9-a);
            t.primary[j] = a/8.f;
            t.second[j] = b/8.f;
            t.third[j] = (8-a-b)/8.f;
            reach[j+1] = reach[j]*t.primary[j];
            gain[2*j] = reach[j]*t.second[j];
            gain[2*j+1] = reach[j]*t.third[j];
        }
        const int d = rng()%(t.available-1);
        const int n = std::min(int(rng()%3), t.available-1-d);
        const auto plan = t.plan({d,n,{.75f,.5f}});
        CHECK(plan.K >= cap.min_k && plan.K <= t.available && plan.F <= cap.forks);
        int m = 1 + plan.K, used = 0;
        float actual = 1.f;
        for (int j = 1; j <= plan.K; ++j) actual += reach[j];
        for (int f = 0; f < plan.F; ++f) {
            const int j = plan.fork_depth[f], r = plan.fork_rank[f], len = plan.fork_len[f];
            CHECK(j >= 0 && j < plan.K && (r == 1 || r == 2));
            const int i = 2*j + r-1;
            CHECK(!(used & (1<<i)) && gain[i] > 0);
            used |= 1<<i;
            CHECK(len == 1 || (!f && j == d && r == 1 && len >= 2 && len <= n+1));
            actual += gain[i] * (len == 3 ? 2.125f : len == 2 ? 1.75f : 1.f);
            m += len;
        }
        CHECK(actual == plan.expected_emit && m == plan.total_m && m <= cap.rows);
        const int c = m - 1 - plan.K - plan.F;
        CHECK(plan.rate.cost_us == prose.step_us(plan.K,plan.F,c) + (n ? 80 : 0));
        wide += plan.F > 2;
        y_wide += plan.F > 2 && c;
        for (int k = cap.min_k; k <= t.available && k < cap.rows; ++k) {
            for (int mask = 0; mask < (1 << (2*k)); ++mask) {
                const int f = __builtin_popcount(unsigned(mask));
                if (f > cap.forks || 1+k+f > cap.rows) continue;
                float emit = 1.f;
                for (int j = 1; j <= k; ++j) emit += reach[j];
                for (int i = 0; i < 2*k; ++i) if (mask & (1<<i)) emit += gain[i];
                for (int l = 0; l <= n && 1+k+f+l <= cap.rows; ++l) {
                    if (l && !(mask & (1<<(2*d)))) continue;
                    const float extra = gain[2*d] * (l == 2 ? 1.125f : l == 1 ? .75f : 0.f);
                    const auto us = prose.step_us(k,f,l) + (n ? 80 : 0);
                    const auto candidate = Rate::from(emit + extra, us);
                    CHECK(!c1_dink::better_tree(candidate, plan.rate, t.hurdle));
                }
            }
        }
    }
    CHECK(wide && y_wide);
}

void test_switch() {
    using Mode = bverify::SpecVerifyMode;
    Top8SwitchConfig cfg{};
    cfg.conditional_top2 = true;
    CHECK(top8_switch_config_digest_u64(cfg) != top8_switch_config_digest_u64({}));
    const float z[]{2.f, 1.75f, 1.5f, 1.25f};
    const auto ranks = extract_tp4_top2_packet_cpu(z, 4, 4);
    const auto wide = extract_tp4_asym_lse_packet_cpu(z, 4, 4);
    int switched = 0, excluded = 0;
    for (uint64_t seed = 0; seed < 512; ++seed) {
        SampleParams sp{seed, 1.f, seed%2 ? .95f : 1.f, 0};
        const auto rule = cfg.select_for_top_p(sp.top_p);
        const auto diff = Philox4x32::gumbel_f64(seed, 77, 1) - Philox4x32::gumbel_f64(seed, 77, 0);
        const int expected = diff > rule.a*.25 + rule.b;
        const auto a = pick_top8(ranks.rank, 4, seed, 77, sp, cfg);
        const auto b = pick_top16_lse(wide.rank, 4, seed, 77, sp, cfg);
        CHECK(a.primary_id == expected && b.primary_id == expected && a.n_eligible == 1);
        CHECK(b.fork_alt_id != b.primary_id && b.fork2_alt_id != b.fork_alt_id);
        switched += expected;
        excluded += pick_top8(ranks.rank, 4, seed, 77, sp).primary_id > 1;
        for (auto mode : {Mode::Block, Mode::Token}) {
            CHECK(pick_top8(ranks.rank, 4, seed, 77, sp, cfg, mode).primary_id == 0);
            CHECK(!pick_top16_lse(wide.rank, 4, seed, 77, sp, cfg, mode).is_gumbel_posterior);
        }
        sp.temperature = 0.f;
        CHECK(pick_top16_lse(wide.rank, 4, seed, 77, sp, cfg).primary_id == 0);
    }
    CHECK(switched && excluded);
}

// For fixed seed and absolute position, sample_token_exact(prefix) is a
// function. The first unequal primary emits its target correction. A fork
// may continue only if its root equals that correction, and likewise at each
// Y edge. By induction the next sampled prefix always equals target-only,
// including after a truncated commit. Hence for every stream event A the
// indicators agree seed by seed, and sup_A |P_tree(A)-P_target(A)| = 0.
void test_parity() {
    using namespace dspark_diet_p20a;
    constexpr int vocab = 8, length = 128;
    ShortlistCandI8 rows[vocab]{};
    float embedding[vocab][kShortlistMaxDim]{};
    for (int i = 0; i < vocab; ++i) {
        rows[i].tok_id = i;
        rows[i].base_logit = .125f * i;
        rows[i].mk_scale = .25f;
        embedding[i][i] = 1.f;
        for (int j = 0; j < vocab; ++j) rows[i].mk_w[j] = (3*i+5*j)%9 - 4;
    }
    // A ninth candidate must contribute to residual mass after eviction.
    ShortlistCandI8 flat[9]{};
    for (int i = 0; i < 9; ++i) flat[i].tok_id = 8-i;
    const auto evicted = pick_markov8(flat, 9, embedding[0], 1, 1, gt8_neg_inf(), 0, {}, {});
    CHECK(evicted.n_cands == 8 && evicted.primary_id == 0 && std::abs(evicted.pi_tail-1./9) < 1e-6);
    int histogram[2][vocab*vocab*vocab]{};
    int hits[4]{}, committed[4]{}, rejections = 0, count = 0, stops = 0;
    for (uint64_t seed = 0; seed < 128; ++seed) {
        const SampleParams sp{seed, 1.f, seed%3 ? 1.f : .95f, seed%5 ? 0 : 5};
        Top8SwitchConfig cfg{};
        cfg.conditional_top2 = seed%2;
        auto draft = [&](int prev, int pos) {
            const auto pick = pick_markov8(rows, vocab, embedding[prev], 1, 1, gt8_neg_inf(), pos, sp, cfg);
            float z[vocab];
            for (int j = 0; j < vocab; ++j) z[j] = rows[j].base_logit + .25f*rows[j].mk_w[prev];
            const auto pkt = extract_tp4_asym_lse_packet_cpu(z, vocab, 1);
            const auto ref = pick_top16_lse(pkt.rank, 1, seed, pos, sp, cfg);
            CHECK(pick.primary_id == ref.primary_id && pick.fork_alt_id == ref.fork_alt_id);
            return pick;
        };
        auto append = [](uint32_t h, int tok) { return (h ^ (tok+1u))*16777619u; };
        auto sample = [&](uint32_t h, int pos) {
            float z[vocab];
            for (int j = 0; j < vocab; ++j) z[j] = .25f*((h >> (3*j)) & 7);
            return sample_token_exact(z, vocab, pos, sp);
        };
        const int eos = seed%8 ? -1 : 7;
        uint32_t state = 1234;
        int ref[length], size = 0;
        while (size < length) {
            const int tok = sample(state, size);
            ref[size++] = tok;
            state = append(state, tok);
            if (tok == eos) break;
        }
        // Solo and a co-batched schedule constrained to one available fork.
        for (int maxf : {4,1}) {
            state = 1234;
            int pos = 0, prev = 1, window = 0, ref_window = 0;
            while (pos < size) {
                MarkovTree tree;
                tree.available = 3;
                tree.budget = {8,maxf,2};
                tree.prices = prose;
                tree.hurdle = Rate::from(88.36f, 1000000);
                tree.config.max_fork_len = 2 + (pos%2);
                int primary[3], second[3], third[3];
                for (int j = 0; j < 3; ++j) {
                    const auto pick = draft(j ? primary[j-1] : prev, pos+j);
                    primary[j] = pick.primary_id;
                    second[j] = pick.fork_alt_id;
                    third[j] = pick.fork2_alt_id;
                    // Stress width and Y recovery regardless of actual accuracy.
                    tree.primary[j] = j == 2 ? 0.f : .5f;
                    tree.second[j] = j == 2 ? 0.f : .3f;
                    tree.third[j] = j == 2 ? 0.f : .2f;
                }
                const auto trigger = tree.preflight(3, primary, second);
                CHECK(trigger.should_run && trigger.fork_depth == 0);
                int cont[2]{};
                for (int j = 0; j < trigger.num_cont; ++j)
                    cont[j] = draft(j ? cont[j-1] : trigger.alt_tok, pos+j+1).primary_id;
                const auto plan = tree.plan({0,trigger.num_cont,{.95f,.95f}});
                int sampled[8], starts[4]{}, alt[4]{};
                uint32_t prefix[4]{state};
                for (int j = 0; j <= plan.K; ++j) {
                    sampled[j] = sample(prefix[j], pos+j);
                    if (j < plan.K) prefix[j+1] = append(prefix[j], primary[j]);
                }
                int m = 1 + plan.K;
                for (int f = 0; f < plan.F; ++f) {
                    const int d = plan.fork_depth[f];
                    starts[f] = m;
                    alt[f] = plan.fork_rank[f] == 1 ? second[d] : third[d];
                    auto h = prefix[d];
                    for (int j = 0; j < plan.fork_len[f]; ++j) {
                        h = append(h, j ? cont[j-1] : alt[f]);
                        CHECK(m < 8);
                        sampled[m++] = sample(h, pos+d+1+j);
                    }
                }
                CHECK(m == plan.total_m);
                const auto out = verify_ytree_step_from_sampled(sampled, m, pos, plan.K,
                    primary, plan.F, plan.fork_depth, alt, plan.fork_len, starts, cont, length-pos, eos);
                CHECK(out.emitted_count > 0 && out.final_kv_len == pos+out.emitted_count);
                CHECK(out.final_kv_len <= size && out.final_tap_row >= 0 && out.final_tap_row < m);
                CHECK(out.hit_stop == (out.final_kv_len == size));
                stops += out.hit_stop;
                if (out.took_sibling) {
                    const int f = out.hit_fork_idx;
                    ++hits[f];
                    ++committed[out.win_fork_kv_len];
                    rejections += out.win_fork_kv_len < plan.fork_len[f] && !out.hit_stop;
                    CHECK(out.final_tap_row == starts[f]+out.win_fork_kv_len-1);
                } else CHECK(out.final_tap_row == out.emitted_count-1);
                for (int j = 0; j < out.emitted_count; ++j) {
                    prev = out.emitted_tokens[j];
                    CHECK(prev == ref[pos]);
                    state = append(state, prev);
                    window = (window*8 + prev)%512;
                    ref_window = (ref_window*8 + ref[pos])%512;
                    ++histogram[0][window];
                    ++histogram[1][ref_window];
                    ++pos;
                    ++count;
                }
            }
        }
    }
    int l1 = 0;
    for (int j = 0; j < 512; ++j) l1 += std::abs(histogram[0][j] - histogram[1][j]);
    CHECK(l1 == 0 && stops == 256 && rejections && committed[2] && committed[3]);
    for (int h : hits) CHECK(h > 0);
    std::printf("41D host parity tokens=%d mismatches=0 empirical_trigram_TVD=%.1f "
                "fork_hits=%d/%d/%d/%d Y_reject=%d\n", count, .5*l1/count,
                hits[0], hits[1], hits[2], hits[3], rejections);
}

// A changed primary invalidates every subsequent draft context. Never use a
// target to choose the supported prefix, and never label a Y continuation.
struct Replay {
    MarkovTree tree{};
    int primary[7]{}, second[7]{}, third[7]{}, target[7]{};
    bool changed = false;
    int steps = 0, depth0_hits = 0, accepted = 0, catches = 0, wide = 0;
    int prim_rows = 0, forks = 0, calls = 0;
    int legacy_triggers = 0, corrected_triggers = 0;
    int emit() const { return steps + accepted + catches; }
    int64_t us = 0;

    void push(const Row& r, const Top16PickResult& pick) {
        if (changed) return;
        const int d = tree.available++;
        CHECK(d == r.depth_j && d < 5);
        primary[d] = pick.primary_id;
        second[d] = pick.fork_alt_id;
        third[d] = pick.fork2_alt_id;
        tree.primary[d] = pick.pi_primary;
        tree.second[d] = pick.pi_alt;
        tree.third[d] = pick.pi_alt2;
        target[d] = r.target_tok;
        changed = primary[d] != r.draft_tok;
    }

    void finish(int maxf, Rate rate = {}) {
        if (!tree.available) return;
        tree.budget.forks = maxf;
        tree.prices = prose;
        tree.hurdle = rate;
        auto plan = tree.plan();
        // Compare with the pre-existing fixed-price controller on identical
        // inputs. No generated Y rows enter either throughput estimate.
        if (maxf == 2) {
            double p[7]{}, q[7]{}, r[7]{};
            std::copy_n(tree.primary, tree.available, p);
            std::copy_n(tree.second, tree.available, q);
            std::copy_n(tree.third, tree.available, r);
            C1BayesRenewalTreeController ctrl;
            ctrl.joint.enabled = false;
            ctrl.hurdle = rate;
            const auto prior = ctrl.plan(tree.available, p, q, r, nullptr, 2, 8, 1, .84f, &prose);
            CHECK(prior.K == plan.K && prior.F == plan.F);
            if (!rate.cost_us) {
                // Both triggers see the same reconstructed neural rows,
                // discount and baseline. No alternate-prefix labels exist.
                uint8_t mask[7]{1,1,1,1,1,1,1};
                const auto base = Rate::from(prior.expected_emit, prose.step_us(prior.K, prior.F));
                const float legacy = tree.config.effective_cont_row_ms(Cost::fork_ms);
                const auto us_per_row = std::llround(1000.*legacy);
                legacy_triggers += check_ytree_cont_trigger(tree.available, p, q, primary, second,
                    0.f, legacy, 8, tree.config, static_cast<const uint8_t*>(mask), base, us_per_row).should_run;
                corrected_triggers += check_ytree_cont_trigger(tree.available, p, q, primary, second,
                    0.f, legacy, 8, tree.config, mask, base, us_per_row).should_run;
            }
            for (int i = 0; i < plan.F; ++i)
                CHECK(prior.fork_depth[i] == plan.fork_depth[i] && prior.fork_rank[i] == plan.fork_rank[i]);
        }
        calls += tree.preflight(tree.available, primary, second).should_run;
        ++steps;
        depth0_hits += primary[0] == target[0];
        prim_rows += plan.K;
        forks += plan.F;
        wide += plan.F > 2;
        us += plan.rate.cost_us;
        int d = 0;
        while (d < plan.K && primary[d] == target[d]) ++d;
        accepted += d;
        for (int f = 0; f < plan.F; ++f) {
            if (plan.fork_depth[f] == d &&
                (plan.fork_rank[f] == 1 ? second[d] : third[d]) == target[d]) {
                ++catches;
                break;
            }
        }
        tree.available = 0;
        changed = false;
    }

    void print(const char* label) const {
        std::printf("%s d0=%d K=%.4f F=%.4f wide=%d caught=%d preflight=%d "
                    "emit=%d modeled_ms=%.2f modeled_tok/ms=%.8f\n", label,
                    depth0_hits, double(prim_rows)/steps, double(forks)/steps, wide, catches,
                    calls, emit(), us/1000., 1000.*emit()/us);
    }
};

// Optional real capture. As in Pass 36C, reconstruct only visible asymmetric
// 12+2+1+1 candidates, leaving missing mass in the residual. Prices are the
// short-context prose priors, not observed wall times. No adapter or WPR.
void replay(const char* path, uint64_t seed_base) {
    Replay local[3], global[3], top2, goal;
    const auto anchor = Rate::from(88.36f, 1000000);
    Top8SwitchConfig cfg{};
    cfg.conditional_top2 = true;
    int episodes = 0;
    int wins = 0, ties = 0;
    int64_t prev_emit[2]{}, prev_us[2]{};
    auto end_episode = [&] {
        ++episodes;
        int64_t emit[2], us[2];
        const Replay* pair[] = {&local[0], &global[1]};
        for (int i = 0; i < 2; ++i) {
            emit[i] = pair[i]->emit() - prev_emit[i];
            us[i] = pair[i]->us - prev_us[i];
            prev_emit[i] = pair[i]->emit();
            prev_us[i] = pair[i]->us;
        }
        wins += emit[1]*us[0] > emit[0]*us[1];
        ties += emit[1]*us[0] == emit[0]*us[1];
    };
    auto finish = [&] {
        for (int i = 0; i < 3; ++i) {
            local[i].finish(2+i);
            global[i].finish(2+i, anchor);
        }
        top2.finish(4, anchor);
        goal.finish(4, Rate::from(120.f, 1000000));
    };
    test::read_trc2(path, seed_base, [&](const Row& r, auto pick, int) {
        const auto b = pick({});
        for (auto& trial : local) trial.push(r, b);
        for (auto& trial : global) trial.push(r, b);
        goal.push(r, b);
        top2.push(r, pick(cfg));
    }, finish, end_episode);
    std::printf("Bayes F<=2 potential Y calls legacy=%d corrected=%d full_preflight=%d\n",
                local[0].legacy_triggers, local[0].corrected_triggers, local[0].calls);
    local[0].print("Bayes F<=2");
    local[1].print("Bayes F<=3");
    local[2].print("Bayes F<=4");
    global[0].print("Bayes 88.36 F<=2");
    global[1].print("Bayes 88.36 F<=3");
    global[2].print("Bayes 88.36 F<=4");
    top2.print("Top2  88.36 F<=4");
    goal.print("Bayes 120   F<=4");
    const double ratio = double(global[1].emit())*local[0].us / (double(local[0].emit())*global[1].us);
    std::printf("88.36 F<=3 vs local F<=2: modeled change=%+.4f%% episodes W/T/L=%d/%d/%d "
                "break_even_extra_us/step=%.2f\n", 100.*(ratio-1.), wins, ties,
                episodes-wins-ties, (ratio-1.)*global[1].us/global[1].steps);
}

} // namespace

int main(int argc, char** argv) {
    unsetenv("DS41_C1_TREE_GLOBAL_TPS");
    unsetenv("DS41_YTREE_FORK_ROW_MS");
    unsetenv("DS41_YTREE_FORK_CONT_OVERHEAD_MS");
    test_prices();
    test_geometry();
    test_switch();
    test_parity();
    if (argc > 1) replay(argv[1], argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20261216);
}
