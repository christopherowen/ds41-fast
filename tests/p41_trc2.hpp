#pragma once
#include "ds41_res16_adapter_p19e.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include <fstream>

namespace ds41::test {

// Sequential T=1 TRC2 reader shared by the tree replays. The caller supplies
// CHECK, consumes the visible draft rows, and closes each step and episode.
template<class Push, class Finish, class EndEpisode>
void read_trc2(const char* path, uint64_t seed_base, Push push, Finish finish, EndEpisode end_episode) {
    using namespace gumbel_top8;
    using Row = res16::TraceRecordHeaderV2;
    std::ifstream in(path, std::ios::binary);
    res16::TraceFileHeaderV2 h{};
    CHECK(in.read(reinterpret_cast<char*>(&h), sizeof h));
    CHECK(!std::memcmp(h.magic, "DS41TRC2", 8) && h.version == 2 && h.world_size == 4 &&
          h.hidden_size == kHiddenSize && h.vocab_size == kVocabSize && h.topk == 32);
    int episodes = 0, rows = 0, reached = 0, matches = 0, greedy = 0, visible = 0;
    int depth = 0, k = 0, slot = -1, prev = -1;
    uint64_t step = 0;
    int64_t start = -1;
    bool live = false;
    int steps = 0;
    Row r{};
    while (in.peek() != EOF) {
        char hidden[2*kHiddenSize];
        CHECK(in.read(reinterpret_cast<char*>(&r), sizeof r) && in.read(hidden, sizeof hidden));
        CHECK(r.temperature == 1.f && r.k_actual > 0 && r.k_actual <= 8 && r.slot_id >= 0);
        if (!r.depth_j) {
            CHECK(depth >= std::min(k, 5));
            if (steps) finish();
            ++steps;
            if (start < 0 || r.seq_pos <= start) {
                if (episodes) end_episode();
                ++episodes;
            }
            start = r.seq_pos;
            step = r.step_id;
            k = r.k_actual;
            slot = r.slot_id;
            depth = 0;
            live = true;
            greedy += r.draft_top_ids[0] == r.target_tok;
        }
        CHECK(episodes && r.depth_j == depth && depth < k && r.k_actual == k &&
              r.seq_pos == start + depth && step == r.step_id && slot == r.slot_id &&
              (!depth || prev == r.prev_tok));
        prev = r.draft_tok;
        ++depth;
        ++rows;
        CHECK(r.target_tok >= 0 && r.target_tok < kVocabSize && std::isfinite(r.target_y_logit));
        const SampleParams sp{seed_base + episodes - 1, 1.f, 1.f, 0};
        auto noise = [&](int id) { return Philox4x32::gumbel_f64(sp.seed, r.seq_pos, id); };
        const double win = r.target_y_logit + noise(r.target_tok);
        int best_id = -1;
        double best = gt8_neg_inf();
        bool contains_winner = false;
        RankTop12LseCand ranks[4]{};
        int counts[4]{};
        double sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int t = r.target_top_ids[i];
            CHECK(t >= 0 && t < kVocabSize);
            const double score = r.target_top_logits[i] + noise(t);
            CHECK(score < win || (score == win && t >= r.target_tok));
            if (score > best || (score == best && t < best_id)) {
                best = score;
                best_id = t;
            }
            contains_winner |= t == r.target_tok;
            const int id = r.draft_top_ids[i];
            CHECK(id >= 0 && id < kVocabSize && std::isfinite(r.draft_top_logits[i]));
            const int rank = id / (kVocabSize/4);
            if (counts[rank] >= asym_rank_k_local(rank, 4)) continue;
            const int j = counts[rank]++;
            ranks[rank].id[j] = id;
            ranks[rank].v[j] = r.draft_top_logits[i];
            sum += std::exp(double(r.draft_top_logits[i]) - r.draft_lse);
        }
        // On this subset the winner can be recomputed without injecting
        // target_y_logit. Remaining rows supply a consistency bound only.
        if (contains_winner) {
            CHECK(best_id == r.target_tok && best == win);
            ++visible;
        }
        reached += live;
        live = live && r.draft_tok == r.target_tok;
        CHECK(r.accepted == int(live));
        matches += live;
        if (depth > 5) continue;
        CHECK(std::isfinite(r.draft_lse) && std::isfinite(r.conf_raw));
        ranks[0].res_lse = r.draft_lse + std::log(std::max(1e-7, 1.-sum));
        auto pick = [&](const Top8SwitchConfig& config) {
            return pick_top16_lse(ranks, 4, sp.seed, r.seq_pos, sp, config,
                bverify::SpecVerifyMode::Gumbel, r.conf_raw, r.depth_j);
        };
        push(r, pick, contains_winner ? best_id : -1);
    }
    CHECK(episodes > 0 && in.eof() && depth >= std::min(k, 5));
    finish();
    end_episode();
    std::printf("TRC2 episodes=%d steps=%d rows=%d reached=%d accepted=%d greedy_d0=%d "
                "visible_winners=%d winner_vs_top32_failures=0\n",
                episodes, steps, rows, reached, matches, greedy, visible);
}
} // namespace ds41::test
