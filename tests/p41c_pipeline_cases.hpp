#pragma once

#include "ds41_c1_gpu_pipeline.cuh"
#include <cassert>
#include <cstdio>
#include <random>

namespace p41c_test {
using namespace ds41;
using namespace ds41::c1_pipe;

struct Winner {
    double score;
    int32_t token_id, pad;
};

struct Case {
    Plan plan{};
    Winner winners[kMaxRows]{};
    Packet expected{};
    int blk;
    SampleParams sp;
    void check(const Packet& got, const Slab& s) const {
        const auto& p = plan;
        const auto& e = expected;
        assert(std::memcmp(&e, &got, sizeof(Packet)) == 0);
        const int valid = std::min(kSwaWindow, p.valid_window + e.emitted);
        const int start = valid == std::min(kSwaWindow, e.kv_len) ? 0 : (e.kv_len - valid) % kSwaWindow;
        const int token = e.tokens[e.emitted-1];
        assert(s.win_count[0] == valid && s.win_start[0] == start && s.slot_ids[0] == p.slot);
        assert(s.prev_toks[0] == token && s.dedup_ids[0] == token && s.dedup_ids[1] == kDsparkNoiseTokenId);
        assert(s.seeds[0] == sp.seed && s.spos[0] == uint64_t(e.kv_len));
        assert(!std::memcmp(s.temps, &sp.temperature, sizeof(float)));
        assert(!std::memcmp(s.top_ps, &sp.top_p, sizeof(float)));
        for (int i = 0; i < blk; ++i) {
            assert(s.draft_ids[i] == (i ? kDsparkNoiseTokenId : token));
            assert(s.draft_pos[i] == e.kv_len+i);
        }
        for (int i = 0; i < kTile; ++i) {
            assert(s.commit_rows[i] == (i < e.emitted ? e.tap_rows[i] : 0));
            assert(s.commit_pos[i] == (i < e.emitted ? p.base+i : 0));
            assert(s.commit_slots[i] == (i < e.emitted ? p.slot : -1));
        }
    }
};

// Generate target-only token streams first. Deliberately plant a known prefix,
// a mismatch or full acceptance, and sometimes an alternate with the right ID.
// The oracle never searches the candidate rows for a match.
template<class Run>
void trajectories(Run run) {
    setenv("DS41_C1_GPU_PIPELINE", "1", 1);
    std::mt19937_64 rng(41003);
    int steps = 0, hits[2]{}, eos = 0, capped = 0, full = 0, clipped = 0;
    for (int t = 0; t < 10000; ++t) {
        int base = 1 + rng()%50000, remaining = 1 + rng()%24;
        int valid = std::min({base, kSwaWindow, 1 + int(rng()%192)});
        const SampleParams sp{rng(), float(rng()%17)/8, float(rng()%17)/16, int(rng()%64)};
        int prev = 100;
        for (int turn = 0; turn < 5; ++turn) {
            Case c{};
            c.sp = sp;
            const int k = 1 + rng()%7, forks = rng()%3, n = k+1+forks;
            const int depth = k + int(rng()%(9-k));
            c.blk = std::max(5, depth);
            const int accept = rng()%(k+1);
            const int hit = accept < k && forks && rng()%2 ? int(rng()%forks) : -1;
            const int count = accept+1+(hit >= 0);
            int32_t target[kTile], slots[kMaxRows]{}, pos[kMaxRows], input[kMaxRows];
            for (int& token : target) token = 10 + rng()%120000;
            if (rng()%6 == 0) target[rng()%count] = kEosTokenId;
            for (int i = 0; i < n; ++i) {
                c.winners[i] = {double(rng()) * -0x1p-48, int32_t(121000+i), -1};
                if (i <= k) {
                    pos[i] = base+i;
                    input[i] = i == 0 ? prev : (i <= accept ? target[i-1] : 122000+i);
                    if (i <= accept) c.winners[i].token_id = target[i];
                } else {
                    const int f = i-k-1;
                    slots[i] = f+1;
                    const int d = f == hit || (hit >= 0 && rng()%2) ? accept : int(rng()%k);
                    pos[i] = base+d+1;
                    input[i] = f == hit ? target[accept] : 123000+i;
                    if (f == hit) c.winners[i].token_id = target[accept+1];
                }
            }
            assert(c.plan.build(flags(depth, remaining) | 1u, slots, input, pos, n, valid, sp));
            assert(c.plan.primary == k+1 && c.plan.rows == n && c.plan.draft_k == depth);
            Packet& e = c.expected;
            e.accepted_primary = accept;
            e.hit = hit;
            e.count = count;
            for (int j = 0; j < n; ++j) {
                e.winners[j] = c.winners[j].token_id;
                e.scores[j] = c.winners[j].score;
            }
            for (int j = 0; j < count; ++j) {
                e.tokens[j] = target[j];
                e.tap_rows[j] = j <= accept ? j : k+1+hit;
                if (!e.reason) {
                    ++e.emitted;
                    if (target[j] == kEosTokenId) e.reason = 1;
                    else if (e.emitted == remaining) e.reason = 2;
                }
            }
            e.kv_len = base + e.emitted;
            run(c, ++steps);
            full += accept == k;
            if (hit >= 0) {
                if (e.emitted == count) ++hits[hit];
                else ++clipped;
            }
            eos += e.reason == 1;
            capped += e.reason == 2;
            if (e.reason) break;
            remaining -= e.emitted;
            prev = target[e.emitted-1];
            valid = std::min(valid + e.emitted, kSwaWindow);
            base = e.kv_len;
        }
    }
    assert(full && hits[0] && hits[1] && eos && capped && clipped);
    std::printf("P41C: 10000 trajectories, %d steps, sibling commits %d/%d, clipped %d, EOS %d, limit %d\n",
                steps, hits[0], hits[1], clipped, eos, capped);
}
} // namespace p41c_test

namespace p41c_test {
// Compare complete byte images after every rollback. Keep independent
// data for every source, both fork slots, two SWA layers and wrapped positions.
struct KvImage {
    static constexpr int layers = 2, stride = 800, pages = 12;
    uint16_t ring[3*layers*kSwaWindow*kHeadDim], snap[layers*kv_layout::kMaxSpecSnapRing*kHeadDim];
    float ckv[9*kHeadDim], score[9*kHeadDim];
    float even[3*kv_layout::kMaxSpecEvenSlots*kHeadDim], gate[3*kv_layout::kMaxSpecEvenSlots*kHeadDim];
    int32_t pos[9], epos[3*kv_layout::kMaxSpecEvenSlots], table[pages*stride];
    uint8_t fp4[pages*64*kKvEntryBytes];
    longctx::PackedIndexPage packed[pages];
    uint16_t mla[pages*64*kHeadDim], index[pages*64*kIndexHeadDim];

    static KvView<uint16_t> view(KvImage* a, bool shadow) {
        return {a->ring, a->snap, layers, a->ckv, a->score, a->even, a->gate, a->pos, a->epos,
                a->table, stride, shadow ? a->mla : nullptr, shadow ? a->index : nullptr, a->fp4, a->packed};
    }
    void init() {
        std::mt19937 rand(41);
        auto* bytes = reinterpret_cast<unsigned char*>(this);
        for (size_t i = 0; i < sizeof(*this); ++i) bytes[i] = rand()%127;
        for (int i = 0; i < pages*stride; ++i) table[i] = i / stride;
    }
    void prepare(const Plan& p) {
        for (int src = 0; src < 3; ++src) {
            for (int j = 0; j < p.primary; ++j)
                if ((p.base+j)%2 == 0) epos[src*kv_layout::kMaxSpecEvenSlots+j/2] = p.base+j;
            for (int f = 0; f < p.rows-p.primary; ++f)
                pos[(1+f)*3+src] = p.base + p.depth[f] + 1;
        }
    }
    void reference(const Case& c, bool shadow) {
        const auto& p = c.plan;
        const auto& e = c.expected;
        const int fork = e.hit >= 0 && e.emitted == e.count ? e.hit+1 : 0;
        const int len = e.kv_len - int(fork != 0);
        if (len == p.base+p.primary) return;
        for (int layer = 0; layer < layers; ++layer) {
            for (int i = len-p.base; i < p.primary; ++i) {
                const int row = (layer*kSwaWindow + (p.base+i)%kSwaWindow)*kHeadDim;
                const auto* src = fork && p.base+i == len
                    ? ring + fork*layers*kSwaWindow*kHeadDim + row
                    : snap + (layer*kv_layout::kMaxSpecSnapRing+i)*kHeadDim;
                std::copy_n(src, kHeadDim, ring+row);
            }
        }
        for (int src = 0; src < 3; ++src) {
            pos[src] = -1;
            if (len%2) {
                const int i = src*kv_layout::kMaxSpecEvenSlots + (len-p.base-1)/2;
                std::copy_n(even+i*kHeadDim, kHeadDim, ckv+src*kHeadDim);
                std::copy_n(gate+i*kHeadDim, kHeadDim, score+src*kHeadDim);
                if (!fork) pos[src] = len-1;
            } else if (fork) {
                const int i = fork*3+src;
                std::copy_n(ckv+i*kHeadDim, kHeadDim, ckv+src*kHeadDim);
                std::copy_n(score+i*kHeadDim, kHeadDim, score+src*kHeadDim);
                pos[src] = len;
            }
        }
        if (!fork) return;
        for (int src = 0; src < kNumKvSources; ++src) {
            const int ratio = kKvCompressRatios[src];
            if (len/ratio == e.kv_len/ratio) continue;
            const int from = fork*kNumKvSources + src;
            const int off = (len/ratio)%64, a = from*64+off, b = src*64+off;
            std::copy_n(fp4+a*kKvEntryBytes, kKvEntryBytes, fp4+b*kKvEntryBytes);
            std::copy_n(packed[from].values[off], 64, packed[src].values[off]);
            std::copy_n(packed[from].scales[off], 4, packed[src].scales[off]);
            if (shadow) {
                std::copy_n(mla+a*kHeadDim, kHeadDim, mla+b*kHeadDim);
                std::copy_n(index+a*kIndexHeadDim, kIndexHeadDim, index+b*kIndexHeadDim);
            }
        }
    }
};
} // namespace p41c_test
