#include "ds41_fast.h"
#include "ds41_config.h"
#include "ds41_kv_state.hpp"
#include "ds41_sampler.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"

#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

struct MockReq {
    ds41_req_params_t params{};
    std::vector<int32_t> prompt;
    int32_t generated = 0;
    int32_t prefill_done = 0;
    bool cancelled = false;
    ds41::CedKvStateMachine kv;
    ds41::SkeletonSamIndex sam;
};

struct ds41_engine_t {
    ds41_init_cfg_t cfg{};
    std::mutex mu;
    std::unordered_map<uint64_t, MockReq> reqs;
    ds41_metrics_t metrics{};
};

extern "C" {

ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine) {
    if (!cfg || !out_engine) return DS41_ERR_INVALID_ARG;
    if (cfg->abi_version != DS41_ABI_VERSION) return DS41_ERR_ABI_MISMATCH;
    if (cfg->max_slots == 0 || cfg->max_slots > static_cast<uint32_t>(ds41::kMaxSlots)) {
        return DS41_ERR_INVALID_ARG;
    }
    auto* eng = new ds41_engine_t();
    eng->cfg = *cfg;
    *out_engine = eng;
    return DS41_OK;
}

void ds41_engine_destroy(ds41_engine_t* engine) {
    delete engine;
}

ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info) {
    if (!engine || !out_info) return DS41_ERR_INVALID_ARG;
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = DS41_ABI_VERSION;
    out_info->capabilities = DS41_CAP_LOSSLESS_0ULP | DS41_CAP_REUSE_EXACT |
                             DS41_CAP_DSPARK_NATIVE | DS41_CAP_SKELETON_SAM |
                             DS41_CAP_CONF_ROW_ALLOC | DS41_CAP_SHORT_PF_INTERLV |
                             DS41_CAP_ENGRAM_DRAFT_PF | DS41_CAP_VISION_PACK_1214;
    out_info->startup_digest = 0xD541121400000001ULL;
    out_info->max_model_len = engine->cfg.max_model_len ? engine->cfg.max_model_len : ds41::kMaxCtx;
    out_info->kv_pool_tokens = engine->cfg.kv_pool_tokens ? engine->cfg.kv_pool_tokens : 2097152u;
    out_info->max_slots = engine->cfg.max_slots;
    out_info->prefill_shared_replicated = engine->cfg.enable_prefill_repl ? 1u : 0u;
    std::snprintf(out_info->engine_name, sizeof(out_info->engine_name), "ds41-fast-mock-v1");
    return DS41_OK;
}

ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
) {
    if (!engine || !params || (!prompt_tokens && prompt_len > 0)) return DS41_ERR_INVALID_ARG;
    const char* sample_err = nullptr;
    if (!ds41::validate_tp4_sampling_contract(params->temperature, params->top_p, params->top_k, &sample_err)) {
        return DS41_ERR_INVALID_ARG;
    }
    if (params->max_tokens <= 0) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    if (engine->reqs.size() >= engine->cfg.max_slots) return DS41_ERR_ADMISSION;
    if (engine->reqs.count(params->request_id)) return DS41_ERR_INVALID_ARG;

    MockReq r;
    r.params = *params;
    if (r.params.top_k < 0) r.params.top_k = 0;
    r.prompt.assign(prompt_tokens, prompt_tokens + prompt_len);
    r.sam.append_tokens(prompt_tokens, prompt_len);
    engine->reqs.emplace(params->request_id, std::move(r));
    engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
    return DS41_OK;
}

ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    auto it = engine->reqs.find(request_id);
    if (it == engine->reqs.end()) return DS41_ERR_NOT_FOUND;
    it->second.cancelled = true;
    return DS41_OK;
}

ds41_status_t ds41_engine_step(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
) {
    if (!engine || !out_tokens || !out_count) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(engine->mu);
    *out_count = 0;
    if (engine->reqs.empty()) return DS41_OK;

    // 1. Interleaved short-prefill pass
    std::vector<ds41::PrefillQueueItem> pf_q;
    for (const auto& [id, r] : engine->reqs) {
        if (!r.cancelled && r.prefill_done < static_cast<int32_t>(r.prompt.size())) {
            pf_q.push_back({id, static_cast<int32_t>(r.prompt.size()) - r.prefill_done,
                            static_cast<int32_t>(r.prompt.size())});
        }
    }
    auto pf_plan = ds41::plan_interleaved_prefill(pf_q, 2048);
    for (const auto& sl : pf_plan) {
        auto& r = engine->reqs.at(sl.request_id);
        for (int32_t i = 0; i < sl.chunk_tokens; ++i) {
            int32_t tok = r.prompt[r.prefill_done++];
            r.kv.append_token(tok, static_cast<uint64_t>(tok) * 2654435761ULL);
        }
        engine->metrics.prefix_cache_misses++;
    }

    // 2. Confidence-scored row auction across decode-ready requests
    std::vector<ds41::ActiveStreamBid> bids;
    int32_t slot = 0;
    for (const auto& [id, r] : engine->reqs) {
        if (r.cancelled) continue;
        if (r.prefill_done < static_cast<int32_t>(r.prompt.size())) continue;
        bids.push_back({id, slot++, 0.78f, 6, std::max(1, r.params.max_tokens - r.generated)});
    }
    auto allocs = ds41::allocate_rows_confidence_auction(bids, ds41::kMaxDecodeRowsV1);

    // 3. Emit cancelled completions first (rank-invariant ascending id)
    std::vector<uint64_t> finished_ids;
    for (const auto& [id, r] : engine->reqs) {
        if (r.cancelled && *out_count < max_out_tokens) {
            out_tokens[(*out_count)++] = {id, ds41::kEosTokenId, 1, 3, 0, 0};
            finished_ids.push_back(id);
        }
    }

    // 4. Deterministic FP64 Philox4x32 mock decode tokens
    static constexpr int32_t kMockVocab = 256;
    float logits[kMockVocab];
    for (const auto& al : allocs) {
        if (*out_count >= max_out_tokens) break;
        auto& r = engine->reqs.at(al.request_id);
        uint64_t pos = static_cast<uint64_t>(r.kv.committed_len());
        for (int i = 0; i < kMockVocab; ++i) {
            logits[i] = -2.0f + ((i == ((static_cast<int>(pos) % 90) + 32)) ? 6.0f : 0.0f);
        }
        ds41::SampleParams sp{r.params.seed, r.params.temperature, r.params.top_p, r.params.top_k};
        int32_t tok = ds41::sample_token_exact(logits, kMockVocab, pos, sp);
        r.kv.append_token(tok, static_cast<uint64_t>(tok) * 11400714819323198485ULL);
        r.sam.append_tokens(&tok, 1);
        r.generated++;

        engine->metrics.emitted_tokens_total += 1;

        bool done = (r.generated >= r.params.max_tokens) || (tok == ds41::kEosTokenId);
        uint8_t reason = done ? ((tok == ds41::kEosTokenId) ? 1 : 2) : 0;
        out_tokens[(*out_count)++] = {al.request_id, tok, static_cast<uint8_t>(done ? 1 : 0), reason, 0, 0};
        if (done) finished_ids.push_back(al.request_id);
    }

    for (uint64_t id : finished_ids) engine->reqs.erase(id);
    engine->metrics.steps_total++;
    engine->metrics.active_slots = static_cast<uint32_t>(engine->reqs.size());
    uint32_t kv_sum = 0;
    for (const auto& [_, r] : engine->reqs) kv_sum += static_cast<uint32_t>(r.kv.committed_len());
    engine->metrics.kv_used_tokens = kv_sum;
    return DS41_OK;
}

ds41_status_t ds41_engine_health_generate(ds41_engine_t* engine, uint32_t /*timeout_ms*/) {
    if (!engine) return DS41_ERR_INVALID_ARG;
    ds41_req_params_t p{};
    p.request_id = 0xFFFFFFFF00000001ULL;
    p.max_tokens = 1;
    p.temperature = 0.0f;
    p.top_p = 1.0f;
    int32_t prompt[2] = {ds41::kBosTokenId, 42};
    if (ds41_engine_submit(engine, &p, prompt, 2) != DS41_OK) return DS41_ERR_ADMISSION;
    ds41_step_token_t out[4];
    size_t n = 0;
    for (int i = 0; i < 4; ++i) {
        ds41_status_t st = ds41_engine_step(engine, out, 4, &n);
        if (st != DS41_OK) return st;
        for (size_t k = 0; k < n; ++k) {
            if (out[k].request_id == p.request_id && out[k].is_finished) return DS41_OK;
        }
    }
    return DS41_ERR_INTERNAL;
}

ds41_status_t ds41_engine_metrics(const ds41_engine_t* engine, ds41_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return DS41_ERR_INVALID_ARG;
    *out_metrics = engine->metrics;
    return DS41_OK;
}

} // extern "C"
