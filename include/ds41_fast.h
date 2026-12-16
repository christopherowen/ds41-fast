#ifndef DS41_FAST_H
#define DS41_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fail-closed ABI contract between Rust frontend (ds41-serve) and libds41_fast.{so,dylib}
#define DS41_ABI_VERSION 1u

// Capability bits negotiated at startup
#define DS41_CAP_LOSSLESS_0ULP     (1ULL << 0)
#define DS41_CAP_REUSE_EXACT       (1ULL << 1)
#define DS41_CAP_DSPARK_NATIVE     (1ULL << 2)
#define DS41_CAP_SKELETON_SAM      (1ULL << 3)
#define DS41_CAP_CONF_ROW_ALLOC    (1ULL << 4)
#define DS41_CAP_SHORT_PF_INTERLV  (1ULL << 5)
#define DS41_CAP_ENGRAM_DRAFT_PF   (1ULL << 6)
#define DS41_CAP_VISION_PACK_1214  (1ULL << 7)

typedef enum ds41_status_t {
    DS41_OK                = 0,
    DS41_ERR_INVALID_ARG   = -1,
    DS41_ERR_ABI_MISMATCH  = -2,
    DS41_ERR_ADMISSION     = -3,
    DS41_ERR_NOT_FOUND     = -4,
    DS41_ERR_OOM_FLOOR     = -5,
    DS41_ERR_INTERNAL      = -6
} ds41_status_t;

typedef struct ds41_engine_t ds41_engine_t;

typedef struct ds41_init_cfg_t {
    uint32_t abi_version;
    uint32_t rank;
    uint32_t world_size;          // must be 4 for TP4 (1 allowed in mock/unit mode)
    uint32_t max_model_len;       // up to 1,048,576
    uint32_t kv_pool_tokens;
    uint32_t max_slots;           // 1..64
    uint32_t min_free_ram_mib;    // hard floor (default 8192 MiB)
    uint8_t  reuse_exact;         // default 1 (lossless KV 2:1 boundary replay)
    uint8_t  enable_skeleton_sam; // default 1
    uint8_t  enable_conf_alloc;   // default 1
    uint8_t  enable_prefill_repl; // auto-gated by worst-rank MemAvailable
    const char* pack_path;        // rank{r}.ds41 (nullable in mock)
    const char* peers;            // comma-separated IPv4:port (nullable in mock)
    const char* verbs;            // ConnectX-7 device list (nullable in mock)
} ds41_init_cfg_t;

typedef struct ds41_engine_info_t {
    uint32_t abi_version;
    uint64_t capabilities;
    uint64_t startup_digest;
    uint32_t max_model_len;
    uint32_t kv_pool_tokens;
    uint32_t max_slots;
    uint32_t prefill_shared_replicated;
    char     engine_name[64];
} ds41_engine_info_t;

typedef struct ds41_req_params_t {
    uint64_t request_id;
    uint64_t seed;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  max_tokens;
    int32_t  reasoning_effort;    // 1..100
    uint8_t  thinking_mode;       // 1 = thinking, 0 = chat
} ds41_req_params_t;

typedef struct ds41_step_token_t {
    uint64_t request_id;
    int32_t  token_id;
    uint8_t  is_finished;
    uint8_t  finish_reason;       // 0=none, 1=eos, 2=length, 3=cancelled
    uint8_t  from_sam;            // 1 if drafted by Skeleton SAM
    uint8_t  reserved;
} ds41_step_token_t;

typedef struct ds41_metrics_t {
    uint64_t steps_total;
    uint64_t draft_tokens_total;
    uint64_t accepted_tokens_total;
    uint64_t sam_accepted_total;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
    uint32_t active_slots;
    uint32_t kv_used_tokens;
    uint64_t emitted_tokens_total;
    uint64_t spec_slot_steps_total;
} ds41_metrics_t;

// Engine lifecycle
ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine);
void          ds41_engine_destroy(ds41_engine_t* engine);
ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info);

// Request admission & execution (rank-invariant lockstep)
ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
);
ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id);

// Advances one lockstep engine iteration (may interleave short prefill + multi-slot verify)
ds41_status_t ds41_engine_step(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
);

// Liveness & telemetry
ds41_status_t ds41_engine_health_generate(ds41_engine_t* engine, uint32_t timeout_ms);
ds41_status_t ds41_engine_metrics(const ds41_engine_t* engine, ds41_metrics_t* out_metrics);

#ifdef __cplusplus
}
#endif

#endif // DS41_FAST_H
