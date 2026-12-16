// End-to-End Live GB10 Verification of production `build/libds41_fast.so` via dlopen
// + 64 KiB O_DIRECT PackVmmLoader speed test on real 1214 .ds41 pack!

#include "ds41_fast.h"
#include "ds41_vmm_loader.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

#define REQ_CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
        std::exit(1); \
    } \
} while (0)

int main(int argc, char** argv) {
    const char* so_path = (argc >= 2) ? argv[1] : "./build/libds41_fast.so";
    const char* pack_path = (argc >= 3) ? argv[2] : nullptr;

    if (pack_path) {
        ds41::pack::PackVmmLoader loader;
        bool ok = loader.load_file(pack_path, true);
        REQ_CHECK(ok, "PackVmmLoader::load_file failed");
        std::printf("[PASS] O_DIRECT PackVmmLoader (%s): %zu tensors, %.2f MB payload at %.2f GB/s!\n",
                    pack_path, loader.num_tensors(), loader.payload_bytes() / 1e6, loader.last_load_gb_s());
    }

    void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    auto fn_create  = reinterpret_cast<decltype(&ds41_engine_create)>(dlsym(h, "ds41_engine_create"));
    auto fn_destroy = reinterpret_cast<decltype(&ds41_engine_destroy)>(dlsym(h, "ds41_engine_destroy"));
    auto fn_info    = reinterpret_cast<decltype(&ds41_engine_info)>(dlsym(h, "ds41_engine_info"));
    auto fn_submit  = reinterpret_cast<decltype(&ds41_engine_submit)>(dlsym(h, "ds41_engine_submit"));
    auto fn_cancel  = reinterpret_cast<decltype(&ds41_engine_cancel)>(dlsym(h, "ds41_engine_cancel"));
    auto fn_step    = reinterpret_cast<decltype(&ds41_engine_step)>(dlsym(h, "ds41_engine_step"));
    auto fn_health  = reinterpret_cast<decltype(&ds41_engine_health_generate)>(dlsym(h, "ds41_engine_health_generate"));
    auto fn_metrics = reinterpret_cast<decltype(&ds41_engine_metrics)>(dlsym(h, "ds41_engine_metrics"));
    REQ_CHECK(fn_create && fn_destroy && fn_info && fn_submit && fn_cancel && fn_step && fn_health && fn_metrics,
              "dlsym failed for one or more C ABI symbols");

    ds41_init_cfg_t cfg{};
    cfg.abi_version = DS41_ABI_VERSION;
    cfg.rank = 0;
    cfg.world_size = 4;
    cfg.max_slots = 16;
    cfg.max_model_len = 1048576;
    cfg.kv_pool_tokens = 2097152;
    cfg.reuse_exact = 1;
    cfg.enable_skeleton_sam = 1;
    cfg.enable_conf_alloc = 1;
    cfg.enable_prefill_repl = 1;
    cfg.pack_path = pack_path;

    // Verify fail-closed behavior on missing pack_path (Astra P0-01)!
    {
        ds41_init_cfg_t bad_cfg = cfg;
        bad_cfg.pack_path = "/nonexistent/ds41_missing_rank0.ds41";
        ds41_engine_t* bad_eng = nullptr;
        REQ_CHECK(fn_create(&bad_cfg, &bad_eng) == DS41_ERR_INVALID_ARG,
                  "missing pack_path must fail closed with DS41_ERR_INVALID_ARG");
        REQ_CHECK(bad_eng == nullptr, "failed engine create must leave out_engine null");
    }

    ds41_engine_t* eng = nullptr;
    REQ_CHECK(fn_create(&cfg, &eng) == DS41_OK && eng != nullptr, "ds41_engine_create failed");

    ds41_engine_info_t info{};
    REQ_CHECK(fn_info(eng, &info) == DS41_OK, "ds41_engine_info failed");
    REQ_CHECK(info.abi_version == DS41_ABI_VERSION, "abi_version mismatch");
    REQ_CHECK((info.capabilities & DS41_CAP_LOSSLESS_0ULP) != 0, "DS41_CAP_LOSSLESS_0ULP missing");
    REQ_CHECK(std::strcmp(info.engine_name, "ds41-fast-sm121a-v0.5-bringup") == 0,
              "engine_name must match ds41-fast-sm121a-v0.5-bringup");

    // Live GB10 GPU health_generate (runs real sm_121a kernels!)
    REQ_CHECK(fn_health(eng, 5000) == DS41_OK, "initial health_generate failed");

    // Submit 2 concurrent requests, cancel req 2, run health_generate MID-FLIGHT (P0-06 zero lost tokens!),
    // and verify req 1 still receives all 4 tokens and req 2 still receives its cancel completion!
    ds41_req_params_t p1{101, 42, 1.0f, 1.0f, 0, 4, 75, 1};
    ds41_req_params_t p2{102, 99, 0.0f, 1.0f, 0, 8, 50, 0};
    int32_t pr1[4] = {0, 10, 20, 30}, pr2[3] = {0, 40, 50};
    REQ_CHECK(fn_submit(eng, &p1, pr1, 4) == DS41_OK, "submit req 101 failed");
    REQ_CHECK(fn_submit(eng, &p2, pr2, 3) == DS41_OK, "submit req 102 failed");
    REQ_CHECK(fn_cancel(eng, 102) == DS41_OK, "cancel req 102 failed");
    REQ_CHECK(fn_health(eng, 5000) == DS41_OK, "mid-flight health_generate failed");

    ds41_step_token_t toks[16];
    size_t n = 0;
    int r1_cnt = 0;
    bool r2_can = false;
    for (int i = 0; i < 10; ++i) {
        REQ_CHECK(fn_step(eng, toks, 16, &n) == DS41_OK, "ds41_engine_step failed");
        for (size_t k = 0; k < n; ++k) {
            if (toks[k].request_id == 101) r1_cnt++;
            if (toks[k].request_id == 102 && toks[k].finish_reason == 3) r2_can = true;
        }
        if (r1_cnt >= 4 && r2_can) break;
    }
    REQ_CHECK(r1_cnt == 4 && r2_can, "lost tokens or missing cancel completion after mid-flight health_generate");

    // Verify monotonic timeout_ms == 0 times out cleanly and erases probe request!
    REQ_CHECK(fn_health(eng, 0) == DS41_ERR_INTERNAL, "zero-ms health_generate must time out");
    ds41_metrics_t m{};
    REQ_CHECK(fn_metrics(eng, &m) == DS41_OK, "ds41_engine_metrics failed");
    REQ_CHECK(m.active_slots == 0, "probe request leaked in active_slots after timeout");

    std::printf("[PASS] Live GB10 dlopen('%s'): engine='%s', digest=0x%016llx, caps=0x%llx, steps=%llu, accepted=%llu, draft=%llu!\n",
                so_path, info.engine_name, (unsigned long long)info.startup_digest,
                (unsigned long long)info.capabilities,
                (unsigned long long)m.steps_total, (unsigned long long)m.accepted_tokens_total,
                (unsigned long long)m.draft_tokens_total);

    fn_destroy(eng);
    dlclose(h);
    return 0;
}
