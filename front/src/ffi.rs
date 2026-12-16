//! Zero-dependency POSIX `dlopen` FFI bridge to `libds41_fast.{so,dylib}` (`ds41_fast.h` ABI v1).

use std::ffi::{c_char, c_void, CString};

pub const DS41_ABI_VERSION: u32 = 1;
pub const DS41_OK: i32 = 0;
pub const DS41_ERR_INVALID_ARG: i32 = -1;
pub const DS41_ERR_ADMISSION: i32 = -3;
pub const DS41_ERR_OOM_FLOOR: i32 = -5;
pub const DS41_ERR_INTERNAL: i32 = -6;

#[repr(C)]
pub struct Ds41InitCfg {
    pub abi_version: u32,
    pub rank: u32,
    pub world_size: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub reuse_exact: u8,
    pub enable_skeleton_sam: u8,
    pub enable_conf_alloc: u8,
    pub enable_prefill_repl: u8,
    pub pack_path: *const c_char,
    pub peers: *const c_char,
    pub verbs: *const c_char,
}

#[repr(C)]
pub struct Ds41EngineInfo {
    pub abi_version: u32,
    pub capabilities: u64,
    pub startup_digest: u64,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub prefill_shared_replicated: u32,
    pub engine_name: [c_char; 64],
}

#[repr(C)]
pub struct Ds41ReqParams {
    pub request_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: i32,
    pub reasoning_effort: i32,
    pub thinking_mode: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41StepToken {
    pub request_id: u64,
    pub token_id: i32,
    pub is_finished: u8,
    pub finish_reason: u8,
    pub from_sam: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41Metrics {
    pub steps_total: u64,
    pub draft_tokens_total: u64,
    pub accepted_tokens_total: u64,
    pub sam_accepted_total: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub active_slots: u32,
    pub kv_used_tokens: u32,
    pub emitted_tokens_total: u64,
    pub spec_slot_steps_total: u64,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

const RTLD_NOW: i32 = 2;

type FnCreate = unsafe extern "C" fn(*const Ds41InitCfg, *mut *mut c_void) -> i32;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnInfo = unsafe extern "C" fn(*const c_void, *mut Ds41EngineInfo) -> i32;
type FnSubmit = unsafe extern "C" fn(*mut c_void, *const Ds41ReqParams, *const i32, usize) -> i32;
type FnCancel = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type FnStep = unsafe extern "C" fn(*mut c_void, *mut Ds41StepToken, usize, *mut usize) -> i32;
type FnHealth = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type FnMetrics = unsafe extern "C" fn(*const c_void, *mut Ds41Metrics) -> i32;

#[derive(Clone, Debug)]
pub struct EngineLoadConfig {
    pub rank: u32,
    pub world_size: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub reuse_exact: bool,
    pub enable_skeleton_sam: bool,
    pub enable_conf_alloc: bool,
    pub enable_prefill_repl: bool,
    pub pack_path: Option<String>,
    pub peers: Option<String>,
    pub verbs: Option<String>,
}

impl Default for EngineLoadConfig {
    fn default() -> Self {
        Self {
            rank: 0,
            world_size: 4,
            max_model_len: 1_048_576,
            kv_pool_tokens: 2_097_152,
            max_slots: 64,
            min_free_ram_mib: 8192,
            reuse_exact: true,
            enable_skeleton_sam: true,
            enable_conf_alloc: true,
            enable_prefill_repl: true,
            pack_path: None,
            peers: None,
            verbs: None,
        }
    }
}

pub struct LoadedEngine {
    lib: *mut c_void,
    eng: *mut c_void,
    fn_destroy: FnDestroy,
    fn_info: FnInfo,
    fn_submit: FnSubmit,
    fn_cancel: FnCancel,
    fn_step: FnStep,
    #[allow(dead_code)]
    fn_health: FnHealth,
    fn_metrics: FnMetrics,
    // Keep CString buffers alive across the entire lifetime of `eng` since C/CUDA engines copy Ds41InitCfg by value.
    _pack_path: Option<CString>,
    _peers: Option<CString>,
    _verbs: Option<CString>,
}

unsafe impl Send for LoadedEngine {}
unsafe impl Sync for LoadedEngine {}

impl LoadedEngine {
    #[allow(dead_code)]
    pub fn load(lib_path: &str, max_slots: u32) -> Result<Self, String> {
        let cfg = EngineLoadConfig {
            max_slots,
            ..EngineLoadConfig::default()
        };
        Self::load_with_cfg(lib_path, &cfg)
    }

    pub fn load_with_cfg(lib_path: &str, load_cfg: &EngineLoadConfig) -> Result<Self, String> {
        let cpath = CString::new(lib_path).map_err(|e| format!("invalid --lib path: {e}"))?;
        let c_pack = match &load_cfg.pack_path {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --pack path: {e}"))?),
            _ => None,
        };
        let c_peers = match &load_cfg.peers {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --peers value: {e}"))?),
            _ => None,
        };
        let c_verbs = match &load_cfg.verbs {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --verbs value: {e}"))?),
            _ => None,
        };

        let lib = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            return Err(format!("dlopen failed for {lib_path}"));
        }
        // RAII guard ensures dlclose() even if any dlsym() fails early
        struct LibGuard(*mut c_void);
        impl Drop for LibGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { dlclose(self.0); }
                }
            }
        }
        let mut guard = LibGuard(lib);
        unsafe {
            let sym = |name: &str| -> Result<*mut c_void, String> {
                let cn = CString::new(name).unwrap();
                let p = dlsym(lib, cn.as_ptr());
                if p.is_null() {
                    Err(format!("missing symbol {name}"))
                } else {
                    Ok(p)
                }
            };
            let fn_create: FnCreate = std::mem::transmute(sym("ds41_engine_create")?);
            let fn_destroy: FnDestroy = std::mem::transmute(sym("ds41_engine_destroy")?);
            let fn_info: FnInfo = std::mem::transmute(sym("ds41_engine_info")?);
            let fn_submit: FnSubmit = std::mem::transmute(sym("ds41_engine_submit")?);
            let fn_cancel: FnCancel = std::mem::transmute(sym("ds41_engine_cancel")?);
            let fn_step: FnStep = std::mem::transmute(sym("ds41_engine_step")?);
            let fn_health: FnHealth = std::mem::transmute(sym("ds41_engine_health_generate")?);
            let fn_metrics: FnMetrics = std::mem::transmute(sym("ds41_engine_metrics")?);

            let cfg = Ds41InitCfg {
                abi_version: DS41_ABI_VERSION,
                rank: load_cfg.rank,
                world_size: load_cfg.world_size,
                max_model_len: load_cfg.max_model_len,
                kv_pool_tokens: load_cfg.kv_pool_tokens,
                max_slots: load_cfg.max_slots,
                min_free_ram_mib: load_cfg.min_free_ram_mib,
                reuse_exact: u8::from(load_cfg.reuse_exact),
                enable_skeleton_sam: u8::from(load_cfg.enable_skeleton_sam),
                enable_conf_alloc: u8::from(load_cfg.enable_conf_alloc),
                enable_prefill_repl: u8::from(load_cfg.enable_prefill_repl),
                pack_path: c_pack.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                peers: c_peers.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                verbs: c_verbs.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            };
            let mut eng: *mut c_void = std::ptr::null_mut();
            let rc = fn_create(&cfg, &mut eng);
            if rc != DS41_OK || eng.is_null() {
                return Err(format!("ds41_engine_create failed: rc={rc}"));
            }
            // Fail-closed ABI version check
            let mut info: Ds41EngineInfo = std::mem::zeroed();
            let irc = fn_info(eng, &mut info);
            if irc != DS41_OK || info.abi_version != DS41_ABI_VERSION {
                fn_destroy(eng);
                return Err("ABI version mismatch".to_string());
            }
            guard.0 = std::ptr::null_mut(); // ownership transferred to LoadedEngine
            Ok(Self {
                lib,
                eng,
                fn_destroy,
                fn_info,
                fn_submit,
                fn_cancel,
                fn_step,
                fn_health,
                fn_metrics,
                _pack_path: c_pack,
                _peers: c_peers,
                _verbs: c_verbs,
            })
        }
    }

    pub fn info(&self) -> Ds41EngineInfo {
        unsafe {
            let mut info: Ds41EngineInfo = std::mem::zeroed();
            (self.fn_info)(self.eng, &mut info);
            info
        }
    }

    pub fn submit(&self, params: &Ds41ReqParams, prompt: &[i32]) -> i32 {
        unsafe { (self.fn_submit)(self.eng, params, prompt.as_ptr(), prompt.len()) }
    }

    pub fn cancel(&self, req_id: u64) -> i32 {
        unsafe { (self.fn_cancel)(self.eng, req_id) }
    }

    pub fn step(&self, out: &mut [Ds41StepToken]) -> Result<usize, i32> {
        let mut count: usize = 0;
        let rc = unsafe { (self.fn_step)(self.eng, out.as_mut_ptr(), out.len(), &mut count) };
        if rc == DS41_OK { Ok(count) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn health_generate(&self, timeout_ms: u32) -> i32 {
        unsafe { (self.fn_health)(self.eng, timeout_ms) }
    }

    pub fn metrics(&self) -> Ds41Metrics {
        unsafe {
            let mut m = Ds41Metrics::default();
            (self.fn_metrics)(self.eng, &mut m);
            m
        }
    }
}

impl Drop for LoadedEngine {
    fn drop(&mut self) {
        unsafe {
            (self.fn_destroy)(self.eng);
            dlclose(self.lib);
        }
    }
}
