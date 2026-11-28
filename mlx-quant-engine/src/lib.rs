//! Dynamically loadable MLX-QUANT engine (`libcoli_mlx_quant.dylib` / `.so`) for `colibri`.
//!
//! Exports a flat, versioned C ABI (`COLI_MLX_QUANT_ABI_VERSION = 1`) wrapping:
//! - `mlx-quant-core` (`Trit`, BITCOS, H-BitLinear AbsMean quantizer, integer oracles)
//! - `mlx-quant-asm` (AArch64 NEON / `FEAT_DotProd` `sdot`, x86_64 AVX2/AVX-512BW+VNNI)
//! - `mlx-quant-gpu` + resident Apple Metal single-command-buffer Transformer graph

#![allow(clippy::too_many_arguments)]

use core::ffi::{CStr, c_char, c_void};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use mlx_quant_core::ternary::{
    Trit, bitcos_pack_into, pack_mlx_ternary_row, quantize_weights_ternary_absmean_q16,
};

pub const COLI_MLX_QUANT_ABI_VERSION: u32 = 1;

const DEVICE_PREF_AUTO: i32 = 0;
const DEVICE_PREF_CPU: i32 = 1;
const DEVICE_PREF_GPU: i32 = 2;

const WEIGHT_MODE_TERNARY: i32 = 0;
const WEIGHT_MODE_COLIBRI_I2: i32 = 1;

#[cfg(has_colibri_metal)]
const COLIBRI_METALLIB_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/colibri_mlx_quant.metallib"));

#[cfg(has_colibri_metal)]
unsafe extern "C" {
    fn mq_res_init(
        metallib_bytes: *const u8,
        metallib_len: usize,
        device_name_buf: *mut c_char,
        name_cap: usize,
    ) -> i32;
    fn mq_res_shutdown();
    fn mq_res_weight_upload(
        w_packed: *const u8,
        w_bytes: usize,
        row_scales: *const f32,
        rows: u32,
        cols: u32,
        mode: i32,
    ) -> *mut c_void;
    fn mq_res_weight_free(handle: *mut c_void);
    fn mq_res_weight_gemv_i8(
        handle: *const c_void,
        x: *const i8,
        y_out: *mut i32,
        gpu_ns_out: *mut u64,
    ) -> i32;
    fn mq_res_weight_gemv_f32(
        handle: *const c_void,
        x: *const f32,
        y_out: *mut f32,
        gpu_ns_out: *mut u64,
    ) -> i32;
    fn mq_res_model_create(
        n_layers: u32,
        d_model: u32,
        ffn_dim: u32,
        n_heads: u32,
        n_kv_heads: u32,
        vocab_size: u32,
        max_seq: u32,
        mode: i32,
    ) -> *mut c_void;
    fn mq_res_model_destroy(handle: *mut c_void);
    fn mq_res_model_set_layer(
        handle: *mut c_void,
        layer: u32,
        wq: *const u8,
        sq: *const f32,
        wk: *const u8,
        sk: *const f32,
        wv: *const u8,
        sv: *const f32,
        wo: *const u8,
        so: *const f32,
        wgate: *const u8,
        sgate: *const f32,
        wup: *const u8,
        sup: *const f32,
        wdown: *const u8,
        sdown: *const f32,
        norm_attn: *const f32,
        norm_ffn: *const f32,
    ) -> i32;
    fn mq_res_model_set_lm_head(
        handle: *mut c_void,
        w_lm: *const u8,
        s_lm: *const f32,
        norm_final: *const f32,
    ) -> i32;
    fn mq_res_model_decode_step(
        handle: *mut c_void,
        x_in_f32: *const f32,
        pos: u32,
        logits_out_f32: *mut f32,
        gpu_ns_out: *mut u64,
    ) -> i32;
}

// ---------------------------------------------------------------------------
// Global Runtime State & Error Diagnostics
// ---------------------------------------------------------------------------

struct EngineState {
    initialized: bool,
    device_pref: i32,
    threads: usize,
    has_gpu: bool,
    gpu_name: String,
    last_error: Vec<u8>, // NUL-terminated
    resident_i2_cache: HashMap<(usize, usize, u32, u32), usize>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            initialized: false,
            device_pref: DEVICE_PREF_AUTO,
            threads: default_worker_count(),
            has_gpu: false,
            gpu_name: String::new(),
            last_error: b"\0".to_vec(),
            resident_i2_cache: HashMap::new(),
        }
    }
}

fn default_worker_count() -> usize {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let cap = 8usize;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let cap = 16usize;
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, cap))
        .unwrap_or(1)
}

static ENGINE: OnceLock<Mutex<EngineState>> = OnceLock::new();
static GPU_RUNTIME: OnceLock<Result<mlx_quant_gpu::MetalRuntime, String>> = OnceLock::new();

fn engine_mutex() -> &'static Mutex<EngineState> {
    ENGINE.get_or_init(|| Mutex::new(EngineState::default()))
}

fn set_last_error(msg: &str) {
    if let Ok(mut st) = engine_mutex().lock() {
        st.last_error.clear();
        for &b in msg.as_bytes() {
            if b != 0 {
                st.last_error.push(b);
            }
        }
        st.last_error.push(0);
    }
}

fn get_metal_runtime() -> Option<&'static mlx_quant_gpu::MetalRuntime> {
    let res = GPU_RUNTIME.get_or_init(|| {
        mlx_quant_gpu::MetalRuntime::new().map_err(|e| e.to_string())
    });
    res.as_ref().ok()
}

// ---------------------------------------------------------------------------
// Persistent Zero-Spawn Thread Pool for Multi-Core NEON sdot / AVX-512 GEMV
// ---------------------------------------------------------------------------

type JobFn = unsafe fn(usize, *const u8);

struct PoolShared {
    epoch: u64,
    active_workers: usize,
    remaining: usize,
    stop: bool,
    job_fn: Option<JobFn>,
    job_ctx: usize,
}

struct ThreadPool {
    shared: Arc<(Mutex<PoolShared>, Condvar, Condvar)>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
    n_workers: AtomicUsize,
}

impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let workers = n_threads.clamp(1, 64);
        let shared = Arc::new((
            Mutex::new(PoolShared {
                epoch: 0,
                active_workers: workers,
                remaining: 0,
                stop: false,
                job_fn: None,
                job_ctx: 0,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for tid in 1..workers {
            let pair = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("mq-worker-{tid}"))
                .spawn(move || {
                    let (lock, cv_start, cv_done) = &*pair;
                    let mut seen_epoch = 0u64;
                    loop {
                        let (job_fn, job_ctx, should_run) = {
                            let mut guard = lock.lock().unwrap();
                            while guard.epoch == seen_epoch && !guard.stop {
                                guard = cv_start.wait(guard).unwrap();
                            }
                            if guard.stop {
                                return;
                            }
                            seen_epoch = guard.epoch;
                            let run = tid < guard.active_workers;
                            (guard.job_fn, guard.job_ctx, run)
                        };
                        if should_run && let Some(f) = job_fn {
                            // SAFETY: `job_ctx` outlives the barrier wait below.
                            unsafe { f(tid, job_ctx as *const u8) };
                        }
                        let mut guard = lock.lock().unwrap();
                        if guard.remaining > 0 {
                            guard.remaining -= 1;
                            if guard.remaining == 0 {
                                cv_done.notify_one();
                            }
                        }
                    }
                })
                .expect("spawn mq worker thread");
            handles.push(h);
        }
        Self {
            shared,
            handles: Mutex::new(handles),
            n_workers: AtomicUsize::new(workers),
        }
    }

    fn parallel_for(&self, active: usize, f: JobFn, ctx: *const u8) {
        let max_w = self.n_workers.load(Ordering::Relaxed);
        let k = active.clamp(1, max_w);
        if k <= 1 {
            // SAFETY: Single-threaded fast path on caller thread.
            unsafe { f(0, ctx) };
            return;
        }
        let (lock, cv_start, cv_done) = &*self.shared;
        {
            let mut guard = lock.lock().unwrap();
            guard.active_workers = k;
            guard.remaining = max_w;
            guard.job_fn = Some(f);
            guard.job_ctx = ctx as usize;
            guard.epoch = guard.epoch.wrapping_add(1);
            cv_start.notify_all();
        }
        // SAFETY: Caller acts as worker 0 while `k <= max_w` workers execute disjoint slices.
        unsafe { f(0, ctx) };
        let mut guard = lock.lock().unwrap();
        if guard.remaining > 0 {
            guard.remaining -= 1;
        }
        while guard.remaining > 0 {
            guard = cv_done.wait(guard).unwrap();
        }
        guard.job_fn = None;
        guard.job_ctx = 0;
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        let (lock, cv_start, _) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.stop = true;
            cv_start.notify_all();
        }
        if let Ok(mut hs) = self.handles.lock() {
            for h in hs.drain(..) {
                let _ = h.join();
            }
        }
    }
}

static WORKER_POOL: OnceLock<ThreadPool> = OnceLock::new();
static RUNTIME_THREADS: AtomicUsize = AtomicUsize::new(8);

fn pool() -> &'static ThreadPool {
    WORKER_POOL.get_or_init(|| ThreadPool::new(default_worker_count()))
}

#[inline]
fn active_threads() -> usize {
    RUNTIME_THREADS.load(Ordering::Relaxed).clamp(1, default_worker_count())
}

// ---------------------------------------------------------------------------
// Fast AArch64 NEON / Scalar Kernels for Colibri fmt=3 & Scaled Ternary
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline]
fn colibri_i2_dot_64_neon_dotprod(packed: &[u8; 16], activations: &[i8; 64]) -> i32 {
    let out: i32;
    // SAFETY:
    // - `packed` is 16 readable bytes (`64` 2-bit codes `{0,1,2,3} -> {-2,-1,0,+1}`).
    // - `activations` is 64 readable bytes.
    // - Touches only caller-saved SIMD registers `v0..v7`, `v16..v17`, `v20..v21` (never `v8..v15`).
    unsafe {
        core::arch::asm!(
            "ld1 {{v0.16b}}, [{p}]",
            "ld4 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{a}]",
            "movi v20.16b, #3",
            "movi v21.16b, #2",
            "ushr v1.16b, v0.16b, #2",
            "ushr v2.16b, v0.16b, #4",
            "ushr v3.16b, v0.16b, #6",
            "and v0.16b, v0.16b, v20.16b",
            "and v1.16b, v1.16b, v20.16b",
            "and v2.16b, v2.16b, v20.16b",
            "sub v0.16b, v0.16b, v21.16b",
            "sub v1.16b, v1.16b, v21.16b",
            "sub v2.16b, v2.16b, v21.16b",
            "sub v3.16b, v3.16b, v21.16b",
            "movi v16.4s, #0",
            "movi v17.4s, #0",
            "sdot v16.4s, v0.16b, v4.16b",
            "sdot v17.4s, v1.16b, v5.16b",
            "sdot v16.4s, v2.16b, v6.16b",
            "sdot v17.4s, v3.16b, v7.16b",
            "add v16.4s, v16.4s, v17.4s",
            "addv s16, v16.4s",
            "umov {out:w}, v16.s[0]",
            p = in(reg) packed.as_ptr(),
            a = in(reg) activations.as_ptr(),
            out = lateout(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v16") _, out("v17") _, out("v20") _, out("v21") _,
            options(nostack, readonly, pure, preserves_flags)
        );
    }
    out
}

#[inline]
fn colibri_i2_dot_row_i8(row_w: &[u8], x: &[i8], cols: usize) -> i32 {
    let full_blocks = cols / 64;
    let tail_cols = cols - full_blocks * 64;
    let mut acc = 0i32;

    for blk in 0..full_blocks {
        let off = blk * 16;
        let coff = blk * 64;
        if off + 64 < row_w.len() {
            mlx_quant_asm::prefetch_l1(row_w[off + 64..].as_ptr());
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        {
            let w_blk: &[u8; 16] = (&row_w[off..off + 16]).try_into().unwrap();
            let x_blk: &[i8; 64] = (&x[coff..coff + 64]).try_into().unwrap();
            acc += colibri_i2_dot_64_neon_dotprod(w_blk, x_blk);
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
        {
            for k in 0..64 {
                let code = (row_w[off + (k >> 2)] >> ((k & 3) << 1)) & 3;
                acc += (code as i32 - 2) * (x[coff + k] as i32);
            }
        }
    }

    if tail_cols > 0 {
        let base_b = full_blocks * 16;
        let base_c = full_blocks * 64;
        for c in 0..tail_cols {
            let code = (row_w[base_b + (c >> 2)] >> ((c & 3) << 1)) & 3;
            acc += (code as i32 - 2) * (x[base_c + c] as i32);
        }
    }
    acc
}

#[inline]
fn quantize_f32_row_to_i8(x: &[f32], x_i8: &mut [i8]) -> f32 {
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        x_i8.fill(0);
        return 0.0;
    }
    let inv = 127.0f32 / amax;
    for (&v, dst) in x.iter().zip(x_i8.iter_mut()) {
        *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    amax / 127.0f32
}

struct ParallelGemvI8Ctx {
    w_packed: *const u8,
    x_i8: *const i8,
    y_i32: *mut i32,
    rows: usize,
    cols: usize,
    stride: usize,
    workers: usize,
}

unsafe fn worker_gemv_i8(tid: usize, ctx_ptr: *const u8) {
    // SAFETY: `ctx_ptr` points to live `ParallelGemvI8Ctx` across barrier lifetime.
    let ctx = unsafe { &*(ctx_ptr as *const ParallelGemvI8Ctx) };
    let chunk = ctx.rows.div_ceil(ctx.workers);
    let r0 = tid * chunk;
    if r0 >= ctx.rows {
        return;
    }
    let r1 = (r0 + chunk).min(ctx.rows);
    let sub_rows = r1 - r0;
    // SAFETY: Disjoint row slice `[r0..r1]` per `tid`.
    let w_slice = unsafe {
        core::slice::from_raw_parts(ctx.w_packed.add(r0 * ctx.stride), sub_rows * ctx.stride)
    };
    let x_slice = unsafe { core::slice::from_raw_parts(ctx.x_i8, ctx.cols) };
    let y_slice = unsafe { core::slice::from_raw_parts_mut(ctx.y_i32.add(r0), sub_rows) };
    mlx_quant_asm::ternary_2bit_gemv(w_slice, x_slice, y_slice, sub_rows, ctx.cols);
}

fn dispatch_ternary_gemv_i8_cpu(
    w_packed: &[u8],
    x_i8: &[i8],
    y_i32: &mut [i32],
    rows: usize,
    cols: usize,
) {
    if rows == 0 {
        return;
    }
    if cols == 0 {
        y_i32[..rows].fill(0);
        return;
    }
    let workers = active_threads();
    if workers <= 1 || rows * cols < 16_384 || rows < 16 {
        mlx_quant_asm::ternary_2bit_gemv(w_packed, x_i8, y_i32, rows, cols);
        return;
    }
    let ctx = ParallelGemvI8Ctx {
        w_packed: w_packed.as_ptr(),
        x_i8: x_i8.as_ptr(),
        y_i32: y_i32.as_mut_ptr(),
        rows,
        cols,
        stride: cols.div_ceil(4),
        workers,
    };
    pool().parallel_for(workers, worker_gemv_i8, (&raw const ctx).cast::<u8>());
}

struct ParallelGemvF32Ctx {
    w_packed: *const u8,
    scales: *const f32,
    x_i8: *const i8,
    x_scale: f32,
    y_f32: *mut f32,
    rows: usize,
    cols: usize,
    stride: usize,
    mode: i32,
    workers: usize,
}

unsafe fn worker_gemv_f32(tid: usize, ctx_ptr: *const u8) {
    // SAFETY: Disjoint row slice `[r0..r1]` per `tid`.
    let ctx = unsafe { &*(ctx_ptr as *const ParallelGemvF32Ctx) };
    let chunk = ctx.rows.div_ceil(ctx.workers);
    let r0 = tid * chunk;
    if r0 >= ctx.rows {
        return;
    }
    let r1 = (r0 + chunk).min(ctx.rows);
    let x_slice = unsafe { core::slice::from_raw_parts(ctx.x_i8, ctx.cols) };

    if ctx.mode == WEIGHT_MODE_TERNARY {
        let full_blocks = ctx.cols / 64;
        let tail_cols = ctx.cols - full_blocks * 64;
        for r in r0..r1 {
            let row_w = unsafe {
                core::slice::from_raw_parts(ctx.w_packed.add(r * ctx.stride), ctx.stride)
            };
            if r + 1 < r1 {
                mlx_quant_asm::prefetch_l1(unsafe { ctx.w_packed.add((r + 1) * ctx.stride) });
            }
            let mut acc = 0i32;
            for blk in 0..full_blocks {
                let off = blk * 16;
                let coff = blk * 64;
                if off + 64 < row_w.len() {
                    mlx_quant_asm::prefetch_l1(row_w[off + 64..].as_ptr());
                }
                let w_blk: &[u8; 16] = (&row_w[off..off + 16]).try_into().unwrap();
                let x_blk: &[i8; 64] = (&x_slice[coff..coff + 64]).try_into().unwrap();
                acc += mlx_quant_asm::ternary_2bit_dot_64(w_blk, x_blk);
            }
            if tail_cols > 0 {
                let base_b = full_blocks * 16;
                let base_c = full_blocks * 64;
                for c in 0..tail_cols {
                    let code = (row_w[base_b + (c >> 2)] >> ((c & 3) << 1)) & 3;
                    let wv = match code {
                        0 => -1i32,
                        2 => 1i32,
                        _ => 0i32,
                    };
                    acc += wv * (x_slice[base_c + c] as i32);
                }
            }
            let sc = if ctx.scales.is_null() {
                1.0f32
            } else {
                unsafe { *ctx.scales.add(r) }
            };
            unsafe {
                *ctx.y_f32.add(r) = (acc as f32) * sc * ctx.x_scale;
            }
        }
    } else {
        for r in r0..r1 {
            let row_w = unsafe {
                core::slice::from_raw_parts(ctx.w_packed.add(r * ctx.stride), ctx.stride)
            };
            if r + 1 < r1 {
                mlx_quant_asm::prefetch_l1(unsafe { ctx.w_packed.add((r + 1) * ctx.stride) });
            }
            let acc = colibri_i2_dot_row_i8(row_w, x_slice, ctx.cols);
            let sc = if ctx.scales.is_null() {
                1.0f32
            } else {
                unsafe { *ctx.scales.add(r) }
            };
            unsafe {
                *ctx.y_f32.add(r) = (acc as f32) * sc * ctx.x_scale;
            }
        }
    }
}

fn dispatch_scaled_gemv_cpu(
    w_packed: *const u8,
    scales: *const f32,
    x_i8: &[i8],
    x_scale: f32,
    y_f32: &mut [f32],
    rows: usize,
    cols: usize,
    mode: i32,
) {
    if rows == 0 {
        return;
    }
    if cols == 0 || x_scale == 0.0 {
        y_f32[..rows].fill(0.0);
        return;
    }
    let workers = active_threads();
    let use_w = if workers > 1 && rows >= 16 && rows * cols >= 16_384 {
        workers
    } else {
        1
    };
    let ctx = ParallelGemvF32Ctx {
        w_packed,
        scales,
        x_i8: x_i8.as_ptr(),
        x_scale,
        y_f32: y_f32.as_mut_ptr(),
        rows,
        cols,
        stride: cols.div_ceil(4),
        mode,
        workers: use_w,
    };
    pool().parallel_for(use_w, worker_gemv_f32, (&raw const ctx).cast::<u8>());
}

// ---------------------------------------------------------------------------
// Resident CPU + Metal Model Graph for End-to-End Transformer Decode
// ---------------------------------------------------------------------------

struct CpuLayerWeights {
    wq: Vec<u8>,
    sq: Vec<f32>,
    wk: Vec<u8>,
    sk: Vec<f32>,
    wv: Vec<u8>,
    sv: Vec<f32>,
    wo: Vec<u8>,
    so: Vec<f32>,
    wgate: Vec<u8>,
    sgate: Vec<f32>,
    wup: Vec<u8>,
    sup: Vec<f32>,
    wdown: Vec<u8>,
    sdown: Vec<f32>,
    norm_attn: Vec<f32>,
    norm_ffn: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

struct ResidentModel {
    n_layers: usize,
    d_model: usize,
    ffn_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    max_seq: usize,
    mode: i32,
    layers: Vec<Option<CpuLayerWeights>>,
    w_lm: Vec<u8>,
    s_lm: Vec<f32>,
    norm_final: Vec<f32>,
    // Pre-allocated CPU scratch buffers (zero allocation during decode step).
    buf_x: Vec<f32>,
    buf_xn: Vec<f32>,
    buf_xi8: Vec<i8>,
    buf_q: Vec<f32>,
    buf_k: Vec<f32>,
    buf_v: Vec<f32>,
    buf_attn: Vec<f32>,
    buf_proj: Vec<f32>,
    buf_gate: Vec<f32>,
    buf_up: Vec<f32>,
    buf_hi8: Vec<i8>,
    #[cfg(has_colibri_metal)]
    metal_handle: *mut c_void,
}

impl Drop for ResidentModel {
    fn drop(&mut self) {
        #[cfg(has_colibri_metal)]
        if !self.metal_handle.is_null() {
            // SAFETY: Allocated by `mq_res_model_create`.
            unsafe { mq_res_model_destroy(self.metal_handle) };
            self.metal_handle = core::ptr::null_mut();
        }
    }
}

#[inline]
fn cpu_rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *dst = xv * inv * wv;
    }
}

fn cpu_rope_apply(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for j in 0..half {
            let freq = 1.0f32 / 10000.0f32.powf((2 * j) as f32 / (head_dim as f32));
            let angle = (pos as f32) * freq;
            let (sn, cs) = angle.sin_cos();
            let v0 = vec[base + j];
            let v1 = vec[base + j + half];
            vec[base + j] = v0 * cs - v1 * sn;
            vec[base + j + half] = v0 * sn + v1 * cs;
        }
    }
}

fn cpu_gqa_attention(
    attn_out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
) {
    let kv_dim = n_kv_heads * head_dim;
    let kv_group = (n_heads / n_kv_heads).max(1);
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    for h in 0..n_heads {
        let hk = (h / kv_group).min(n_kv_heads - 1);
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);

        let mut m_i = -1e30f32;
        let mut l_i = 0.0f32;
        for t in 0..=pos {
            let off = t * kv_dim + hk * head_dim;
            let kt = &k_cache[off..off + head_dim];
            let vt = &v_cache[off..off + head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += qh[d] * kt[d];
            }
            let score = dot * inv_sqrt_d;
            let m_new = m_i.max(score);
            let alpha = (m_i - m_new).exp();
            let beta = (score - m_new).exp();
            l_i = l_i * alpha + beta;
            m_i = m_new;
            for d in 0..head_dim {
                oh[d] = oh[d] * alpha + beta * vt[d];
            }
        }
        let inv_l = if l_i > 0.0 { 1.0f32 / l_i } else { 0.0f32 };
        for v in oh.iter_mut() {
            *v *= inv_l;
        }
    }
}

fn cpu_model_decode_step(m: &mut ResidentModel, x_in: &[f32], pos: usize, logits_out: &mut [f32]) {
    let p = pos.min(m.max_seq - 1);
    let d = m.d_model;
    let kv_dim = m.n_kv_heads * m.head_dim;
    let f = m.ffn_dim;
    m.buf_x.copy_from_slice(x_in);

    for l in 0..m.n_layers {
        let Some(ly) = m.layers[l].as_mut() else {
            continue;
        };
        cpu_rmsnorm(&mut m.buf_xn, &m.buf_x, &ly.norm_attn, 1e-6);
        let x_scale = quantize_f32_row_to_i8(&m.buf_xn, &mut m.buf_xi8);
        dispatch_scaled_gemv_cpu(ly.wq.as_ptr(), ly.sq.as_ptr(), &m.buf_xi8, x_scale, &mut m.buf_q, d, d, m.mode);
        dispatch_scaled_gemv_cpu(ly.wk.as_ptr(), ly.sk.as_ptr(), &m.buf_xi8, x_scale, &mut m.buf_k, kv_dim, d, m.mode);
        dispatch_scaled_gemv_cpu(ly.wv.as_ptr(), ly.sv.as_ptr(), &m.buf_xi8, x_scale, &mut m.buf_v, kv_dim, d, m.mode);

        cpu_rope_apply(&mut m.buf_q, m.n_heads, m.head_dim, p);
        cpu_rope_apply(&mut m.buf_k, m.n_kv_heads, m.head_dim, p);
        let coff = p * kv_dim;
        ly.k_cache[coff..coff + kv_dim].copy_from_slice(&m.buf_k);
        ly.v_cache[coff..coff + kv_dim].copy_from_slice(&m.buf_v);

        cpu_gqa_attention(
            &mut m.buf_attn,
            &m.buf_q,
            &ly.k_cache,
            &ly.v_cache,
            m.n_heads,
            m.n_kv_heads,
            m.head_dim,
            p,
        );

        let a_scale = quantize_f32_row_to_i8(&m.buf_attn, &mut m.buf_xi8);
        dispatch_scaled_gemv_cpu(ly.wo.as_ptr(), ly.so.as_ptr(), &m.buf_xi8, a_scale, &mut m.buf_proj, d, d, m.mode);
        for i in 0..d {
            m.buf_x[i] += m.buf_proj[i];
        }

        cpu_rmsnorm(&mut m.buf_xn, &m.buf_x, &ly.norm_ffn, 1e-6);
        let fx_scale = quantize_f32_row_to_i8(&m.buf_xn, &mut m.buf_xi8);
        dispatch_scaled_gemv_cpu(ly.wgate.as_ptr(), ly.sgate.as_ptr(), &m.buf_xi8, fx_scale, &mut m.buf_gate, f, d, m.mode);
        dispatch_scaled_gemv_cpu(ly.wup.as_ptr(), ly.sup.as_ptr(), &m.buf_xi8, fx_scale, &mut m.buf_up, f, d, m.mode);
        for i in 0..f {
            let g = m.buf_gate[i];
            let silu = g / (1.0f32 + (-g).exp());
            m.buf_gate[i] = silu * m.buf_up[i];
        }
        let h_scale = quantize_f32_row_to_i8(&m.buf_gate, &mut m.buf_hi8);
        dispatch_scaled_gemv_cpu(ly.wdown.as_ptr(), ly.sdown.as_ptr(), &m.buf_hi8, h_scale, &mut m.buf_proj, d, f, m.mode);
        for i in 0..d {
            m.buf_x[i] += m.buf_proj[i];
        }
    }

    if !m.w_lm.is_empty() && m.vocab_size > 0 && logits_out.len() >= m.vocab_size {
        cpu_rmsnorm(&mut m.buf_xn, &m.buf_x, &m.norm_final, 1e-6);
        let lx_scale = quantize_f32_row_to_i8(&m.buf_xn, &mut m.buf_xi8);
        dispatch_scaled_gemv_cpu(
            m.w_lm.as_ptr(),
            m.s_lm.as_ptr(),
            &m.buf_xi8,
            lx_scale,
            logits_out,
            m.vocab_size,
            d,
            m.mode,
        );
    }
}

// ---------------------------------------------------------------------------
// Exported C-ABI Functions
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn coli_mq_abi_version() -> u32 {
    COLI_MLX_QUANT_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn coli_mq_init(device_pref: i32, threads: i32) -> i32 {
    let want_threads = if threads > 0 {
        (threads as usize).clamp(1, default_worker_count())
    } else {
        default_worker_count()
    };
    RUNTIME_THREADS.store(want_threads, Ordering::Relaxed);
    let _ = pool();

    let mut gpu_ready = false;
    let mut gpu_name = String::from("cpu-only");

    if device_pref != DEVICE_PREF_CPU {
        let mut metal_ok = false;
        #[cfg(has_colibri_metal)]
        {
            let mut name_buf = [0u8; 256];
            // SAFETY: `COLIBRI_METALLIB_BYTES` is valid static slice, `name_buf` is writable.
            let rc = unsafe {
                mq_res_init(
                    COLIBRI_METALLIB_BYTES.as_ptr(),
                    COLIBRI_METALLIB_BYTES.len(),
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len(),
                )
            };
            if rc == 0 {
                metal_ok = true;
                let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
                gpu_name = core::str::from_utf8(&name_buf[..end])
                    .unwrap_or("Apple Metal")
                    .to_string();
            }
        }
        // Also initialize `mlx-quant-gpu::MetalRuntime` for BITCOS/Tequila kernels.
        if let Some(rt) = get_metal_runtime() && !metal_ok {
            gpu_name = rt.device_name().to_string();
            metal_ok = true;
        }
        gpu_ready = metal_ok;
    }

    if device_pref == DEVICE_PREF_GPU && !gpu_ready {
        set_last_error("GPU explicitly requested (device_pref=2) but no GPU device initialized");
        return -2;
    }

    if let Ok(mut st) = engine_mutex().lock() {
        st.initialized = true;
        st.device_pref = device_pref;
        st.threads = want_threads;
        st.has_gpu = gpu_ready && (device_pref != DEVICE_PREF_CPU);
        st.gpu_name = gpu_name;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn coli_mq_shutdown() {
    coli_mq_cache_clear();
    #[cfg(has_colibri_metal)]
    unsafe {
        mq_res_shutdown();
    }
    if let Ok(mut st) = engine_mutex().lock() {
        st.initialized = false;
        st.has_gpu = false;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn coli_mq_has_gpu() -> i32 {
    engine_mutex()
        .lock()
        .map(|st| i32::from(st.initialized && st.has_gpu))
        .unwrap_or(0)
}

/// Write a human-readable engine summary into `buf`.
///
/// # Safety
/// `buf` must be writable for at least `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_info(buf: *mut c_char, cap: usize) -> i32 {
    if buf.is_null() || cap == 0 {
        return -1;
    }
    let st = engine_mutex().lock().unwrap();
    let msg = format!(
        "mlx-quant-v3.0.0-alpha.1 abi={} isa={} threads={} gpu={}({})",
        COLI_MLX_QUANT_ABI_VERSION,
        mlx_quant_asm::active_isa_name(),
        active_threads(),
        i32::from(st.has_gpu),
        if st.has_gpu { st.gpu_name.as_str() } else { "none" },
    );
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    // SAFETY: Caller passed writable buffer `buf` of length `cap`.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
        *buf.add(n) = 0;
    }
    n as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn coli_mq_last_error() -> *const c_char {
    static EMPTY: &[u8] = b"\0";
    if let Ok(st) = engine_mutex().lock() {
        // Keep last_error pinned until mutated on next error; short C string copy.
        let s = CStr::from_bytes_until_nul(&st.last_error).map(|c| c.as_ptr());
        if let Ok(ptr) = s {
            return ptr;
        }
    }
    EMPTY.as_ptr().cast::<c_char>()
}

/// Quantize row-major `w_f32[rows, cols]` using BitNet b1.58 AbsMean (via `mlx-quant-core` Q15.16)
/// into MLX-QUANT 2-bit packed ternary `{0,1,2} -> {-1,0,+1}` (`cols.div_ceil(4)` bytes/row).
///
/// # Safety
/// `w_f32` must have `rows * cols` elements, `w_packed_out` `rows * cols.div_ceil(4)` bytes,
/// and `row_scales_out` `rows` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_quantize_f32_to_ternary_2bit(
    w_f32: *const f32,
    rows: u32,
    cols: u32,
    w_packed_out: *mut u8,
    row_scales_out: *mut f32,
) -> i32 {
    if rows == 0 || cols == 0 {
        return 0;
    }
    if w_f32.is_null() || w_packed_out.is_null() || row_scales_out.is_null() {
        return -1;
    }
    let r = rows as usize;
    let c = cols as usize;
    let stride = c.div_ceil(4);
    let w = unsafe { core::slice::from_raw_parts(w_f32, r * c) };
    let out = unsafe { core::slice::from_raw_parts_mut(w_packed_out, r * stride) };
    let scales = unsafe { core::slice::from_raw_parts_mut(row_scales_out, r) };

    let mut q16_row = vec![0i32; c];
    let mut trits_row = vec![Trit::Zero; c];

    for row_idx in 0..r {
        let src = &w[row_idx * c..(row_idx + 1) * c];
        for (dst, &fv) in q16_row.iter_mut().zip(src.iter()) {
            let scaled = (fv * 65536.0f32).clamp(-2_147_483_520.0f32, 2_147_483_520.0f32);
            *dst = scaled.round() as i32;
        }
        let gamma = quantize_weights_ternary_absmean_q16(&q16_row, &mut trits_row);
        scales[row_idx] = if gamma.q == 0 {
            0.0f32
        } else {
            (gamma.p as f32) / (gamma.q as f32)
        };
        pack_mlx_ternary_row(&trits_row, &mut out[row_idx * stride..(row_idx + 1) * stride]);
    }
    0
}

/// Quantize `x_f32[cols]` into symmetric `i8` plus scale factor `x_scale_out`.
///
/// # Safety
/// `x_f32` and `x_i8_out` must hold at least `cols` elements and `x_scale_out` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_quantize_x_f32_to_i8(
    x_f32: *const f32,
    cols: u32,
    x_i8_out: *mut i8,
    x_scale_out: *mut f32,
) -> i32 {
    if cols == 0 {
        if !x_scale_out.is_null() {
            unsafe { *x_scale_out = 0.0 };
        }
        return 0;
    }
    if x_f32.is_null() || x_i8_out.is_null() || x_scale_out.is_null() {
        return -1;
    }
    let c = cols as usize;
    let x = unsafe { core::slice::from_raw_parts(x_f32, c) };
    let out = unsafe { core::slice::from_raw_parts_mut(x_i8_out, c) };
    let sc = quantize_f32_row_to_i8(x, out);
    unsafe { *x_scale_out = sc };
    0
}

/// Re-pack 2-bit ternary weights into BITCOS presence bitmap and compact sign stream.
///
/// # Safety
/// All output buffers must be writable and sized for `rows` and `cols` (and `signs_cap` bytes).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_pack_bitcos(
    w_packed: *const u8,
    rows: u32,
    cols: u32,
    presence_out: *mut u8,
    signs_out: *mut u8,
    signs_cap: usize,
    row_sign_byte_offsets_out: *mut u32,
    signs_used_out: *mut usize,
) -> i32 {
    if rows == 0 || cols == 0 {
        if !signs_used_out.is_null() {
            unsafe { *signs_used_out = 0 };
        }
        return 0;
    }
    if w_packed.is_null()
        || presence_out.is_null()
        || signs_out.is_null()
        || row_sign_byte_offsets_out.is_null()
        || signs_used_out.is_null()
    {
        return -1;
    }
    let r = rows as usize;
    let c = cols as usize;
    let w_stride = c.div_ceil(4);
    let p_stride = c.div_ceil(8);
    let w = unsafe { core::slice::from_raw_parts(w_packed, r * w_stride) };
    let pres = unsafe { core::slice::from_raw_parts_mut(presence_out, r * p_stride) };
    let signs = unsafe { core::slice::from_raw_parts_mut(signs_out, signs_cap) };
    let offs = unsafe { core::slice::from_raw_parts_mut(row_sign_byte_offsets_out, r) };

    let mut trits = vec![Trit::Zero; c];
    let mut cursor = 0usize;
    for row in 0..r {
        offs[row] = cursor as u32;
        mlx_quant_core::ternary::unpack_mlx_ternary_row(
            &w[row * w_stride..(row + 1) * w_stride],
            c,
            &mut trits,
        );
        let need_max = trits.iter().filter(|t| !matches!(t, Trit::Zero)).count().div_ceil(8);
        if cursor + need_max > signs_cap {
            return -6;
        }
        let (_nnz, used) = bitcos_pack_into(
            &trits,
            &mut pres[row * p_stride..(row + 1) * p_stride],
            &mut signs[cursor..cursor + need_max],
        );
        cursor += used;
    }
    unsafe { *signs_used_out = cursor };
    0
}

/// Multi-threaded CPU AArch64 NEON `sdot` / x86_64 AVX-512 2-bit ternary GEMV over `i8` inputs.
///
/// # Safety
/// `w_packed`, `x_i8`, and `y_i32` must match `rows` and `cols` dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_ternary_2bit_gemv_cpu_i8(
    w_packed: *const u8,
    x_i8: *const i8,
    y_i32: *mut i32,
    rows: u32,
    cols: u32,
) -> i32 {
    if rows == 0 {
        return 0;
    }
    if y_i32.is_null() || (cols > 0 && (w_packed.is_null() || x_i8.is_null())) {
        return -1;
    }
    let r = rows as usize;
    let c = cols as usize;
    let w = if c == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(w_packed, r * c.div_ceil(4)) }
    };
    let x = if c == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(x_i8, c) }
    };
    let y = unsafe { core::slice::from_raw_parts_mut(y_i32, r) };
    dispatch_ternary_gemv_i8_cpu(w, x, y, r, c);
    0
}

/// Multi-threaded CPU 2-bit ternary GEMV with dynamic INT8 activation quantization and row scaling.
///
/// # Safety
/// Buffers must be valid for `rows` and `cols`; `row_scales` may be null for unit scale.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_ternary_2bit_gemv_cpu_f32(
    w_packed: *const u8,
    row_scales: *const f32,
    x_f32: *const f32,
    y_f32: *mut f32,
    rows: u32,
    cols: u32,
) -> i32 {
    if rows == 0 {
        return 0;
    }
    if y_f32.is_null() || (cols > 0 && (w_packed.is_null() || x_f32.is_null())) {
        return -1;
    }
    let r = rows as usize;
    let c = cols as usize;
    let x = if c == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(x_f32, c) }
    };
    let mut x_i8 = vec![0i8; c];
    let x_sc = quantize_f32_row_to_i8(x, &mut x_i8);
    let y = unsafe { core::slice::from_raw_parts_mut(y_f32, r) };
    dispatch_scaled_gemv_cpu(w_packed, row_scales, &x_i8, x_sc, y, r, c, WEIGHT_MODE_TERNARY);
    0
}

/// Multi-threaded CPU NEON `sdot` matmul for Colibri `fmt=3` (`{0,1,2,3} -> {-2,-1,0,+1}`).
///
/// # Safety
/// Buffers must match `s_rows`, `cols`, and `rows` dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_colibri_i2_matmul_cpu(
    y_f32: *mut f32,
    x_f32: *const f32,
    q2: *const u8,
    row_scales: *const f32,
    s_rows: u32,
    cols: u32,
    rows: u32,
) -> i32 {
    if rows == 0 || s_rows == 0 {
        return 0;
    }
    if y_f32.is_null() || (cols > 0 && (x_f32.is_null() || q2.is_null())) {
        return -1;
    }
    let s = s_rows as usize;
    let r = rows as usize;
    let c = cols as usize;
    let mut x_i8 = vec![0i8; c];
    for si in 0..s {
        let x_row = if c == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(x_f32.add(si * c), c) }
        };
        let y_row = unsafe { core::slice::from_raw_parts_mut(y_f32.add(si * r), r) };
        let x_sc = quantize_f32_row_to_i8(x_row, &mut x_i8);
        dispatch_scaled_gemv_cpu(q2, row_scales, &x_i8, x_sc, y_row, r, c, WEIGHT_MODE_COLIBRI_I2);
    }
    0
}

/// Execute CPU BITCOS sparse GEMV over `i8` inputs.
///
/// # Safety
/// Buffers must be valid for `rows`, `cols`, and row sign offsets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_bitcos_gemv_cpu_i8(
    presence: *const u8,
    signs: *const u8,
    row_sign_byte_offsets: *const u32,
    x_i8: *const i8,
    y_i32: *mut i32,
    rows: u32,
    cols: u32,
) -> i32 {
    if rows == 0 {
        return 0;
    }
    if y_i32.is_null()
        || row_sign_byte_offsets.is_null()
        || (cols > 0 && (presence.is_null() || signs.is_null() || x_i8.is_null()))
    {
        return -1;
    }
    let r = rows as usize;
    let c = cols as usize;
    let p_stride = c.div_ceil(8);
    let pres = unsafe { core::slice::from_raw_parts(presence, r * p_stride) };
    let offs = unsafe { core::slice::from_raw_parts(row_sign_byte_offsets, r) };
    let max_off = offs.iter().copied().max().unwrap_or(0) as usize;
    let signs_len = max_off + c.div_ceil(8);
    let signs_slice = unsafe { core::slice::from_raw_parts(signs, signs_len) };
    let x = unsafe { core::slice::from_raw_parts(x_i8, c) };
    let y = unsafe { core::slice::from_raw_parts_mut(y_i32, r) };
    mlx_quant_asm::bitcos_gemv(pres, signs_slice, offs, x, y, r, c);
    0
}

/// Execute Metal GPU BITCOS sparse GEMV over `i8` inputs via `mlx-quant-gpu`.
///
/// # Safety
/// Pointers must match the byte lengths and `rows`/`cols` bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_bitcos_gemv_gpu_i8(
    presence: *const u8,
    p_bytes: usize,
    signs: *const u8,
    s_bytes: usize,
    row_sign_byte_offsets: *const u32,
    x_i8: *const i8,
    y_i32: *mut i32,
    rows: u32,
    cols: u32,
    gpu_ns_out: *mut u64,
) -> i32 {
    let Some(rt) = get_metal_runtime() else {
        return -2;
    };
    if rows == 0 {
        if !gpu_ns_out.is_null() {
            unsafe { *gpu_ns_out = 0 };
        }
        return 0;
    }
    if y_i32.is_null() || row_sign_byte_offsets.is_null() {
        return -1;
    }
    let pres = if p_bytes == 0 || presence.is_null() {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(presence, p_bytes) }
    };
    let sgn = if s_bytes == 0 || signs.is_null() {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(signs, s_bytes) }
    };
    let offs = unsafe { core::slice::from_raw_parts(row_sign_byte_offsets, rows as usize) };
    let x = if cols == 0 || x_i8.is_null() {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(x_i8, cols as usize) }
    };
    let y = unsafe { core::slice::from_raw_parts_mut(y_i32, rows as usize) };
    match rt.bitcos_gemv(pres, sgn, offs, x, y, rows as usize, cols as usize) {
        Ok(ns) => {
            if !gpu_ns_out.is_null() {
                unsafe { *gpu_ns_out = ns };
            }
            0
        }
        Err(_) => -8,
    }
}

/// Run in-place 16-element NEON Walsh-Hadamard transform over `len` `i32` elements (`H-BitLinear`).
///
/// # Safety
/// `x_i32` must be writable for `len` elements and `len` must be a multiple of 16.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_hadamard_wht_16(x_i32: *mut i32, len: u32) -> i32 {
    if len == 0 {
        return 0;
    }
    if x_i32.is_null() || !len.is_multiple_of(16) {
        return -1;
    }
    let slice = unsafe { core::slice::from_raw_parts_mut(x_i32, len as usize) };
    let (chunks, _) = slice.as_chunks_mut::<16>();
    for blk in chunks {
        mlx_quant_asm::hadamard_wht_16(blk);
    }
    0
}

// ---------------------------------------------------------------------------
// Resident Weight Handle & Colibri Cached Intercept
// ---------------------------------------------------------------------------

/// Upload a packed 2-bit matrix into persistent GPU unified/device memory.
///
/// # Safety
/// `packed` must hold `packed_bytes` bytes; `row_scales` must be null or hold `rows` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_weight_upload(
    packed: *const u8,
    packed_bytes: usize,
    row_scales: *const f32,
    rows: u32,
    cols: u32,
    mode: i32,
) -> *mut c_void {
    #[cfg(has_colibri_metal)]
    {
        if coli_mq_has_gpu() != 0 {
            return unsafe { mq_res_weight_upload(packed, packed_bytes, row_scales, rows, cols, mode) };
        }
    }
    let _ = (packed, packed_bytes, row_scales, rows, cols, mode);
    core::ptr::null_mut()
}

/// Free a resident weight handle created by [`coli_mq_weight_upload`].
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `coli_mq_weight_upload`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_weight_free(handle: *mut c_void) {
    #[cfg(has_colibri_metal)]
    if !handle.is_null() {
        unsafe { mq_res_weight_free(handle) };
    }
    let _ = handle;
}

/// Dispatch resident GPU 2-bit ternary GEMV over `i8` inputs.
///
/// # Safety
/// `handle` must be valid; `x_i8`, `y_i32`, and optional `gpu_ns_out` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_weight_gemv_gpu_i8(
    handle: *const c_void,
    x_i8: *const i8,
    y_i32: *mut i32,
    gpu_ns_out: *mut u64,
) -> i32 {
    #[cfg(has_colibri_metal)]
    {
        unsafe { mq_res_weight_gemv_i8(handle, x_i8, y_i32, gpu_ns_out) }
    }
    #[cfg(not(has_colibri_metal))]
    {
        let _ = (handle, x_i8, y_i32, gpu_ns_out);
        -2
    }
}

/// Dispatch resident GPU 2-bit scaled float GEMV.
///
/// # Safety
/// `handle` must be valid; `x_f32`, `y_f32`, and optional `gpu_ns_out` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_weight_gemv_gpu_f32(
    handle: *const c_void,
    x_f32: *const f32,
    y_f32: *mut f32,
    gpu_ns_out: *mut u64,
) -> i32 {
    #[cfg(has_colibri_metal)]
    {
        unsafe { mq_res_weight_gemv_f32(handle, x_f32, y_f32, gpu_ns_out) }
    }
    #[cfg(not(has_colibri_metal))]
    {
        let _ = (handle, x_f32, y_f32, gpu_ns_out);
        -2
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn coli_mq_cache_clear() {
    #[cfg(has_colibri_metal)]
    {
        let handles: Vec<*mut c_void> = if let Ok(mut st) = engine_mutex().lock() {
            st.resident_i2_cache
                .drain()
                .map(|(_, ptr)| ptr as *mut c_void)
                .collect()
        } else {
            Vec::new()
        };
        for h in handles {
            unsafe { mq_res_weight_free(h) };
        }
    }
}

/// Auto-dispatch Colibri `fmt=3` matmul across resident Metal cache or multi-thread NEON `sdot`.
///
/// # Safety
/// Weight, scale, input, and output pointers must remain valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_colibri_i2_matmul_auto(
    y_f32: *mut f32,
    x_f32: *const f32,
    q2: *const u8,
    row_scales: *const f32,
    s_rows: u32,
    cols: u32,
    rows: u32,
) -> i32 {
    if rows == 0 || s_rows == 0 {
        return 0;
    }
    #[cfg(has_colibri_metal)]
    {
        let use_gpu = engine_mutex()
            .lock()
            .map(|st| st.initialized && st.has_gpu && st.device_pref != DEVICE_PREF_CPU)
            .unwrap_or(false);
        if use_gpu && (rows as usize * cols as usize) >= 4096 {
            let key = (q2 as usize, row_scales as usize, rows, cols);
            let mut handle = {
                let st = engine_mutex().lock().unwrap();
                st.resident_i2_cache.get(&key).copied().unwrap_or(0)
            };
            if handle == 0 {
                let stride = (cols as usize).div_ceil(4);
                let created = unsafe {
                    mq_res_weight_upload(
                        q2,
                        (rows as usize) * stride,
                        row_scales,
                        rows,
                        cols,
                        WEIGHT_MODE_COLIBRI_I2,
                    )
                };
                if !created.is_null() {
                    let mut st = engine_mutex().lock().unwrap();
                    use std::collections::hash_map::Entry;
                    match st.resident_i2_cache.entry(key) {
                        Entry::Occupied(e) => {
                            handle = *e.get();
                            drop(st);
                            unsafe { mq_res_weight_free(created) };
                        }
                        Entry::Vacant(v) => {
                            handle = created as usize;
                            v.insert(handle);
                        }
                    }
                }
            }
            if handle != 0 {
                let mut ok = true;
                for s in 0..(s_rows as usize) {
                    let rc = unsafe {
                        mq_res_weight_gemv_f32(
                            handle as *const c_void,
                            x_f32.add(s * cols as usize),
                            y_f32.add(s * rows as usize),
                            core::ptr::null_mut(),
                        )
                    };
                    if rc != 0 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return 0;
                }
            }
        }
    }
    unsafe { coli_mq_colibri_i2_matmul_cpu(y_f32, x_f32, q2, row_scales, s_rows, cols, rows) }
}

// ---------------------------------------------------------------------------
// Full Resident Transformer Decode Graph C-ABI
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn coli_mq_model_create(
    n_layers: u32,
    d_model: u32,
    ffn_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    vocab_size: u32,
    max_seq: u32,
    mode: i32,
) -> *mut c_void {
    if n_layers == 0 || d_model == 0 || n_heads == 0 || !d_model.is_multiple_of(n_heads) {
        return core::ptr::null_mut();
    }
    let head_dim = (d_model / n_heads) as usize;
    if n_kv_heads == 0 || n_kv_heads > n_heads || head_dim > 256 {
        return core::ptr::null_mut();
    }
    let max_s = (max_seq.max(1)) as usize;
    let d = d_model as usize;
    let f = ffn_dim as usize;
    let kv = (n_kv_heads as usize) * head_dim;
    let nl = n_layers as usize;

    #[cfg(has_colibri_metal)]
    let metal_handle = if coli_mq_has_gpu() != 0 {
        unsafe {
            mq_res_model_create(
                n_layers,
                d_model,
                ffn_dim,
                n_heads,
                n_kv_heads,
                vocab_size,
                max_s as u32,
                mode,
            )
        }
    } else {
        core::ptr::null_mut()
    };

    let mut layers = Vec::with_capacity(nl);
    layers.resize_with(nl, || None);

    let model = Box::new(ResidentModel {
        n_layers: nl,
        d_model: d,
        ffn_dim: f,
        n_heads: n_heads as usize,
        n_kv_heads: n_kv_heads as usize,
        head_dim,
        vocab_size: vocab_size as usize,
        max_seq: max_s,
        mode,
        layers,
        w_lm: Vec::new(),
        s_lm: Vec::new(),
        norm_final: vec![1.0f32; d],
        buf_x: vec![0.0f32; d],
        buf_xn: vec![0.0f32; d],
        buf_xi8: vec![0i8; d],
        buf_q: vec![0.0f32; d],
        buf_k: vec![0.0f32; kv],
        buf_v: vec![0.0f32; kv],
        buf_attn: vec![0.0f32; d],
        buf_proj: vec![0.0f32; d],
        buf_gate: vec![0.0f32; f],
        buf_up: vec![0.0f32; f],
        buf_hi8: vec![0i8; f],
        #[cfg(has_colibri_metal)]
        metal_handle,
    });
    Box::into_raw(model).cast::<c_void>()
}

/// Destroy a resident Transformer decode model created by [`coli_mq_model_create`].
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `coli_mq_model_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_model_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        // SAFETY: Allocated via `Box::into_raw` in `coli_mq_model_create`.
        drop(unsafe { Box::from_raw(handle.cast::<ResidentModel>()) });
    }
}

/// Upload layer projection weights and RMSNorm vectors into CPU and GPU resident storage.
///
/// # Safety
/// `handle` and every tensor buffer pointer must be valid and match the model geometry.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_model_set_layer_weights(
    handle: *mut c_void,
    layer: u32,
    wq: *const u8,
    sq: *const f32,
    wk: *const u8,
    sk: *const f32,
    wv: *const u8,
    sv: *const f32,
    wo: *const u8,
    so: *const f32,
    wgate: *const u8,
    sgate: *const f32,
    wup: *const u8,
    sup: *const f32,
    wdown: *const u8,
    sdown: *const f32,
    norm_attn: *const f32,
    norm_ffn: *const f32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let m = unsafe { &mut *handle.cast::<ResidentModel>() };
    let l = layer as usize;
    if l >= m.n_layers {
        return -1;
    }
    if wq.is_null()
        || sq.is_null()
        || wk.is_null()
        || sk.is_null()
        || wv.is_null()
        || sv.is_null()
        || wo.is_null()
        || so.is_null()
        || wgate.is_null()
        || sgate.is_null()
        || wup.is_null()
        || sup.is_null()
        || wdown.is_null()
        || sdown.is_null()
        || norm_attn.is_null()
        || norm_ffn.is_null()
    {
        return -1;
    }

    let d = m.d_model;
    let kv = m.n_kv_heads * m.head_dim;
    let f = m.ffn_dim;
    let rb_d = d.div_ceil(4);
    let rb_f = f.div_ceil(4);
    let kv_cache_len = m.max_seq * kv;

    let copy_u8 = |p: *const u8, n: usize| unsafe { core::slice::from_raw_parts(p, n).to_vec() };
    let copy_f32 = |p: *const f32, n: usize| unsafe { core::slice::from_raw_parts(p, n).to_vec() };

    m.layers[l] = Some(CpuLayerWeights {
        wq: copy_u8(wq, d * rb_d),
        sq: copy_f32(sq, d),
        wk: copy_u8(wk, kv * rb_d),
        sk: copy_f32(sk, kv),
        wv: copy_u8(wv, kv * rb_d),
        sv: copy_f32(sv, kv),
        wo: copy_u8(wo, d * rb_d),
        so: copy_f32(so, d),
        wgate: copy_u8(wgate, f * rb_d),
        sgate: copy_f32(sgate, f),
        wup: copy_u8(wup, f * rb_d),
        sup: copy_f32(sup, f),
        wdown: copy_u8(wdown, d * rb_f),
        sdown: copy_f32(sdown, d),
        norm_attn: copy_f32(norm_attn, d),
        norm_ffn: copy_f32(norm_ffn, d),
        k_cache: vec![0.0f32; kv_cache_len],
        v_cache: vec![0.0f32; kv_cache_len],
    });

    #[cfg(has_colibri_metal)]
    if !m.metal_handle.is_null() {
        let rc = unsafe {
            mq_res_model_set_layer(
                m.metal_handle,
                layer,
                wq, sq, wk, sk, wv, sv, wo, so, wgate, sgate, wup, sup, wdown, sdown,
                norm_attn, norm_ffn,
            )
        };
        if rc != 0 {
            return rc;
        }
    }
    0
}

/// Upload the final RMSNorm vector and LM head projection weights.
///
/// # Safety
/// `handle`, `norm_final`, and (when `vocab_size > 0`) `w_lm`/`s_lm` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_model_set_lm_head(
    handle: *mut c_void,
    w_lm: *const u8,
    s_lm: *const f32,
    norm_final: *const f32,
) -> i32 {
    if handle.is_null() || norm_final.is_null() {
        return -1;
    }
    let m = unsafe { &mut *handle.cast::<ResidentModel>() };
    m.norm_final = unsafe { core::slice::from_raw_parts(norm_final, m.d_model).to_vec() };
    if m.vocab_size > 0 {
        if w_lm.is_null() || s_lm.is_null() {
            return -1;
        }
        let rb_d = m.d_model.div_ceil(4);
        m.w_lm = unsafe { core::slice::from_raw_parts(w_lm, m.vocab_size * rb_d).to_vec() };
        m.s_lm = unsafe { core::slice::from_raw_parts(s_lm, m.vocab_size).to_vec() };
    }
    #[cfg(has_colibri_metal)]
    if !m.metal_handle.is_null() {
        let rc = unsafe { mq_res_model_set_lm_head(m.metal_handle, w_lm, s_lm, norm_final) };
        if rc != 0 {
            return rc;
        }
    }
    0
}

/// Execute one single-token Transformer decode step on CPU (`use_gpu=0`) or single-command-buffer Metal (`use_gpu=1`).
///
/// # Safety
/// `handle` and `x_in_f32` must be valid; `logits_out_f32` must have `vocab_size` floats if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn coli_mq_model_decode_step(
    handle: *mut c_void,
    x_in_f32: *const f32,
    pos: u32,
    logits_out_f32: *mut f32,
    use_gpu: i32,
    gpu_ns_out: *mut u64,
) -> i32 {
    if handle.is_null() || x_in_f32.is_null() {
        return -1;
    }
    let m = unsafe { &mut *handle.cast::<ResidentModel>() };

    if use_gpu != 0 {
        #[cfg(has_colibri_metal)]
        if !m.metal_handle.is_null() {
            return unsafe {
                mq_res_model_decode_step(
                    m.metal_handle,
                    x_in_f32,
                    pos,
                    logits_out_f32,
                    gpu_ns_out,
                )
            };
        }
        return -2;
    }

    let x_in = unsafe { core::slice::from_raw_parts(x_in_f32, m.d_model) };
    let logits = if m.vocab_size > 0 && !logits_out_f32.is_null() {
        unsafe { core::slice::from_raw_parts_mut(logits_out_f32, m.vocab_size) }
    } else {
        &mut []
    };
    cpu_model_decode_step(m, x_in, pos as usize, logits);
    if !gpu_ns_out.is_null() {
        unsafe { *gpu_ns_out = 0 };
    }
    0
}

// Keep `AtomicBool` in sync if callers toggle debug/status in tests.
static _RESERVED_INIT_FLAG: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_quant_core::ratio::splitmix64;
    use mlx_quant_core::ternary::ternary_2bit_gemv_scalar;

    #[test]
    fn resident_ternary_gemv_i8_cpu_and_metal_exact_parity() {
        assert_eq!(coli_mq_init(DEVICE_PREF_AUTO, 4), 0);
        let rows = 131usize;
        let cols = 259usize;
        let stride = cols.div_ceil(4);
        let mut w = vec![0u8; rows * stride];
        let mut x = vec![0i8; cols];
        let mut seed = 0x1337_BEEF_CAFE_7788u64;
        for b in &mut w {
            seed = splitmix64(seed);
            *b = (seed & 0xFF) as u8;
        }
        for xi in &mut x {
            seed = splitmix64(seed);
            *xi = ((seed >> 8) & 0xFF) as i8;
        }
        x[0] = i8::MIN;
        x[cols - 1] = i8::MAX;

        let mut y_ref = vec![0i32; rows];
        let mut y_cpu = vec![0i32; rows];
        ternary_2bit_gemv_scalar(&w, &x, &mut y_ref, rows, cols);
        let rc = unsafe {
            coli_mq_ternary_2bit_gemv_cpu_i8(
                w.as_ptr(),
                x.as_ptr(),
                y_cpu.as_mut_ptr(),
                rows as u32,
                cols as u32,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(y_cpu, y_ref, "CPU multi-thread NEON parity mismatch");

        if coli_mq_has_gpu() != 0 {
            let hw = unsafe {
                coli_mq_weight_upload(w.as_ptr(), w.len(), core::ptr::null(), rows as u32, cols as u32, 0)
            };
            assert!(!hw.is_null());
            let mut y_gpu = vec![0i32; rows];
            let mut ns = 0u64;
            let grc = unsafe {
                coli_mq_weight_gemv_gpu_i8(hw, x.as_ptr(), y_gpu.as_mut_ptr(), &mut ns)
            };
            assert_eq!(grc, 0);
            assert_eq!(y_gpu, y_ref, "Metal resident parity mismatch");
            unsafe { coli_mq_weight_free(hw) };
        }
    }

    #[test]
    fn resident_transformer_cpu_vs_metal_decode_step_parity() {
        assert_eq!(coli_mq_init(DEVICE_PREF_AUTO, 4), 0);
        if coli_mq_has_gpu() == 0 {
            return;
        }
        let n_layers = 2u32;
        let d = 128usize;
        let f = 256usize;
        let n_heads = 4u32;
        let n_kv = 2u32;
        let kv = (n_kv as usize) * (d / n_heads as usize);
        let vocab = 64usize;
        let rb_d = d.div_ceil(4);
        let rb_f = f.div_ceil(4);

        let m = coli_mq_model_create(n_layers, d as u32, f as u32, n_heads, n_kv, vocab as u32, 16, 0);
        assert!(!m.is_null());

        let mut seed = 0xDEAD_BEEF_1234_5678u64;
        let mut mk_w = |r: usize, bytes_per_row: usize| -> (Vec<u8>, Vec<f32>) {
            let mut w = vec![0u8; r * bytes_per_row];
            let mut s = vec![0.02f32; r];
            for b in &mut w {
                seed = splitmix64(seed);
                // Sample uniformly over {0, 1, 2} trits.
                let mut byte = 0u8;
                for slot in 0..4 {
                    seed = splitmix64(seed);
                    byte |= ((seed % 3) as u8) << (slot * 2);
                }
                *b = byte;
            }
            for sc in &mut s {
                seed = splitmix64(seed);
                *sc = 0.01f32 + ((seed & 0xFF) as f32) * 0.0002f32;
            }
            (w, s)
        };

        let norm = vec![1.0f32; d];
        for l in 0..n_layers {
            let (wq, sq) = mk_w(d, rb_d);
            let (wk, sk) = mk_w(kv, rb_d);
            let (wv, sv) = mk_w(kv, rb_d);
            let (wo, so) = mk_w(d, rb_d);
            let (wg, sg) = mk_w(f, rb_d);
            let (wu, su) = mk_w(f, rb_d);
            let (wd, sd) = mk_w(d, rb_f);
            let rc = unsafe {
                coli_mq_model_set_layer_weights(
                    m, l,
                    wq.as_ptr(), sq.as_ptr(),
                    wk.as_ptr(), sk.as_ptr(),
                    wv.as_ptr(), sv.as_ptr(),
                    wo.as_ptr(), so.as_ptr(),
                    wg.as_ptr(), sg.as_ptr(),
                    wu.as_ptr(), su.as_ptr(),
                    wd.as_ptr(), sd.as_ptr(),
                    norm.as_ptr(), norm.as_ptr(),
                )
            };
            assert_eq!(rc, 0);
        }
        let (wl, sl) = mk_w(vocab, rb_d);
        assert_eq!(
            unsafe { coli_mq_model_set_lm_head(m, wl.as_ptr(), sl.as_ptr(), norm.as_ptr()) },
            0
        );

        let x_in: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.37).sin()) * 0.5).collect();
        let mut logits_cpu = vec![0.0f32; vocab];
        let mut logits_gpu = vec![0.0f32; vocab];
        let mut ns = 0u64;
        assert_eq!(
            unsafe {
                coli_mq_model_decode_step(m, x_in.as_ptr(), 0, logits_cpu.as_mut_ptr(), 0, &mut ns)
            },
            0
        );
        assert_eq!(
            unsafe {
                coli_mq_model_decode_step(m, x_in.as_ptr(), 0, logits_gpu.as_mut_ptr(), 1, &mut ns)
            },
            0
        );

        // Compare relative cosine similarity (CPU uses INT8 quantized activations while Metal uses f32 activations).
        let dot: f32 = logits_cpu.iter().zip(logits_gpu.iter()).map(|(a, b)| a * b).sum();
        let n1: f32 = logits_cpu.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n2: f32 = logits_gpu.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = dot / (n1 * n2 + 1e-12);
        assert!(cos > 0.99, "expected high cosine similarity between CPU INT8 and Metal f32 transformer decode, got {cos}");

        unsafe { coli_mq_model_destroy(m) };
    }

    #[test]
    fn colibri_fmt3_cpu_and_metal_parity() {
        assert_eq!(coli_mq_init(DEVICE_PREF_AUTO, 4), 0);
        let rows = 128usize;
        let cols = 256usize;
        let stride = cols.div_ceil(4);
        let mut q2 = vec![0u8; rows * stride];
        let scales = vec![0.02f32; rows];
        let mut seed = 0x55AA_33CC_9911_7722u64;
        for b in &mut q2 {
            seed = splitmix64(seed);
            *b = (seed & 0xFF) as u8;
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.23).cos()) * 0.8).collect();
        let mut y_ref = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                let code = (q2[r * stride + (c >> 2)] >> ((c & 3) << 1)) & 3;
                acc += ((code as i32 - 2) as f32) * x[c];
            }
            y_ref[r] = acc * scales[r];
        }
        let mut y_auto = vec![0.0f32; rows];
        assert_eq!(
            unsafe {
                coli_mq_colibri_i2_matmul_auto(
                    y_auto.as_mut_ptr(),
                    x.as_ptr(),
                    q2.as_ptr(),
                    scales.as_ptr(),
                    1,
                    cols as u32,
                    rows as u32,
                )
            },
            0
        );
        let max_err = y_ref
            .iter()
            .zip(y_auto.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "colibri fmt=3 max_err={max_err}");
        coli_mq_cache_clear();
    }
}
