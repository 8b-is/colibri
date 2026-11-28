/* Dynamic runtime loader (dlopen/dlsym / LoadLibraryExA) for libcoli_mlx_quant.
 *
 * Binds all COLI_MLX_QUANT_ABI_VERSION=1 symbols atomically or fails closed to
 * COLI_MQ_STATE_ABSENT / COLI_MQ_STATE_BAD_ABI without aborting the host binary.
 */
#include "backend_mlx_quant.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#define COLI_MQ_LIB_FILENAME "coli_mlx_quant.dll"
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#define COLI_MQ_LIB_FILENAME "libcoli_mlx_quant.dylib"
#else
#define COLI_MQ_LIB_FILENAME "libcoli_mlx_quant.so"
#endif
#endif

typedef uint32_t    (*fn_abi_version)(void);
typedef int         (*fn_init)(int32_t device_pref, int32_t threads);
typedef void        (*fn_shutdown)(void);
typedef int         (*fn_has_gpu)(void);
typedef int         (*fn_info)(char *buf, size_t cap);
typedef const char *(*fn_last_error)(void);
typedef int         (*fn_q_f32_tern)(const float *, uint32_t, uint32_t, uint8_t *, float *);
typedef int         (*fn_q_x_i8)(const float *, uint32_t, int8_t *, float *);
typedef int         (*fn_pack_bitcos)(const uint8_t *, uint32_t, uint32_t, uint8_t *, uint8_t *, size_t, uint32_t *, size_t *);
typedef int         (*fn_t2_cpu_i8)(const uint8_t *, const int8_t *, int32_t *, uint32_t, uint32_t);
typedef int         (*fn_t2_cpu_f32)(const uint8_t *, const float *, const float *, float *, uint32_t, uint32_t);
typedef int         (*fn_coli_i2_cpu)(float *, const float *, const uint8_t *, const float *, uint32_t, uint32_t, uint32_t);
typedef int         (*fn_coli_i2_auto)(float *, const float *, const uint8_t *, const float *, uint32_t, uint32_t, uint32_t);
typedef int         (*fn_bitcos_cpu_i8)(const uint8_t *, const uint8_t *, const uint32_t *, const int8_t *, int32_t *, uint32_t, uint32_t);
typedef int         (*fn_bitcos_gpu_i8)(const uint8_t *, size_t, const uint8_t *, size_t, const uint32_t *, const int8_t *, int32_t *, uint32_t, uint32_t, uint64_t *);
typedef int         (*fn_wht_16)(int32_t *, uint32_t);
typedef void       *(*fn_w_upload)(const uint8_t *, size_t, const float *, uint32_t, uint32_t, int32_t);
typedef void        (*fn_w_free)(void *);
typedef int         (*fn_w_gemv_i8)(const void *, const int8_t *, int32_t *, uint64_t *);
typedef int         (*fn_w_gemv_f32)(const void *, const float *, float *, uint64_t *);
typedef void        (*fn_cache_clear)(void);
typedef void       *(*fn_m_create)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int32_t);
typedef int         (*fn_m_set_layer)(void *, uint32_t, const uint8_t *, const float *, const uint8_t *, const float *, const uint8_t *, const float *, const uint8_t *, const float *, const uint8_t *, const float *, const uint8_t *, const float *, const uint8_t *, const float *, const float *, const float *);
typedef int         (*fn_m_set_lm)(void *, const uint8_t *, const float *, const float *);
typedef int         (*fn_m_step)(void *, const float *, uint32_t, float *, int32_t, uint64_t *);
typedef void        (*fn_m_destroy)(void *);

static struct {
    ColiMlxQuantState state;
#ifdef _WIN32
    HMODULE           lib;
#else
    void             *lib;
#endif
    char              loaded_path[1024];
    char              err_buf[512];

    fn_abi_version    abi_version;
    fn_init           init;
    fn_shutdown       shutdown;
    fn_has_gpu        has_gpu;
    fn_info           info;
    fn_last_error     last_error;
    fn_q_f32_tern     q_f32_tern;
    fn_q_x_i8         q_x_i8;
    fn_pack_bitcos    pack_bitcos;
    fn_t2_cpu_i8      t2_cpu_i8;
    fn_t2_cpu_f32     t2_cpu_f32;
    fn_coli_i2_cpu    coli_i2_cpu;
    fn_coli_i2_auto   coli_i2_auto;
    fn_bitcos_cpu_i8  bitcos_cpu_i8;
    fn_bitcos_gpu_i8  bitcos_gpu_i8;
    fn_wht_16         wht_16;
    fn_w_upload       w_upload;
    fn_w_free         w_free;
    fn_w_gemv_i8      w_gemv_i8;
    fn_w_gemv_f32     w_gemv_f32;
    fn_cache_clear    cache_clear;
    fn_m_create       m_create;
    fn_m_set_layer    m_set_layer;
    fn_m_set_lm       m_set_lm;
    fn_m_step         m_step;
    fn_m_destroy      m_destroy;
} g_mq;

static void mq_clear_syms(void) {
    g_mq.abi_version   = NULL;
    g_mq.init          = NULL;
    g_mq.shutdown      = NULL;
    g_mq.has_gpu       = NULL;
    g_mq.info          = NULL;
    g_mq.last_error    = NULL;
    g_mq.q_f32_tern    = NULL;
    g_mq.q_x_i8        = NULL;
    g_mq.pack_bitcos   = NULL;
    g_mq.t2_cpu_i8     = NULL;
    g_mq.t2_cpu_f32    = NULL;
    g_mq.coli_i2_cpu   = NULL;
    g_mq.coli_i2_auto  = NULL;
    g_mq.bitcos_cpu_i8 = NULL;
    g_mq.bitcos_gpu_i8 = NULL;
    g_mq.wht_16        = NULL;
    g_mq.w_upload      = NULL;
    g_mq.w_free        = NULL;
    g_mq.w_gemv_i8     = NULL;
    g_mq.w_gemv_f32    = NULL;
    g_mq.cache_clear   = NULL;
    g_mq.m_create      = NULL;
    g_mq.m_set_layer   = NULL;
    g_mq.m_set_lm      = NULL;
    g_mq.m_step        = NULL;
    g_mq.m_destroy     = NULL;
}

static void mq_set_err(const char *msg) {
    if (!msg) msg = "unknown error";
    snprintf(g_mq.err_buf, sizeof(g_mq.err_buf), "%s", msg);
}

static int mq_parse_device_pref(void) {
    const char *v = getenv("COLI_MLX_QUANT_DEVICE");
    if (!v || !v[0]) return COLI_MQ_DEV_AUTO;
    if (strcmp(v, "cpu") == 0 || strcmp(v, "CPU") == 0) return COLI_MQ_DEV_CPU;
    if (strcmp(v, "metal") == 0 || strcmp(v, "gpu") == 0 ||
        strcmp(v, "METAL") == 0 || strcmp(v, "GPU") == 0) {
        return COLI_MQ_DEV_METAL;
    }
    return COLI_MQ_DEV_AUTO;
}

static int mq_parse_threads(void) {
    const char *v = getenv("COLI_MLX_QUANT_THREADS");
    if (!v || !v[0]) return 0;
    int t = atoi(v);
    return t > 0 ? t : 0;
}

static void *mq_open_path(const char *path) {
    if (!path || !path[0]) return NULL;
#ifdef _WIN32
    HMODULE h = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    return (void *)h;
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

static void mq_close_lib(void) {
    mq_clear_syms();
#ifdef _WIN32
    if (g_mq.lib) {
        FreeLibrary(g_mq.lib);
        g_mq.lib = NULL;
    }
#else
    if (g_mq.lib) {
        dlclose(g_mq.lib);
        g_mq.lib = NULL;
    }
#endif
}

static void *mq_sym(const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress(g_mq.lib, name);
#else
    return dlsym(g_mq.lib, name);
#endif
}

static int mq_build_exe_sibling(char *out, size_t cap) {
    char exe[1024];
    exe[0] = '\0';
#ifdef _WIN32
    DWORD len = GetModuleFileNameA(NULL, exe, (DWORD)sizeof(exe));
    if (len == 0 || len >= sizeof(exe)) return 0;
#elif defined(__APPLE__)
    uint32_t sz = (uint32_t)sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) != 0) return 0;
#else
    ssize_t len = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (len <= 0) return 0;
    exe[len] = '\0';
#endif
    char *slash = strrchr(exe, '/');
#ifdef _WIN32
    char *bslash = strrchr(exe, '\\');
    if (!slash || (bslash && bslash > slash)) slash = bslash;
#endif
    if (!slash) return 0;
    *slash = '\0';
    int n = snprintf(out, cap, "%s/%s", exe, COLI_MQ_LIB_FILENAME);
    return n > 0 && (size_t)n < cap;
}

static int mq_try_load_and_bind(void) {
    const char *explicit_path = getenv("COLI_MLX_QUANT_LIB");
    void *h = NULL;

    if (explicit_path && explicit_path[0]) {
        h = mq_open_path(explicit_path);
        if (h) {
            snprintf(g_mq.loaded_path, sizeof(g_mq.loaded_path), "%s", explicit_path);
        } else {
#ifdef _WIN32
            mq_set_err("LoadLibraryExA failed on COLI_MLX_QUANT_LIB");
#else
            const char *de = dlerror();
            mq_set_err(de ? de : "dlopen failed on COLI_MLX_QUANT_LIB");
#endif
            return 0;
        }
    } else {
        char sib[1024];
        const char *candidates[4];
        int nc = 0;
        if (mq_build_exe_sibling(sib, sizeof(sib))) {
            candidates[nc++] = sib;
        }
        candidates[nc++] = "./" COLI_MQ_LIB_FILENAME;
        candidates[nc++] = "c/" COLI_MQ_LIB_FILENAME;
        candidates[nc++] = COLI_MQ_LIB_FILENAME;

        for (int i = 0; i < nc && !h; ++i) {
            h = mq_open_path(candidates[i]);
            if (h) {
                snprintf(g_mq.loaded_path, sizeof(g_mq.loaded_path), "%s", candidates[i]);
            }
        }
        if (!h) {
#ifndef _WIN32
            const char *de = dlerror();
            mq_set_err(de ? de : "could not locate " COLI_MQ_LIB_FILENAME);
#else
            mq_set_err("could not locate " COLI_MQ_LIB_FILENAME);
#endif
            return 0;
        }
    }

#ifdef _WIN32
    g_mq.lib = (HMODULE)h;
#else
    g_mq.lib = h;
#endif

    g_mq.abi_version = (fn_abi_version)mq_sym("coli_mq_abi_version");
    if (!g_mq.abi_version || g_mq.abi_version() != COLI_MLX_QUANT_ABI_VERSION) {
        g_mq.state = COLI_MQ_STATE_BAD_ABI;
        mq_set_err("ABI version mismatch in " COLI_MQ_LIB_FILENAME);
        mq_close_lib();
        return 0;
    }

    g_mq.init          = (fn_init)mq_sym("coli_mq_init");
    g_mq.shutdown      = (fn_shutdown)mq_sym("coli_mq_shutdown");
    g_mq.has_gpu       = (fn_has_gpu)mq_sym("coli_mq_has_gpu");
    g_mq.info          = (fn_info)mq_sym("coli_mq_info");
    g_mq.last_error    = (fn_last_error)mq_sym("coli_mq_last_error");
    g_mq.q_f32_tern    = (fn_q_f32_tern)mq_sym("coli_mq_quantize_f32_to_ternary_2bit");
    g_mq.q_x_i8        = (fn_q_x_i8)mq_sym("coli_mq_quantize_x_f32_to_i8");
    g_mq.pack_bitcos   = (fn_pack_bitcos)mq_sym("coli_mq_pack_bitcos");
    g_mq.t2_cpu_i8     = (fn_t2_cpu_i8)mq_sym("coli_mq_ternary_2bit_gemv_cpu_i8");
    g_mq.t2_cpu_f32    = (fn_t2_cpu_f32)mq_sym("coli_mq_ternary_2bit_gemv_cpu_f32");
    g_mq.coli_i2_cpu   = (fn_coli_i2_cpu)mq_sym("coli_mq_colibri_i2_matmul_cpu");
    g_mq.coli_i2_auto  = (fn_coli_i2_auto)mq_sym("coli_mq_colibri_i2_matmul_auto");
    g_mq.bitcos_cpu_i8 = (fn_bitcos_cpu_i8)mq_sym("coli_mq_bitcos_gemv_cpu_i8");
    g_mq.bitcos_gpu_i8 = (fn_bitcos_gpu_i8)mq_sym("coli_mq_bitcos_gemv_gpu_i8");
    g_mq.wht_16        = (fn_wht_16)mq_sym("coli_mq_hadamard_wht_16");
    g_mq.w_upload      = (fn_w_upload)mq_sym("coli_mq_weight_upload");
    g_mq.w_free        = (fn_w_free)mq_sym("coli_mq_weight_free");
    g_mq.w_gemv_i8     = (fn_w_gemv_i8)mq_sym("coli_mq_weight_gemv_gpu_i8");
    g_mq.w_gemv_f32    = (fn_w_gemv_f32)mq_sym("coli_mq_weight_gemv_gpu_f32");
    g_mq.cache_clear   = (fn_cache_clear)mq_sym("coli_mq_cache_clear");
    g_mq.m_create      = (fn_m_create)mq_sym("coli_mq_model_create");
    g_mq.m_set_layer   = (fn_m_set_layer)mq_sym("coli_mq_model_set_layer_weights");
    g_mq.m_set_lm      = (fn_m_set_lm)mq_sym("coli_mq_model_set_lm_head");
    g_mq.m_step        = (fn_m_step)mq_sym("coli_mq_model_decode_step");
    g_mq.m_destroy     = (fn_m_destroy)mq_sym("coli_mq_model_destroy");

    if (!g_mq.init || !g_mq.shutdown || !g_mq.has_gpu || !g_mq.info ||
        !g_mq.q_f32_tern || !g_mq.q_x_i8 || !g_mq.pack_bitcos ||
        !g_mq.t2_cpu_i8 || !g_mq.t2_cpu_f32 || !g_mq.coli_i2_cpu ||
        !g_mq.coli_i2_auto || !g_mq.bitcos_cpu_i8 || !g_mq.bitcos_gpu_i8 ||
        !g_mq.wht_16 || !g_mq.w_upload || !g_mq.w_free ||
        !g_mq.w_gemv_i8 || !g_mq.w_gemv_f32 || !g_mq.cache_clear ||
        !g_mq.m_create || !g_mq.m_set_layer || !g_mq.m_set_lm ||
        !g_mq.m_step || !g_mq.m_destroy) {
        g_mq.state = COLI_MQ_STATE_BAD_ABI;
        mq_set_err("incomplete symbol table in " COLI_MQ_LIB_FILENAME);
        mq_close_lib();
        return 0;
    }

    int pref = mq_parse_device_pref();
    int threads = mq_parse_threads();
    int rc = g_mq.init(pref, threads);
    if (rc != 0) {
        const char *sub_err = g_mq.last_error ? g_mq.last_error() : "init failed";
        mq_set_err(sub_err);
        g_mq.state = COLI_MQ_STATE_ABSENT;
        mq_close_lib();
        return 0;
    }

    g_mq.state = COLI_MQ_STATE_READY;
    return 1;
}

int coli_mlx_quant_init(void) {
    if (g_mq.state == COLI_MQ_STATE_READY) return 1;
    if (g_mq.state == COLI_MQ_STATE_BAD_ABI) return 0;
    if (!mq_try_load_and_bind()) {
        if (g_mq.state == COLI_MQ_STATE_UNINITIALIZED) {
            g_mq.state = COLI_MQ_STATE_ABSENT;
        }
        return 0;
    }
    return 1;
}

void coli_mlx_quant_shutdown(void) {
    if (g_mq.state == COLI_MQ_STATE_READY && g_mq.shutdown) {
        g_mq.shutdown();
    }
    mq_close_lib();
    g_mq.state = COLI_MQ_STATE_UNINITIALIZED;
    g_mq.loaded_path[0] = '\0';
}

int coli_mlx_quant_available(void) {
    return g_mq.state == COLI_MQ_STATE_READY;
}

int coli_mlx_quant_has_gpu(void) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.has_gpu) return 0;
    return g_mq.has_gpu();
}

ColiMlxQuantState coli_mlx_quant_state(void) {
    return g_mq.state;
}

int coli_mlx_quant_info(char *buf, size_t cap) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.info) return -1;
    return g_mq.info(buf, cap);
}

const char *coli_mlx_quant_last_error(void) {
    return g_mq.err_buf;
}

const char *coli_mlx_quant_loaded_path(void) {
    return g_mq.loaded_path;
}

int coli_mlx_quant_quantize_f32_to_ternary(
    const float *w_f32, uint32_t rows, uint32_t cols,
    uint8_t *w_packed_out, float *row_scales_out
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.q_f32_tern) return -1;
    return g_mq.q_f32_tern(w_f32, rows, cols, w_packed_out, row_scales_out);
}

int coli_mlx_quant_quantize_x_i8(
    const float *x_f32, uint32_t cols, int8_t *x_i8_out, float *x_scale_out
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.q_x_i8) return -1;
    return g_mq.q_x_i8(x_f32, cols, x_i8_out, x_scale_out);
}

int coli_mlx_quant_pack_bitcos(
    const uint8_t *w_packed, uint32_t rows, uint32_t cols,
    uint8_t *presence_out, uint8_t *signs_out, size_t signs_cap,
    uint32_t *row_sign_byte_offsets_out, size_t *signs_used_out
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.pack_bitcos) return -1;
    return g_mq.pack_bitcos(w_packed, rows, cols, presence_out, signs_out, signs_cap,
                            row_sign_byte_offsets_out, signs_used_out);
}

int coli_mlx_quant_ternary_gemv_cpu_i8(
    const uint8_t *w_packed, const int8_t *x_i8, int32_t *y_i32,
    uint32_t rows, uint32_t cols
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.t2_cpu_i8) return -1;
    return g_mq.t2_cpu_i8(w_packed, x_i8, y_i32, rows, cols);
}

int coli_mlx_quant_ternary_gemv_cpu_f32(
    const uint8_t *w_packed, const float *row_scales,
    const float *x_f32, float *y_f32, uint32_t rows, uint32_t cols
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.t2_cpu_f32) return -1;
    return g_mq.t2_cpu_f32(w_packed, row_scales, x_f32, y_f32, rows, cols);
}

int coli_mlx_quant_colibri_i2_cpu(
    float *y_f32, const float *x_f32, const uint8_t *q2, const float *row_scales,
    uint32_t s_rows, uint32_t cols, uint32_t rows
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.coli_i2_cpu) return -1;
    return g_mq.coli_i2_cpu(y_f32, x_f32, q2, row_scales, s_rows, cols, rows);
}

int coli_mlx_quant_colibri_i2_auto(
    float *y_f32, const float *x_f32, const uint8_t *q2, const float *row_scales,
    uint32_t s_rows, uint32_t cols, uint32_t rows
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.coli_i2_auto) return -1;
    return g_mq.coli_i2_auto(y_f32, x_f32, q2, row_scales, s_rows, cols, rows);
}

int coli_mlx_quant_bitcos_cpu_i8(
    const uint8_t *presence, const uint8_t *signs, const uint32_t *row_sign_byte_offsets,
    const int8_t *x_i8, int32_t *y_i32, uint32_t rows, uint32_t cols
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.bitcos_cpu_i8) return -1;
    return g_mq.bitcos_cpu_i8(presence, signs, row_sign_byte_offsets, x_i8, y_i32, rows, cols);
}

int coli_mlx_quant_bitcos_gpu_i8(
    const uint8_t *presence, size_t p_bytes,
    const uint8_t *signs, size_t s_bytes,
    const uint32_t *row_sign_byte_offsets,
    const int8_t *x_i8, int32_t *y_i32,
    uint32_t rows, uint32_t cols, uint64_t *gpu_ns_out
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.bitcos_gpu_i8) return -1;
    return g_mq.bitcos_gpu_i8(presence, p_bytes, signs, s_bytes,
                              row_sign_byte_offsets, x_i8, y_i32,
                              rows, cols, gpu_ns_out);
}

int coli_mlx_quant_hadamard_wht_16(int32_t *x_i32, uint32_t len) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.wht_16) return -1;
    return g_mq.wht_16(x_i32, len);
}

void *coli_mlx_quant_weight_upload(
    const uint8_t *packed, size_t packed_bytes, const float *row_scales,
    uint32_t rows, uint32_t cols, int mode
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.w_upload) return NULL;
    return g_mq.w_upload(packed, packed_bytes, row_scales, rows, cols, mode);
}

void coli_mlx_quant_weight_free(void *handle) {
    if (g_mq.state == COLI_MQ_STATE_READY && g_mq.w_free && handle) {
        g_mq.w_free(handle);
    }
}

int coli_mlx_quant_weight_gemv_gpu_i8(
    const void *handle, const int8_t *x_i8, int32_t *y_i32, uint64_t *gpu_ns_out
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.w_gemv_i8) return -1;
    return g_mq.w_gemv_i8(handle, x_i8, y_i32, gpu_ns_out);
}

int coli_mlx_quant_weight_gemv_gpu_f32(
    const void *handle, const float *x_f32, float *y_f32, uint64_t *gpu_ns_out
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.w_gemv_f32) return -1;
    return g_mq.w_gemv_f32(handle, x_f32, y_f32, gpu_ns_out);
}

void coli_mlx_quant_cache_clear(void) {
    if (g_mq.state == COLI_MQ_STATE_READY && g_mq.cache_clear) {
        g_mq.cache_clear();
    }
}

void *coli_mlx_quant_model_create(
    uint32_t n_layers, uint32_t d_model, uint32_t ffn_dim,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t vocab_size,
    uint32_t max_seq, int mode
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.m_create) return NULL;
    return g_mq.m_create(n_layers, d_model, ffn_dim, n_heads, n_kv_heads, vocab_size, max_seq, mode);
}

int coli_mlx_quant_model_set_layer(
    void *handle, uint32_t layer,
    const uint8_t *wq, const float *sq,
    const uint8_t *wk, const float *sk,
    const uint8_t *wv, const float *sv,
    const uint8_t *wo, const float *so,
    const uint8_t *wgate, const float *sgate,
    const uint8_t *wup, const float *sup,
    const uint8_t *wdown, const float *sdown,
    const float *norm_attn, const float *norm_ffn
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.m_set_layer) return -1;
    return g_mq.m_set_layer(handle, layer, wq, sq, wk, sk, wv, sv, wo, so,
                            wgate, sgate, wup, sup, wdown, sdown, norm_attn, norm_ffn);
}

int coli_mlx_quant_model_set_lm_head(
    void *handle, const uint8_t *w_lm, const float *s_lm, const float *norm_final
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.m_set_lm) return -1;
    return g_mq.m_set_lm(handle, w_lm, s_lm, norm_final);
}

int coli_mlx_quant_model_decode_step(
    void *handle, const float *x_in_f32, uint32_t pos,
    float *logits_out_f32, int use_gpu, uint64_t *gpu_ns_out
) {
    if (g_mq.state != COLI_MQ_STATE_READY || !g_mq.m_step) return -1;
    return g_mq.m_step(handle, x_in_f32, pos, logits_out_f32, use_gpu, gpu_ns_out);
}

void coli_mlx_quant_model_destroy(void *handle) {
    if (g_mq.state == COLI_MQ_STATE_READY && g_mq.m_destroy && handle) {
        g_mq.m_destroy(handle);
    }
}
