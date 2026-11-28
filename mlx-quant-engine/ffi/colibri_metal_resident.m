// Objective-C + ARC Resident Metal Bridge for MLX-QUANT Dynamic Colibri Engine.
// Eliminates per-token buffer allocations and encodes an entire Transformer decode step
// into a single MTLCommandBuffer using Apple Silicon unified memory.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    MQ_RES_OK = 0,
    MQ_RES_ERR_ARG = -1,
    MQ_RES_ERR_DEVICE = -2,
    MQ_RES_ERR_LIB = -3,
    MQ_RES_ERR_PSO = -4,
    MQ_RES_ERR_INIT = -5,
    MQ_RES_ERR_ALLOC = -6,
    MQ_RES_ERR_ENCODE = -7,
    MQ_RES_ERR_EXEC = -8,
};

static pthread_mutex_t g_res_mutex = PTHREAD_MUTEX_INITIALIZER;
static BOOL g_res_init = NO;
static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_q = nil;
static id<MTLLibrary> g_lib = nil;

static id<MTLComputePipelineState> g_pso_t2_i8 = nil;
static id<MTLComputePipelineState> g_pso_t2_f32 = nil;
static id<MTLComputePipelineState> g_pso_swiglu = nil;
static id<MTLComputePipelineState> g_pso_coli_i2_f32 = nil;
static id<MTLComputePipelineState> g_pso_coli_swiglu = nil;
static id<MTLComputePipelineState> g_pso_rmsnorm = nil;
static id<MTLComputePipelineState> g_pso_resid_add = nil;
static id<MTLComputePipelineState> g_pso_rope_kv = nil;
static id<MTLComputePipelineState> g_pso_gqa_attn = nil;

// Reusable scratch buffers for single-op calls (guarded by g_res_mutex).
static id<MTLBuffer> g_scratch_x = nil;
static size_t g_scratch_x_cap = 0;
static id<MTLBuffer> g_scratch_y = nil;
static size_t g_scratch_y_cap = 0;

typedef struct MqResWeight {
    uint32_t rows;
    uint32_t cols;
    uint32_t row_stride_bytes;
    int32_t mode; // 0 = MLX-QUANT ternary, 1 = Colibri fmt=3 int2
    id<MTLBuffer> w_buf;
    id<MTLBuffer> s_buf;
} MqResWeight;

typedef struct MqResLayer {
    MqResWeight *wq;
    MqResWeight *wk;
    MqResWeight *wv;
    MqResWeight *wo;
    MqResWeight *wgate;
    MqResWeight *wup;
    MqResWeight *wdown;
    id<MTLBuffer> norm_attn;
    id<MTLBuffer> norm_ffn;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
} MqResLayer;

typedef struct MqResModel {
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq;
    uint32_t vocab_size;
    int32_t mode; // 0 = MLX-QUANT ternary, 1 = Colibri fmt=3
    MqResLayer *layers;
    MqResWeight *w_lm;
    id<MTLBuffer> norm_final;
    id<MTLBuffer> buf_x;
    id<MTLBuffer> buf_xn;
    id<MTLBuffer> buf_q;
    id<MTLBuffer> buf_k;
    id<MTLBuffer> buf_v;
    id<MTLBuffer> buf_attn;
    id<MTLBuffer> buf_proj;
    id<MTLBuffer> buf_h;
    id<MTLBuffer> buf_logits;
} MqResModel;

static id<MTLComputePipelineState> res_build_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    (void)err;
    return pso;
}

static void res_copy_device_name(id<MTLDevice> dev, char *buf, size_t cap) {
    if (!buf || cap == 0) {
        return;
    }
    const char *utf8 = dev.name.UTF8String;
    if (!utf8) {
        buf[0] = '\0';
        return;
    }
    size_t len = strlen(utf8);
    size_t copy_len = len < (cap - 1) ? len : (cap - 1);
    if (copy_len > 0) {
        memcpy(buf, utf8, copy_len);
    }
    buf[copy_len] = '\0';
}

static id<MTLBuffer> res_make_buf(id<MTLDevice> dev, const void *src, size_t len) {
    size_t alloc = len < 16 ? 16 : len;
    id<MTLBuffer> buf = [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    if (!buf) {
        return nil;
    }
    if (src && len > 0) {
        memcpy(buf.contents, src, len);
    } else {
        memset(buf.contents, 0, alloc);
    }
    return buf;
}

static uint64_t res_elapsed_ns(id<MTLCommandBuffer> cmd, uint64_t t0, uint64_t t1) {
    double s = cmd.GPUStartTime;
    double e = cmd.GPUEndTime;
    if (e > s && s > 0.0) {
        return (uint64_t)((e - s) * 1000000000.0);
    }
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    if (info.denom == 0 || t1 < t0) {
        return 0;
    }
    __uint128_t d = (__uint128_t)(t1 - t0);
    return (uint64_t)((d * (__uint128_t)info.numer) / (__uint128_t)info.denom);
}

static BOOL res_ensure_scratch(size_t x_need, size_t y_need) {
    size_t xb = x_need < 64 ? 64 : x_need;
    size_t yb = y_need < 64 ? 64 : y_need;
    if (!g_scratch_x || g_scratch_x_cap < xb) {
        size_t alloc = xb;
        g_scratch_x = [g_dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
        if (!g_scratch_x) {
            g_scratch_x_cap = 0;
            return NO;
        }
        g_scratch_x_cap = alloc;
    }
    if (!g_scratch_y || g_scratch_y_cap < yb) {
        size_t alloc = yb;
        g_scratch_y = [g_dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
        if (!g_scratch_y) {
            g_scratch_y_cap = 0;
            return NO;
        }
        g_scratch_y_cap = alloc;
    }
    return YES;
}

int mq_res_init(
    const uint8_t *metallib_bytes,
    size_t metallib_len,
    char *device_name_buf,
    size_t name_cap
) {
    @autoreleasepool {
        pthread_mutex_lock(&g_res_mutex);
        if (g_res_init) {
            res_copy_device_name(g_dev, device_name_buf, name_cap);
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_OK;
        }
        if (!metallib_bytes || metallib_len == 0) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_ARG;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_DEVICE;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_DEVICE;
        }
        dispatch_data_t data = dispatch_data_create(metallib_bytes, metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        if (!data) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_LIB;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
        (void)err;
        if (!lib) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_LIB;
        }

        id<MTLComputePipelineState> p_t2_i8 = res_build_pso(dev, lib, @"mq_ternary_2bit_gemv_i8_vec");
        id<MTLComputePipelineState> p_t2_f32 = res_build_pso(dev, lib, @"mq_ternary_2bit_gemv_f32_vec");
        id<MTLComputePipelineState> p_swiglu = res_build_pso(dev, lib, @"mq_ternary_swiglu_fused_f32");
        id<MTLComputePipelineState> p_coli_i2 = res_build_pso(dev, lib, @"mq_colibri_i2_gemv_f32_vec");
        id<MTLComputePipelineState> p_coli_swiglu = res_build_pso(dev, lib, @"mq_colibri_i2_swiglu_fused_f32");
        id<MTLComputePipelineState> p_rms = res_build_pso(dev, lib, @"mq_rmsnorm_f32");
        id<MTLComputePipelineState> p_add = res_build_pso(dev, lib, @"mq_residual_add_f32");
        id<MTLComputePipelineState> p_rope = res_build_pso(dev, lib, @"mq_rope_kv_write_f32");
        id<MTLComputePipelineState> p_gqa = res_build_pso(dev, lib, @"mq_gqa_attn_decode_f32");
        if (!p_t2_i8 || !p_t2_f32 || !p_swiglu || !p_coli_i2 || !p_coli_swiglu || !p_rms || !p_add || !p_rope || !p_gqa) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_PSO;
        }

        g_dev = dev;
        g_q = q;
        g_lib = lib;
        g_pso_t2_i8 = p_t2_i8;
        g_pso_t2_f32 = p_t2_f32;
        g_pso_swiglu = p_swiglu;
        g_pso_coli_i2_f32 = p_coli_i2;
        g_pso_coli_swiglu = p_coli_swiglu;
        g_pso_rmsnorm = p_rms;
        g_pso_resid_add = p_add;
        g_pso_rope_kv = p_rope;
        g_pso_gqa_attn = p_gqa;
        g_res_init = YES;

        res_copy_device_name(g_dev, device_name_buf, name_cap);
        pthread_mutex_unlock(&g_res_mutex);
        return MQ_RES_OK;
    }
}

void mq_res_shutdown(void) {
    @autoreleasepool {
        pthread_mutex_lock(&g_res_mutex);
        g_scratch_x = nil;
        g_scratch_x_cap = 0;
        g_scratch_y = nil;
        g_scratch_y_cap = 0;
        g_pso_t2_i8 = nil;
        g_pso_t2_f32 = nil;
        g_pso_swiglu = nil;
        g_pso_coli_i2_f32 = nil;
        g_pso_coli_swiglu = nil;
        g_pso_rmsnorm = nil;
        g_pso_resid_add = nil;
        g_pso_rope_kv = nil;
        g_pso_gqa_attn = nil;
        g_lib = nil;
        g_q = nil;
        g_dev = nil;
        g_res_init = NO;
        pthread_mutex_unlock(&g_res_mutex);
    }
}

void *mq_res_weight_upload(
    const uint8_t *w_packed,
    size_t w_bytes,
    const float *row_scales,
    uint32_t rows,
    uint32_t cols,
    int32_t mode
) {
    @autoreleasepool {
        if (!g_res_init || rows == 0) {
            return NULL;
        }
        uint32_t cols_ceil4 = (cols + 3u) >> 2;
        size_t need_bytes = (size_t)rows * (size_t)cols_ceil4;
        if (cols > 0 && (!w_packed || w_bytes < need_bytes)) {
            return NULL;
        }
        uint32_t stride = (cols_ceil4 + 15u) & ~15u;
        if (stride == 0) {
            stride = 16u;
        }
        size_t gpu_w_bytes = (size_t)rows * (size_t)stride;
        if (gpu_w_bytes < 16) {
            gpu_w_bytes = 16;
        }

        id<MTLBuffer> w_buf = [g_dev newBufferWithLength:gpu_w_bytes options:MTLResourceStorageModeShared];
        if (!w_buf) {
            return NULL;
        }
        if (stride == cols_ceil4 && need_bytes > 0) {
            memcpy(w_buf.contents, w_packed, need_bytes);
        } else {
            memset(w_buf.contents, 0, gpu_w_bytes);
            if (cols_ceil4 > 0 && w_packed) {
                uint8_t *dst = (uint8_t *)w_buf.contents;
                for (uint32_t r = 0; r < rows; ++r) {
                    memcpy(dst + (size_t)r * stride, w_packed + (size_t)r * cols_ceil4, cols_ceil4);
                }
            }
        }

        id<MTLBuffer> s_buf = nil;
        size_t s_bytes = (size_t)rows * sizeof(float);
        if (row_scales) {
            s_buf = res_make_buf(g_dev, row_scales, s_bytes);
        } else {
            s_buf = [g_dev newBufferWithLength:(s_bytes < 16 ? 16 : s_bytes) options:MTLResourceStorageModeShared];
            if (s_buf) {
                float *sf = (float *)s_buf.contents;
                for (uint32_t r = 0; r < rows; ++r) {
                    sf[r] = 1.0f;
                }
            }
        }
        if (!s_buf) {
            return NULL;
        }

        MqResWeight *h = (MqResWeight *)calloc(1, sizeof(MqResWeight));
        if (!h) {
            return NULL;
        }
        h->rows = rows;
        h->cols = cols;
        h->row_stride_bytes = stride;
        h->mode = mode;
        h->w_buf = w_buf;
        h->s_buf = s_buf;
        return (void *)h;
    }
}

void mq_res_weight_free(void *handle) {
    if (!handle) {
        return;
    }
    @autoreleasepool {
        MqResWeight *h = (MqResWeight *)handle;
        h->w_buf = nil;
        h->s_buf = nil;
        free(h);
    }
}

static void encode_gemv_rows(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const MqResWeight *w,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf
) {
    NSUInteger sg_width = pso.threadExecutionWidth ? pso.threadExecutionWidth : 32;
    NSUInteger sg_per_tg = 4;
    NSUInteger max_tg = pso.maxTotalThreadsPerThreadgroup;
    while (sg_per_tg > 1 && (sg_per_tg * sg_width) > max_tg) {
        sg_per_tg >>= 1;
    }
    NSUInteger num_tg = ((NSUInteger)w->rows + sg_per_tg - 1) / sg_per_tg;
    if (num_tg == 0) {
        return;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:w->w_buf offset:0 atIndex:0];
    [enc setBuffer:w->s_buf offset:0 atIndex:1];
    [enc setBuffer:x_buf offset:0 atIndex:2];
    [enc setBuffer:y_buf offset:0 atIndex:3];
    [enc setBytes:&w->rows length:sizeof(uint32_t) atIndex:4];
    [enc setBytes:&w->cols length:sizeof(uint32_t) atIndex:5];
    [enc setBytes:&w->row_stride_bytes length:sizeof(uint32_t) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sg_per_tg * sg_width, 1, 1)];
}

int mq_res_weight_gemv_i8(
    const void *handle,
    const int8_t *x,
    int32_t *y_out,
    uint64_t *gpu_ns_out
) {
    @autoreleasepool {
        if (!g_res_init) {
            return MQ_RES_ERR_INIT;
        }
        if (!handle || !y_out) {
            return MQ_RES_ERR_ARG;
        }
        const MqResWeight *w = (const MqResWeight *)handle;
        if (w->cols > 0 && !x) {
            return MQ_RES_ERR_ARG;
        }

        pthread_mutex_lock(&g_res_mutex);
        size_t x_bytes = (size_t)w->cols;
        size_t y_bytes = (size_t)w->rows * sizeof(int32_t);
        if (!res_ensure_scratch(x_bytes, y_bytes)) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_ALLOC;
        }
        if (x_bytes > 0) {
            memcpy(g_scratch_x.contents, x, x_bytes);
        }

        id<MTLCommandBuffer> cmd = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_ENCODE;
        }

        id<MTLComputePipelineState> pso = g_pso_t2_i8;
        NSUInteger sg_width = pso.threadExecutionWidth ? pso.threadExecutionWidth : 32;
        NSUInteger sg_per_tg = 4;
        NSUInteger num_tg = ((NSUInteger)w->rows + sg_per_tg - 1) / sg_per_tg;

        [enc setComputePipelineState:pso];
        [enc setBuffer:w->w_buf offset:0 atIndex:0];
        [enc setBuffer:g_scratch_x offset:0 atIndex:1];
        [enc setBuffer:g_scratch_y offset:0 atIndex:2];
        [enc setBytes:&w->rows length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&w->cols length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&w->row_stride_bytes length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sg_per_tg * sg_width, 1, 1)];
        [enc endEncoding];

        uint64_t t0 = mach_continuous_time();
        [cmd commit];
        [cmd waitUntilCompleted];
        uint64_t t1 = mach_continuous_time();

        if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_EXEC;
        }
        memcpy(y_out, g_scratch_y.contents, y_bytes);
        if (gpu_ns_out) {
            *gpu_ns_out = res_elapsed_ns(cmd, t0, t1);
        }
        pthread_mutex_unlock(&g_res_mutex);
        return MQ_RES_OK;
    }
}

int mq_res_weight_gemv_f32(
    const void *handle,
    const float *x,
    float *y_out,
    uint64_t *gpu_ns_out
) {
    @autoreleasepool {
        if (!g_res_init) {
            return MQ_RES_ERR_INIT;
        }
        if (!handle || !y_out) {
            return MQ_RES_ERR_ARG;
        }
        const MqResWeight *w = (const MqResWeight *)handle;
        if (w->cols > 0 && !x) {
            return MQ_RES_ERR_ARG;
        }

        pthread_mutex_lock(&g_res_mutex);
        size_t x_bytes = (size_t)w->cols * sizeof(float);
        size_t y_bytes = (size_t)w->rows * sizeof(float);
        if (!res_ensure_scratch(x_bytes, y_bytes)) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_ALLOC;
        }
        if (x_bytes > 0) {
            memcpy(g_scratch_x.contents, x, x_bytes);
        }

        id<MTLCommandBuffer> cmd = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_ENCODE;
        }

        id<MTLComputePipelineState> pso = (w->mode == 1) ? g_pso_coli_i2_f32 : g_pso_t2_f32;
        encode_gemv_rows(enc, pso, w, g_scratch_x, g_scratch_y);
        [enc endEncoding];

        uint64_t t0 = mach_continuous_time();
        [cmd commit];
        [cmd waitUntilCompleted];
        uint64_t t1 = mach_continuous_time();

        if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
            pthread_mutex_unlock(&g_res_mutex);
            return MQ_RES_ERR_EXEC;
        }
        memcpy(y_out, g_scratch_y.contents, y_bytes);
        if (gpu_ns_out) {
            *gpu_ns_out = res_elapsed_ns(cmd, t0, t1);
        }
        pthread_mutex_unlock(&g_res_mutex);
        return MQ_RES_OK;
    }
}

void *mq_res_model_create(
    uint32_t n_layers,
    uint32_t d_model,
    uint32_t ffn_dim,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t vocab_size,
    uint32_t max_seq,
    int32_t mode
) {
    @autoreleasepool {
        if (!g_res_init || n_layers == 0 || d_model == 0 || n_heads == 0 || (d_model % n_heads) != 0) {
            return NULL;
        }
        uint32_t head_dim = d_model / n_heads;
        if (n_kv_heads == 0 || n_kv_heads > n_heads || head_dim > 256) {
            return NULL;
        }
        MqResModel *m = (MqResModel *)calloc(1, sizeof(MqResModel));
        if (!m) {
            return NULL;
        }
        m->n_layers = n_layers;
        m->d_model = d_model;
        m->ffn_dim = ffn_dim;
        m->n_heads = n_heads;
        m->n_kv_heads = n_kv_heads;
        m->head_dim = head_dim;
        m->max_seq = max_seq > 0 ? max_seq : 256;
        m->vocab_size = vocab_size;
        m->mode = mode;

        m->layers = (MqResLayer *)calloc(n_layers, sizeof(MqResLayer));
        if (!m->layers) {
            free(m);
            return NULL;
        }

        uint32_t kv_dim = n_kv_heads * head_dim;
        size_t kv_bytes = (size_t)m->max_seq * (size_t)kv_dim * sizeof(float);
        for (uint32_t l = 0; l < n_layers; ++l) {
            m->layers[l].k_cache = res_make_buf(g_dev, NULL, kv_bytes);
            m->layers[l].v_cache = res_make_buf(g_dev, NULL, kv_bytes);
            if (!m->layers[l].k_cache || !m->layers[l].v_cache) {
                goto fail;
            }
        }

        size_t d_bytes = (size_t)d_model * sizeof(float);
        size_t kv_vec_bytes = (size_t)kv_dim * sizeof(float);
        size_t f_bytes = (size_t)ffn_dim * sizeof(float);
        size_t v_bytes = (size_t)vocab_size * sizeof(float);
        m->buf_x = res_make_buf(g_dev, NULL, d_bytes);
        m->buf_xn = res_make_buf(g_dev, NULL, d_bytes);
        m->buf_q = res_make_buf(g_dev, NULL, d_bytes);
        m->buf_k = res_make_buf(g_dev, NULL, kv_vec_bytes);
        m->buf_v = res_make_buf(g_dev, NULL, kv_vec_bytes);
        m->buf_attn = res_make_buf(g_dev, NULL, d_bytes);
        m->buf_proj = res_make_buf(g_dev, NULL, d_bytes);
        m->buf_h = res_make_buf(g_dev, NULL, f_bytes);
        m->buf_logits = res_make_buf(g_dev, NULL, v_bytes);
        if (!m->buf_x || !m->buf_xn || !m->buf_q || !m->buf_k || !m->buf_v ||
            !m->buf_attn || !m->buf_proj || !m->buf_h || !m->buf_logits) {
            goto fail;
        }
        return (void *)m;

    fail:
        for (uint32_t l = 0; l < n_layers; ++l) {
            m->layers[l].k_cache = nil;
            m->layers[l].v_cache = nil;
        }
        free(m->layers);
        free(m);
        return NULL;
    }
}

void mq_res_model_destroy(void *handle) {
    if (!handle) {
        return;
    }
    @autoreleasepool {
        MqResModel *m = (MqResModel *)handle;
        if (m->layers) {
            for (uint32_t l = 0; l < m->n_layers; ++l) {
                MqResLayer *ly = &m->layers[l];
                mq_res_weight_free(ly->wq);
                mq_res_weight_free(ly->wk);
                mq_res_weight_free(ly->wv);
                mq_res_weight_free(ly->wo);
                mq_res_weight_free(ly->wgate);
                mq_res_weight_free(ly->wup);
                mq_res_weight_free(ly->wdown);
                ly->norm_attn = nil;
                ly->norm_ffn = nil;
                ly->k_cache = nil;
                ly->v_cache = nil;
            }
            free(m->layers);
        }
        mq_res_weight_free(m->w_lm);
        m->norm_final = nil;
        m->buf_x = nil;
        m->buf_xn = nil;
        m->buf_q = nil;
        m->buf_k = nil;
        m->buf_v = nil;
        m->buf_attn = nil;
        m->buf_proj = nil;
        m->buf_h = nil;
        m->buf_logits = nil;
        free(m);
    }
}

int mq_res_model_set_layer(
    void *handle,
    uint32_t layer,
    const uint8_t *wq, const float *sq,
    const uint8_t *wk, const float *sk,
    const uint8_t *wv, const float *sv,
    const uint8_t *wo, const float *so,
    const uint8_t *wgate, const float *sgate,
    const uint8_t *wup, const float *sup,
    const uint8_t *wdown, const float *sdown,
    const float *norm_attn,
    const float *norm_ffn
) {
    @autoreleasepool {
        if (!handle) {
            return MQ_RES_ERR_ARG;
        }
        MqResModel *m = (MqResModel *)handle;
        if (layer >= m->n_layers) {
            return MQ_RES_ERR_ARG;
        }
        uint32_t d = m->d_model;
        uint32_t kv = m->n_kv_heads * m->head_dim;
        uint32_t f = m->ffn_dim;
        size_t rb_d = (size_t)((d + 3u) >> 2);
        size_t rb_f = (size_t)((f + 3u) >> 2);

        MqResLayer *ly = &m->layers[layer];
        ly->wq = (MqResWeight *)mq_res_weight_upload(wq, (size_t)d * rb_d, sq, d, d, m->mode);
        ly->wk = (MqResWeight *)mq_res_weight_upload(wk, (size_t)kv * rb_d, sk, kv, d, m->mode);
        ly->wv = (MqResWeight *)mq_res_weight_upload(wv, (size_t)kv * rb_d, sv, kv, d, m->mode);
        ly->wo = (MqResWeight *)mq_res_weight_upload(wo, (size_t)d * rb_d, so, d, d, m->mode);
        ly->wgate = (MqResWeight *)mq_res_weight_upload(wgate, (size_t)f * rb_d, sgate, f, d, m->mode);
        ly->wup = (MqResWeight *)mq_res_weight_upload(wup, (size_t)f * rb_d, sup, f, d, m->mode);
        ly->wdown = (MqResWeight *)mq_res_weight_upload(wdown, (size_t)d * rb_f, sdown, d, f, m->mode);
        ly->norm_attn = res_make_buf(g_dev, norm_attn, (size_t)d * sizeof(float));
        ly->norm_ffn = res_make_buf(g_dev, norm_ffn, (size_t)d * sizeof(float));
        if (!ly->wq || !ly->wk || !ly->wv || !ly->wo || !ly->wgate || !ly->wup || !ly->wdown ||
            !ly->norm_attn || !ly->norm_ffn) {
            return MQ_RES_ERR_ALLOC;
        }
        return MQ_RES_OK;
    }
}

int mq_res_model_set_lm_head(
    void *handle,
    const uint8_t *w_lm,
    const float *s_lm,
    const float *norm_final
) {
    @autoreleasepool {
        if (!handle) {
            return MQ_RES_ERR_ARG;
        }
        MqResModel *m = (MqResModel *)handle;
        size_t rb_d = (size_t)((m->d_model + 3u) >> 2);
        m->w_lm = (MqResWeight *)mq_res_weight_upload(
            w_lm,
            (size_t)m->vocab_size * rb_d,
            s_lm,
            m->vocab_size,
            m->d_model,
            m->mode
        );
        m->norm_final = res_make_buf(g_dev, norm_final, (size_t)m->d_model * sizeof(float));
        if (!m->w_lm || !m->norm_final) {
            return MQ_RES_ERR_ALLOC;
        }
        return MQ_RES_OK;
    }
}

static void encode_rmsnorm(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x,
    id<MTLBuffer> norm_w,
    id<MTLBuffer> y,
    uint32_t dim,
    float eps
) {
    [enc setComputePipelineState:g_pso_rmsnorm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:norm_w offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&eps length:sizeof(float) atIndex:4];
    NSUInteger tg = 256;
    if (dim < 256) {
        tg = 64;
    }
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void encode_residual_add(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> y,
    id<MTLBuffer> a,
    uint32_t n
) {
    [enc setComputePipelineState:g_pso_resid_add];
    [enc setBuffer:y offset:0 atIndex:0];
    [enc setBuffer:a offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];
    NSUInteger tg = 256;
    NSUInteger grid = ((NSUInteger)n + tg - 1) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

int mq_res_model_decode_step(
    void *handle,
    const float *x_in_f32,
    uint32_t pos,
    float *logits_out_f32,
    uint64_t *gpu_ns_out
) {
    @autoreleasepool {
        if (!g_res_init) {
            return MQ_RES_ERR_INIT;
        }
        if (!handle || !x_in_f32) {
            return MQ_RES_ERR_ARG;
        }
        MqResModel *m = (MqResModel *)handle;
        if (pos >= m->max_seq) {
            pos = m->max_seq - 1u;
        }

        memcpy(m->buf_x.contents, x_in_f32, (size_t)m->d_model * sizeof(float));

        id<MTLCommandBuffer> cmd = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!enc) {
            return MQ_RES_ERR_ENCODE;
        }

        id<MTLComputePipelineState> pso_gemv = (m->mode == 1) ? g_pso_coli_i2_f32 : g_pso_t2_f32;
        const float eps = 1e-6f;
        uint32_t half_d = m->head_dim >> 1;
        uint32_t total_rope_pairs = (m->n_heads + m->n_kv_heads) * half_d;

        for (uint32_t l = 0; l < m->n_layers; ++l) {
            const MqResLayer *ly = &m->layers[l];
            encode_rmsnorm(enc, m->buf_x, ly->norm_attn, m->buf_xn, m->d_model, eps);
            encode_gemv_rows(enc, pso_gemv, ly->wq, m->buf_xn, m->buf_q);
            encode_gemv_rows(enc, pso_gemv, ly->wk, m->buf_xn, m->buf_k);
            encode_gemv_rows(enc, pso_gemv, ly->wv, m->buf_xn, m->buf_v);

            if (total_rope_pairs > 0) {
                [enc setComputePipelineState:g_pso_rope_kv];
                [enc setBuffer:m->buf_q offset:0 atIndex:0];
                [enc setBuffer:m->buf_k offset:0 atIndex:1];
                [enc setBuffer:m->buf_v offset:0 atIndex:2];
                [enc setBuffer:ly->k_cache offset:0 atIndex:3];
                [enc setBuffer:ly->v_cache offset:0 atIndex:4];
                [enc setBytes:&m->n_heads length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&m->n_kv_heads length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&m->head_dim length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&pos length:sizeof(uint32_t) atIndex:8];
                NSUInteger tg_r = 64;
                NSUInteger grid_r = ((NSUInteger)total_rope_pairs + tg_r - 1) / tg_r;
                [enc dispatchThreadgroups:MTLSizeMake(grid_r, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];
            }

            {
                NSUInteger sg_w = g_pso_gqa_attn.threadExecutionWidth ? g_pso_gqa_attn.threadExecutionWidth : 32;
                NSUInteger sg_per_tg = 4;
                NSUInteger num_tg = ((NSUInteger)m->n_heads + sg_per_tg - 1) / sg_per_tg;
                [enc setComputePipelineState:g_pso_gqa_attn];
                [enc setBuffer:m->buf_q offset:0 atIndex:0];
                [enc setBuffer:ly->k_cache offset:0 atIndex:1];
                [enc setBuffer:ly->v_cache offset:0 atIndex:2];
                [enc setBuffer:m->buf_attn offset:0 atIndex:3];
                [enc setBytes:&m->n_heads length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&m->n_kv_heads length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&m->head_dim length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&pos length:sizeof(uint32_t) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(sg_per_tg * sg_w, 1, 1)];
            }

            encode_gemv_rows(enc, pso_gemv, ly->wo, m->buf_attn, m->buf_proj);
            encode_residual_add(enc, m->buf_x, m->buf_proj, m->d_model);

            encode_rmsnorm(enc, m->buf_x, ly->norm_ffn, m->buf_xn, m->d_model, eps);
            {
                id<MTLComputePipelineState> pso_sw = (m->mode == 1) ? g_pso_coli_swiglu : g_pso_swiglu;
                NSUInteger sg_w = pso_sw.threadExecutionWidth ? pso_sw.threadExecutionWidth : 32;
                NSUInteger sg_per_tg = 4;
                NSUInteger num_tg = ((NSUInteger)m->ffn_dim + sg_per_tg - 1) / sg_per_tg;
                [enc setComputePipelineState:pso_sw];
                [enc setBuffer:ly->wgate->w_buf offset:0 atIndex:0];
                [enc setBuffer:ly->wgate->s_buf offset:0 atIndex:1];
                [enc setBuffer:ly->wup->w_buf offset:0 atIndex:2];
                [enc setBuffer:ly->wup->s_buf offset:0 atIndex:3];
                [enc setBuffer:m->buf_xn offset:0 atIndex:4];
                [enc setBuffer:m->buf_h offset:0 atIndex:5];
                [enc setBytes:&ly->wgate->rows length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&ly->wgate->cols length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&ly->wgate->row_stride_bytes length:sizeof(uint32_t) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(sg_per_tg * sg_w, 1, 1)];
            }
            encode_gemv_rows(enc, pso_gemv, ly->wdown, m->buf_h, m->buf_proj);
            encode_residual_add(enc, m->buf_x, m->buf_proj, m->d_model);
        }

        if (m->w_lm && m->norm_final && m->vocab_size > 0) {
            encode_rmsnorm(enc, m->buf_x, m->norm_final, m->buf_xn, m->d_model, eps);
            encode_gemv_rows(enc, pso_gemv, m->w_lm, m->buf_xn, m->buf_logits);
        }

        [enc endEncoding];

        uint64_t t0 = mach_continuous_time();
        [cmd commit];
        [cmd waitUntilCompleted];
        uint64_t t1 = mach_continuous_time();

        if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
            return MQ_RES_ERR_EXEC;
        }
        if (logits_out_f32 && m->vocab_size > 0) {
            memcpy(logits_out_f32, m->buf_logits.contents, (size_t)m->vocab_size * sizeof(float));
        }
        if (gpu_ns_out) {
            *gpu_ns_out = res_elapsed_ns(cmd, t0, t1);
        }
        return MQ_RES_OK;
    }
}
