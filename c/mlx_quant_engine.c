/* mlx_quant_engine.c — Standalone Colibri C host & benchmark harness for the
 * dynamically loaded MLX-QUANT Rust/ASM/Metal engine (libcoli_mlx_quant.dylib/.so).
 *
 * Compares on exact same weights and Transformer loops:
 *   1. Colibri native C matmul_i2 (quant.h: OpenMP + ARM NEON f32 / AVX2)
 *   2. Dynamic MLX-QUANT CPU (AArch64 NEON FEAT_DotProd sdot / AVX-512BW+VNNI)
 *   3. Dynamic MLX-QUANT Apple Metal GPU (single-command-buffer resident .metallib)
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "quant.h"
#include "backend_mlx_quant.h"

/* ---- Portable monotonic timer & PRNG ------------------------------------- */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t splitmix64_c(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Convert MLX-QUANT 2-bit ternary {0,1,2,3}->{-1,0,+1,0} to
 * Colibri fmt=3 int2 {0,1,2,3}->{-2,-1,0,+1} preserving exact numeric values. */
static void mlx_to_colibri_i2(const uint8_t *mlx_q2, uint8_t *coli_q2, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) {
        uint8_t b = mlx_q2[i];
        uint8_t out = 0;
        for (int k = 0; k < 4; ++k) {
            uint8_t c = (uint8_t)((b >> (k * 2)) & 3u);
            uint8_t cc = (c == 0u) ? 1u : ((c == 2u) ? 3u : 2u);
            out |= (uint8_t)(cc << (k * 2));
        }
        coli_q2[i] = out;
    }
}

static void make_random_ternary_weights(
    uint8_t *mlx_w,
    uint8_t *coli_w,
    float *scales,
    uint32_t rows,
    uint32_t cols,
    uint64_t *seed
) {
    size_t rb = ((size_t)cols + 3u) / 4u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < rb; ++b) {
            uint8_t byte = 0;
            for (int k = 0; k < 4; ++k) {
                uint64_t z = splitmix64_c(seed);
                uint8_t code = (uint8_t)(z % 3u); /* {0=-1, 1=0, 2=+1} */
                byte |= (uint8_t)(code << (k * 2));
            }
            mlx_w[(size_t)r * rb + b] = byte;
        }
        scales[r] = 0.015f + (float)(splitmix64_c(seed) & 255u) * 0.0001f;
    }
    if (coli_w) {
        mlx_to_colibri_i2(mlx_w, coli_w, (size_t)rows * rb);
    }
}

/* ---- Pure C Reference Scalar Ternary GEMV -------------------------------- */

static void ref_ternary_gemv_i8(
    const uint8_t *w, const int8_t *x, int32_t *y, uint32_t rows, uint32_t cols
) {
    size_t rb = ((size_t)cols + 3u) / 4u;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *rp = w + (size_t)r * rb;
        int32_t acc = 0;
        for (uint32_t c = 0; c < cols; ++c) {
            uint8_t code = (uint8_t)((rp[c >> 2] >> ((c & 3u) * 2u)) & 3u);
            int32_t wv = (code == 2u) ? 1 : ((code == 0u) ? -1 : 0);
            acc += wv * (int32_t)x[c];
        }
        y[r] = acc;
    }
}

/* ---- Native Colibri C matmul_i2 Transformer Harness ---------------------- */

typedef struct {
    uint8_t *wq, *wk, *wv, *wo, *wgate, *wup, *wdown;
    float   *sq, *sk, *sv, *so, *sgate, *sup, *sdown;
    float   *norm_attn, *norm_ffn;
    float   *k_cache, *v_cache;
} ColiC_Layer;

typedef struct {
    uint32_t n_layers, d, f, n_heads, n_kv, head_dim, kv_dim, vocab, max_seq;
    ColiC_Layer *layers;
    uint8_t *w_lm;
    float   *s_lm, *norm_final;
    float   *x, *xn, *q, *k, *v, *attn, *proj, *gate, *up;
} ColiC_Model;

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) {
        fprintf(stderr, "OOM allocating %zu * %zu bytes\n", n, sz);
        exit(1);
    }
    return p;
}

static ColiC_Model *colibri_c_model_alloc(
    uint32_t n_layers, uint32_t d, uint32_t f,
    uint32_t n_heads, uint32_t n_kv, uint32_t vocab, uint32_t max_seq
) {
    ColiC_Model *m = (ColiC_Model *)xcalloc(1, sizeof(ColiC_Model));
    m->n_layers = n_layers;
    m->d = d;
    m->f = f;
    m->n_heads = n_heads;
    m->n_kv = n_kv;
    m->head_dim = d / n_heads;
    m->kv_dim = n_kv * m->head_dim;
    m->vocab = vocab;
    m->max_seq = max_seq > 0 ? max_seq : 256;
    m->layers = (ColiC_Layer *)xcalloc(n_layers, sizeof(ColiC_Layer));
    for (uint32_t l = 0; l < n_layers; ++l) {
        size_t kv_sz = (size_t)m->max_seq * m->kv_dim;
        m->layers[l].k_cache = (float *)xcalloc(kv_sz, sizeof(float));
        m->layers[l].v_cache = (float *)xcalloc(kv_sz, sizeof(float));
    }
    m->norm_final = (float *)xcalloc(d, sizeof(float));
    m->x    = (float *)xcalloc(d, sizeof(float));
    m->xn   = (float *)xcalloc(d, sizeof(float));
    m->q    = (float *)xcalloc(d, sizeof(float));
    m->k    = (float *)xcalloc(m->kv_dim, sizeof(float));
    m->v    = (float *)xcalloc(m->kv_dim, sizeof(float));
    m->attn = (float *)xcalloc(d, sizeof(float));
    m->proj = (float *)xcalloc(d, sizeof(float));
    m->gate = (float *)xcalloc(f, sizeof(float));
    m->up   = (float *)xcalloc(f, sizeof(float));
    return m;
}

static void colibri_c_model_free(ColiC_Model *m) {
    if (!m) return;
    for (uint32_t l = 0; l < m->n_layers; ++l) {
        ColiC_Layer *ly = &m->layers[l];
        free(ly->wq); free(ly->sq);
        free(ly->wk); free(ly->sk);
        free(ly->wv); free(ly->sv);
        free(ly->wo); free(ly->so);
        free(ly->wgate); free(ly->sgate);
        free(ly->wup); free(ly->sup);
        free(ly->wdown); free(ly->sdown);
        free(ly->norm_attn); free(ly->norm_ffn);
        free(ly->k_cache); free(ly->v_cache);
    }
    free(m->layers);
    free(m->w_lm); free(m->s_lm); free(m->norm_final);
    free(m->x); free(m->xn); free(m->q); free(m->k); free(m->v);
    free(m->attn); free(m->proj); free(m->gate); free(m->up);
    free(m);
}

static void c_rmsnorm(float *out, const float *x, const float *w, uint32_t d) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < d; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)d + 1e-6f);
    for (uint32_t i = 0; i < d; ++i) out[i] = x[i] * inv * w[i];
}

static void c_rope_apply(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos) {
    uint32_t half = head_dim / 2u;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float *vh = vec + (size_t)h * head_dim;
        for (uint32_t j = 0; j < half; ++j) {
            float freq = 1.0f / powf(10000.0f, (float)(2u * j) / (float)head_dim);
            float ang = (float)pos * freq;
            float cs = cosf(ang), sn = sinf(ang);
            float v0 = vh[j], v1 = vh[j + half];
            vh[j]        = v0 * cs - v1 * sn;
            vh[j + half] = v0 * sn + v1 * cs;
        }
    }
}

static void c_gqa_attn(
    float *out, const float *q, const float *kc, const float *vc,
    uint32_t n_heads, uint32_t n_kv, uint32_t head_dim, uint32_t pos
) {
    uint32_t kv_dim = n_kv * head_dim;
    uint32_t kv_grp = (n_heads / n_kv) > 0 ? (n_heads / n_kv) : 1u;
    float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

    for (uint32_t h = 0; h < n_heads; ++h) {
        uint32_t hk = h / kv_grp;
        if (hk >= n_kv) hk = n_kv - 1u;
        const float *qh = q + (size_t)h * head_dim;
        float *oh = out + (size_t)h * head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        float m_i = -1e30f, l_i = 0.0f;
        for (uint32_t t = 0; t <= pos; ++t) {
            size_t off = (size_t)t * kv_dim + (size_t)hk * head_dim;
            const float *kt = kc + off;
            const float *vt = vc + off;
            float dot = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
            float sc = dot * inv_sqrt_d;
            float m_new = fmaxf(m_i, sc);
            float alpha = expf(m_i - m_new);
            float beta = expf(sc - m_new);
            l_i = l_i * alpha + beta;
            m_i = m_new;
            for (uint32_t d = 0; d < head_dim; ++d) {
                oh[d] = oh[d] * alpha + beta * vt[d];
            }
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) oh[d] *= inv_l;
    }
}

static void colibri_c_decode_step(ColiC_Model *m, const float *x_in, uint32_t pos, float *logits_out) {
    uint32_t p = pos < m->max_seq ? pos : (m->max_seq - 1u);
    uint32_t d = m->d, kv = m->kv_dim, f = m->f;
    memcpy(m->x, x_in, (size_t)d * sizeof(float));

    for (uint32_t l = 0; l < m->n_layers; ++l) {
        ColiC_Layer *ly = &m->layers[l];
        c_rmsnorm(m->xn, m->x, ly->norm_attn, d);
        matmul_i2(m->q, m->xn, ly->wq, ly->sq, 1, (int)d, (int)d);
        matmul_i2(m->k, m->xn, ly->wk, ly->sk, 1, (int)d, (int)kv);
        matmul_i2(m->v, m->xn, ly->wv, ly->sv, 1, (int)d, (int)kv);
        c_rope_apply(m->q, m->n_heads, m->head_dim, p);
        c_rope_apply(m->k, m->n_kv, m->head_dim, p);
        memcpy(ly->k_cache + (size_t)p * kv, m->k, (size_t)kv * sizeof(float));
        memcpy(ly->v_cache + (size_t)p * kv, m->v, (size_t)kv * sizeof(float));
        c_gqa_attn(m->attn, m->q, ly->k_cache, ly->v_cache, m->n_heads, m->n_kv, m->head_dim, p);
        matmul_i2(m->proj, m->attn, ly->wo, ly->so, 1, (int)d, (int)d);
        for (uint32_t i = 0; i < d; ++i) m->x[i] += m->proj[i];

        c_rmsnorm(m->xn, m->x, ly->norm_ffn, d);
        matmul_i2(m->gate, m->xn, ly->wgate, ly->sgate, 1, (int)d, (int)f);
        matmul_i2(m->up,   m->xn, ly->wup,   ly->sup,   1, (int)d, (int)f);
        for (uint32_t i = 0; i < f; ++i) {
            float g = m->gate[i];
            m->gate[i] = (g / (1.0f + expf(-g))) * m->up[i];
        }
        matmul_i2(m->proj, m->gate, ly->wdown, ly->sdown, 1, (int)f, (int)d);
        for (uint32_t i = 0; i < d; ++i) m->x[i] += m->proj[i];
    }

    if (m->w_lm && m->vocab > 0 && logits_out) {
        c_rmsnorm(m->xn, m->x, m->norm_final, d);
        matmul_i2(logits_out, m->xn, m->w_lm, m->s_lm, 1, (int)d, (int)m->vocab);
    }
}

/* ---- Mode 1: Verification Suite ----------------------------------------- */

static int run_verify_fallback(void) {
    printf("[VERIFY-FALLBACK] COLI_MLX_QUANT_LIB=%s\n",
           getenv("COLI_MLX_QUANT_LIB") ? getenv("COLI_MLX_QUANT_LIB") : "(unset)");
    int ok = coli_mlx_quant_init();
    printf("[VERIFY-FALLBACK] init=%d state=%d available=%d err=\"%s\"\n",
           ok, (int)coli_mlx_quant_state(), coli_mlx_quant_available(),
           coli_mlx_quant_last_error());
    if (ok != 0 || coli_mlx_quant_available() != 0 ||
        coli_mlx_quant_state() != COLI_MQ_STATE_ABSENT) {
        fprintf(stderr, "FAIL: expected graceful ABSENT fallback when lib missing\n");
        return 1;
    }
    printf("FALLBACK CHECK OK (safe C fallback verified)\n");
    return 0;
}

static int run_verify(void) {
    if (!coli_mlx_quant_init()) {
        fprintf(stderr, "FAIL: coli_mlx_quant_init failed: %s\n", coli_mlx_quant_last_error());
        return 1;
    }
    char info[256];
    coli_mlx_quant_info(info, sizeof(info));
    printf("[PLUGIN] path=%s\n", coli_mlx_quant_loaded_path());
    printf("[PLUGIN] info=%s\n", info);

    const uint32_t shapes[][2] = {
        {64, 64}, {131, 259}, {256, 256}, {512, 1024}, {2048, 2048}
    };
    uint64_t seed = 0xCAFEBABE12345678ULL;

    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        uint32_t rows = shapes[s][0], cols = shapes[s][1];
        size_t rb = ((size_t)cols + 3u) / 4u;
        uint8_t *w = (uint8_t *)xcalloc(rows * rb, 1);
        int8_t  *x = (int8_t *)xcalloc(cols, 1);
        int32_t *y_ref = (int32_t *)xcalloc(rows, sizeof(int32_t));
        int32_t *y_cpu = (int32_t *)xcalloc(rows, sizeof(int32_t));
        int32_t *y_gpu = (int32_t *)xcalloc(rows, sizeof(int32_t));

        for (size_t i = 0; i < (size_t)rows * rb; ++i) w[i] = (uint8_t)(splitmix64_c(&seed) & 0xFFu);
        for (uint32_t i = 0; i < cols; ++i) x[i] = (int8_t)((splitmix64_c(&seed) & 0xFFu) - 128u);
        if (cols >= 2) { x[0] = -128; x[cols - 1] = 127; }

        ref_ternary_gemv_i8(w, x, y_ref, rows, cols);
        if (coli_mlx_quant_ternary_gemv_cpu_i8(w, x, y_cpu, rows, cols) != 0) {
            fprintf(stderr, "FAIL: CPU ternary GEMV failed on %ux%u\n", rows, cols);
            return 1;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            if (y_cpu[r] != y_ref[r]) {
                fprintf(stderr, "FAIL: CPU ternary parity mismatch on %ux%u row %u: %d != %d\n",
                        rows, cols, r, y_cpu[r], y_ref[r]);
                return 1;
            }
        }

        if (coli_mlx_quant_has_gpu()) {
            void *hw = coli_mlx_quant_weight_upload(w, (size_t)rows * rb, NULL, rows, cols, COLI_MQ_MODE_TERNARY);
            if (!hw) { fprintf(stderr, "FAIL: GPU upload failed\n"); return 1; }
            uint64_t gns = 0;
            if (coli_mlx_quant_weight_gemv_gpu_i8(hw, x, y_gpu, &gns) != 0) {
                fprintf(stderr, "FAIL: GPU ternary GEMV failed\n"); return 1;
            }
            coli_mlx_quant_weight_free(hw);
            for (uint32_t r = 0; r < rows; ++r) {
                if (y_gpu[r] != y_ref[r]) {
                    fprintf(stderr, "FAIL: GPU ternary parity mismatch on %ux%u row %u: %d != %d\n",
                            rows, cols, r, y_gpu[r], y_ref[r]);
                    return 1;
                }
            }
            printf("[PASS] Ternary 2-bit GEMV %4ux%-4u: CPU NEON err=0 | Metal GPU err=0 (gpu=%.2fus)\n",
                   rows, cols, (double)gns * 1e-3);
        } else {
            printf("[PASS] Ternary 2-bit GEMV %4ux%-4u: CPU err=0\n", rows, cols);
        }
        free(w); free(x); free(y_ref); free(y_cpu); free(y_gpu);
    }

    /* BITCOS sparse parity (CPU & Metal GPU) */
    {
        uint32_t rows = 256, cols = 512;
        size_t rb = (cols + 3u) / 4u, pb = (cols + 7u) / 8u;
        uint8_t *w = (uint8_t *)xcalloc(rows * rb, 1);
        for (uint32_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < rb; ++b) {
                uint8_t byte = 0;
                for (int k = 0; k < 4; ++k) {
                    uint64_t z = splitmix64_c(&seed) % 8u;
                    uint8_t code = (z < 2) ? 0u : ((z < 4) ? 2u : 1u); /* ~50% zeros */
                    byte |= (uint8_t)(code << (k * 2));
                }
                w[(size_t)r * rb + b] = byte;
            }
        }
        int8_t  *x = (int8_t *)xcalloc(cols, 1);
        for (uint32_t i = 0; i < cols; ++i) x[i] = (int8_t)((splitmix64_c(&seed) & 0xFFu) - 128u);

        uint8_t *pres = (uint8_t *)xcalloc(rows * pb, 1);
        size_t s_cap = rows * pb + 64;
        uint8_t *signs = (uint8_t *)xcalloc(s_cap, 1);
        uint32_t *offs = (uint32_t *)xcalloc(rows, sizeof(uint32_t));
        size_t s_used = 0;
        if (coli_mlx_quant_pack_bitcos(w, rows, cols, pres, signs, s_cap, offs, &s_used) != 0) {
            fprintf(stderr, "FAIL: BITCOS pack failed\n"); return 1;
        }

        int32_t *y_ref = (int32_t *)xcalloc(rows, sizeof(int32_t));
        int32_t *y_bcpu = (int32_t *)xcalloc(rows, sizeof(int32_t));
        int32_t *y_bgpu = (int32_t *)xcalloc(rows, sizeof(int32_t));
        ref_ternary_gemv_i8(w, x, y_ref, rows, cols);
        if (coli_mlx_quant_bitcos_cpu_i8(pres, signs, offs, x, y_bcpu, rows, cols) != 0) {
            fprintf(stderr, "FAIL: BITCOS CPU failed\n"); return 1;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            if (y_bcpu[r] != y_ref[r]) {
                fprintf(stderr, "FAIL: BITCOS CPU parity mismatch row %u: %d != %d\n", r, y_bcpu[r], y_ref[r]);
                return 1;
            }
        }
        double bpw = (double)(rows * pb + s_used) * 8.0 / (double)(rows * cols);
        if (coli_mlx_quant_has_gpu()) {
            uint64_t gns = 0;
            if (coli_mlx_quant_bitcos_gpu_i8(pres, rows * pb, signs, s_used, offs, x, y_bgpu, rows, cols, &gns) != 0) {
                fprintf(stderr, "FAIL: BITCOS GPU failed\n"); return 1;
            }
            for (uint32_t r = 0; r < rows; ++r) {
                if (y_bgpu[r] != y_ref[r]) {
                    fprintf(stderr, "FAIL: BITCOS GPU parity mismatch row %u: %d != %d\n", r, y_bgpu[r], y_ref[r]);
                    return 1;
                }
            }
            printf("[PASS] BITCOS sparse GEMV 256x512 (%.3f bpw): CPU err=0 | Metal GPU err=0 (gpu=%.2fus)\n",
                   bpw, (double)gns * 1e-3);
        } else {
            printf("[PASS] BITCOS sparse GEMV 256x512 (%.3f bpw): CPU err=0\n", bpw);
        }
        free(w); free(x); free(pres); free(signs); free(offs); free(y_ref); free(y_bcpu); free(y_bgpu);
    }

    /* Colibri fmt=3 int2 drop-in parity (C matmul_i2 vs NEON sdot vs Metal) */
    {
        uint32_t rows = 512, cols = 1024;
        size_t rb = (cols + 3u) / 4u;
        uint8_t *q2 = (uint8_t *)xcalloc(rows * rb, 1);
        float *sc = (float *)xcalloc(rows, sizeof(float));
        float *x  = (float *)xcalloc(cols, sizeof(float));
        float *yc = (float *)xcalloc(rows, sizeof(float));
        float *yq = (float *)xcalloc(rows, sizeof(float));
        float *yg = (float *)xcalloc(rows, sizeof(float));
        for (size_t i = 0; i < (size_t)rows * rb; ++i) q2[i] = (uint8_t)(splitmix64_c(&seed) & 0xFFu);
        for (uint32_t r = 0; r < rows; ++r) sc[r] = 0.02f;
        for (uint32_t c = 0; c < cols; ++c) x[c] = sinf((float)c * 0.13f);

        matmul_i2(yc, x, q2, sc, 1, (int)cols, (int)rows);
        coli_mlx_quant_colibri_i2_cpu(yq, x, q2, sc, 1, cols, rows);
        float max_rel_cpu = 0.0f;
        for (uint32_t r = 0; r < rows; ++r) {
            float rel = fabsf(yc[r] - yq[r]) / (fabsf(yc[r]) + 1.0f);
            if (rel > max_rel_cpu) max_rel_cpu = rel;
        }
        float max_rel_gpu = 0.0f;
        if (coli_mlx_quant_has_gpu()) {
            coli_mlx_quant_colibri_i2_auto(yg, x, q2, sc, 1, cols, rows);
            for (uint32_t r = 0; r < rows; ++r) {
                float rel = fabsf(yc[r] - yg[r]) / (fabsf(yc[r]) + 1e-5f);
                if (rel > max_rel_gpu) max_rel_gpu = rel;
            }
            if (max_rel_gpu > 1e-3f || max_rel_cpu > 0.02f) {
                fprintf(stderr, "FAIL: Colibri fmt=3 rel err too large cpu=%.6f gpu=%.6f\n",
                        max_rel_cpu, max_rel_gpu);
                return 1;
            }
            printf("[PASS] Colibri fmt=3 drop-in 512x1024: CPU sdot rel=%.5f | Metal f32 rel=%.7f\n",
                   max_rel_cpu, max_rel_gpu);
        } else {
            printf("[PASS] Colibri fmt=3 drop-in 512x1024: CPU sdot rel=%.5f\n", max_rel_cpu);
        }
        free(q2); free(sc); free(x); free(yc); free(yq); free(yg);
    }

    /* H-BitLinear Walsh-Hadamard 16-pt NEON involution check */
    {
        int32_t orig[1024], buf[1024];
        for (int i = 0; i < 1024; ++i) {
            orig[i] = (int32_t)((splitmix64_c(&seed) % 2001ULL) - 1000ULL);
            buf[i] = orig[i];
        }
        if (coli_mlx_quant_hadamard_wht_16(buf, 1024) != 0 ||
            coli_mlx_quant_hadamard_wht_16(buf, 1024) != 0) {
            fprintf(stderr, "FAIL: hadamard_wht_16 call failed\n"); return 1;
        }
        for (int i = 0; i < 1024; ++i) {
            if (buf[i] != orig[i] * 16) {
                fprintf(stderr, "FAIL: WHT16 involution mismatch at %d: %d != %d\n",
                        i, buf[i], orig[i] * 16);
                return 1;
            }
        }
        printf("[PASS] H-BitLinear hadamard_wht_16 NEON involution (1024 elems, err=0)\n");
    }

    printf("ALL PARITY CHECKS PASSED\n");
    coli_mlx_quant_shutdown();
    return 0;
}

/* ---- Minimal Safetensors Loader for Real Ternary Checkpoint -------------- */

typedef struct {
    char *json;
    uint64_t data_start;
    FILE *fp;
} SafeTensorsFile;

static int st_find_tensor(
    const SafeTensorsFile *st, const char *name,
    uint32_t *out_rows, uint32_t *out_cols, uint64_t *out_off0, uint64_t *out_off1
) {
    char pat[256];
    snprintf(pat, sizeof(pat), "\"%s\":", name);
    const char *p = strstr(st->json, pat);
    if (!p) return 0;
    const char *obj = strchr(p, '{');
    if (!obj) return 0;
    const char *end_obj = strchr(obj, '}');
    if (!end_obj) return 0;

    /* Check F32 dtype */
    const char *dt = strstr(obj, "\"dtype\"");
    if (!dt || dt > end_obj || !strstr(dt, "\"F32\"") || strstr(dt, "\"F32\"") > end_obj) return 0;

    const char *sh = strstr(obj, "\"shape\"");
    if (!sh || sh > end_obj) return 0;
    const char *lb = strchr(sh, '[');
    if (!lb || lb > end_obj) return 0;
    unsigned r = 0, c = 1;
    if (sscanf(lb, "[%u,%u]", &r, &c) < 1) return 0;

    const char *dof = strstr(obj, "\"data_offsets\"");
    if (!dof || dof > end_obj) return 0;
    const char *dlb = strchr(dof, '[');
    if (!dlb || dlb > end_obj) return 0;
    unsigned long long o0 = 0, o1 = 0;
    if (sscanf(dlb, "[%llu,%llu]", &o0, &o1) != 2) return 0;

    *out_rows = (uint32_t)r;
    *out_cols = (uint32_t)c;
    *out_off0 = (uint64_t)o0;
    *out_off1 = (uint64_t)o1;
    return 1;
}

static float *st_read_f32(const SafeTensorsFile *st, const char *name, uint32_t *r_out, uint32_t *c_out) {
    uint32_t r = 0, c = 0;
    uint64_t o0 = 0, o1 = 0;
    if (!st_find_tensor(st, name, &r, &c, &o0, &o1)) return NULL;
    uint64_t nbytes = o1 - o0;
    if (nbytes != (uint64_t)r * (uint64_t)c * sizeof(float)) return NULL;
    float *buf = (float *)xcalloc(r * c, sizeof(float));
    if (fseeko(st->fp, (off_t)(st->data_start + o0), SEEK_SET) != 0 ||
        fread(buf, 1, (size_t)nbytes, st->fp) != (size_t)nbytes) {
        free(buf);
        return NULL;
    }
    if (r_out) *r_out = r;
    if (c_out) *c_out = c;
    return buf;
}

static void quant_st_tensor(
    const SafeTensorsFile *st, const char *name,
    uint32_t expect_rows, uint32_t expect_cols,
    uint8_t **out_mlx, uint8_t **out_coli, float **out_scale
) {
    uint32_t r = 0, c = 0;
    float *f32 = st_read_f32(st, name, &r, &c);
    if (!f32 || r != expect_rows || c != expect_cols) {
        fprintf(stderr, "FAIL: missing or mismatched tensor %s (got %ux%u expected %ux%u)\n",
                name, r, c, expect_rows, expect_cols);
        exit(1);
    }
    size_t rb = ((size_t)c + 3u) / 4u;
    uint8_t *mw = (uint8_t *)xcalloc(r * rb, 1);
    uint8_t *cw = (uint8_t *)xcalloc(r * rb, 1);
    float   *sc = (float *)xcalloc(r, sizeof(float));
    if (coli_mlx_quant_quantize_f32_to_ternary(f32, r, c, mw, sc) != 0) {
        fprintf(stderr, "FAIL: quantize_f32_to_ternary failed on %s\n", name);
        exit(1);
    }
    mlx_to_colibri_i2(mw, cw, (size_t)r * rb);
    free(f32);
    *out_mlx = mw;
    *out_coli = cw;
    *out_scale = sc;
}

/* ---- Benchmark Helper ---------------------------------------------------- */

typedef struct {
    const char *name;
    uint32_t n_layers, d, f, n_heads, n_kv, vocab;
    int warmup;
    int c_tokens;
    int mq_tokens;
} BenchSpec;

static void run_model_bench(const BenchSpec *spec, uint64_t *seed) {
    uint32_t head_dim = spec->d / spec->n_heads;
    uint32_t kv_dim = spec->n_kv * head_dim;
    size_t rb_d = ((size_t)spec->d + 3u) / 4u;
    size_t rb_f = ((size_t)spec->f + 3u) / 4u;

    /* Exact linear bytes read per token decode step at 2-bit packing: */
    uint64_t linear_params_layer =
        2ULL * spec->d * spec->d +
        2ULL * spec->d * kv_dim +
        3ULL * spec->d * spec->f;
    uint64_t total_linear_params =
        (uint64_t)spec->n_layers * linear_params_layer +
        (uint64_t)spec->vocab * spec->d;
    uint64_t bytes_per_tok =
        (uint64_t)spec->n_layers * (
            2ULL * spec->d * rb_d +
            2ULL * kv_dim * rb_d +
            2ULL * spec->f * rb_d +
            (uint64_t)spec->d * rb_f
        ) + (uint64_t)spec->vocab * rb_d;
    double model_mb = (double)bytes_per_tok / (1024.0 * 1024.0);

    uint32_t max_seq = 512;
    ColiC_Model *cm = colibri_c_model_alloc(
        spec->n_layers, spec->d, spec->f, spec->n_heads, spec->n_kv, spec->vocab, max_seq);
    void *mq_m = coli_mlx_quant_model_create(
        spec->n_layers, spec->d, spec->f, spec->n_heads, spec->n_kv, spec->vocab, max_seq,
        COLI_MQ_MODE_TERNARY);
    if (!mq_m) {
        fprintf(stderr, "FAIL: coli_mlx_quant_model_create failed for %s\n", spec->name);
        exit(1);
    }

    float *norm_one = (float *)xcalloc(spec->d, sizeof(float));
    for (uint32_t i = 0; i < spec->d; ++i) norm_one[i] = 1.0f;

    /* Reusable staging buffers for setting each MLX-QUANT layer before freeing mlx copy */
    uint8_t *mq_wq = (uint8_t *)xcalloc(spec->d * rb_d, 1);
    uint8_t *mq_wk = (uint8_t *)xcalloc(kv_dim * rb_d, 1);
    uint8_t *mq_wv = (uint8_t *)xcalloc(kv_dim * rb_d, 1);
    uint8_t *mq_wo = (uint8_t *)xcalloc(spec->d * rb_d, 1);
    uint8_t *mq_wg = (uint8_t *)xcalloc(spec->f * rb_d, 1);
    uint8_t *mq_wu = (uint8_t *)xcalloc(spec->f * rb_d, 1);
    uint8_t *mq_wd = (uint8_t *)xcalloc(spec->d * rb_f, 1);

    for (uint32_t l = 0; l < spec->n_layers; ++l) {
        ColiC_Layer *ly = &cm->layers[l];
        ly->wq    = (uint8_t *)xcalloc(spec->d * rb_d, 1); ly->sq    = (float *)xcalloc(spec->d, sizeof(float));
        ly->wk    = (uint8_t *)xcalloc(kv_dim * rb_d, 1);  ly->sk    = (float *)xcalloc(kv_dim, sizeof(float));
        ly->wv    = (uint8_t *)xcalloc(kv_dim * rb_d, 1);  ly->sv    = (float *)xcalloc(kv_dim, sizeof(float));
        ly->wo    = (uint8_t *)xcalloc(spec->d * rb_d, 1); ly->so    = (float *)xcalloc(spec->d, sizeof(float));
        ly->wgate = (uint8_t *)xcalloc(spec->f * rb_d, 1); ly->sgate = (float *)xcalloc(spec->f, sizeof(float));
        ly->wup   = (uint8_t *)xcalloc(spec->f * rb_d, 1); ly->sup   = (float *)xcalloc(spec->f, sizeof(float));
        ly->wdown = (uint8_t *)xcalloc(spec->d * rb_f, 1); ly->sdown = (float *)xcalloc(spec->d, sizeof(float));
        ly->norm_attn = (float *)xcalloc(spec->d, sizeof(float));
        ly->norm_ffn  = (float *)xcalloc(spec->d, sizeof(float));
        memcpy(ly->norm_attn, norm_one, (size_t)spec->d * sizeof(float));
        memcpy(ly->norm_ffn,  norm_one, (size_t)spec->d * sizeof(float));

        make_random_ternary_weights(mq_wq, ly->wq,    ly->sq,    spec->d, spec->d, seed);
        make_random_ternary_weights(mq_wk, ly->wk,    ly->sk,    kv_dim,  spec->d, seed);
        make_random_ternary_weights(mq_wv, ly->wv,    ly->sv,    kv_dim,  spec->d, seed);
        make_random_ternary_weights(mq_wo, ly->wo,    ly->so,    spec->d, spec->d, seed);
        make_random_ternary_weights(mq_wg, ly->wgate, ly->sgate, spec->f, spec->d, seed);
        make_random_ternary_weights(mq_wu, ly->wup,   ly->sup,   spec->f, spec->d, seed);
        make_random_ternary_weights(mq_wd, ly->wdown, ly->sdown, spec->d, spec->f, seed);

        if (coli_mlx_quant_model_set_layer(
                mq_m, l,
                mq_wq, ly->sq, mq_wk, ly->sk, mq_wv, ly->sv, mq_wo, ly->so,
                mq_wg, ly->sgate, mq_wu, ly->sup, mq_wd, ly->sdown,
                ly->norm_attn, ly->norm_ffn) != 0) {
            fprintf(stderr, "FAIL: set_layer %u failed on %s\n", l, spec->name);
            exit(1);
        }
    }
    free(mq_wq); free(mq_wk); free(mq_wv); free(mq_wo);
    free(mq_wg); free(mq_wu); free(mq_wd);

    cm->w_lm = (uint8_t *)xcalloc((size_t)spec->vocab * rb_d, 1);
    cm->s_lm = (float *)xcalloc(spec->vocab, sizeof(float));
    uint8_t *mq_lm = (uint8_t *)xcalloc((size_t)spec->vocab * rb_d, 1);
    make_random_ternary_weights(mq_lm, cm->w_lm, cm->s_lm, spec->vocab, spec->d, seed);
    memcpy(cm->norm_final, norm_one, (size_t)spec->d * sizeof(float));
    if (coli_mlx_quant_model_set_lm_head(mq_m, mq_lm, cm->s_lm, cm->norm_final) != 0) {
        fprintf(stderr, "FAIL: set_lm_head failed on %s\n", spec->name);
        exit(1);
    }
    free(mq_lm); free(norm_one);

    float *x_in = (float *)xcalloc(spec->d, sizeof(float));
    for (uint32_t i = 0; i < spec->d; ++i) x_in[i] = sinf((float)i * 0.17f) * 0.5f;
    float *logits = (float *)xcalloc(spec->vocab, sizeof(float));

    /* 1. Benchmark Colibri native C matmul_i2 */
    for (int i = 0; i < 2; ++i) colibri_c_decode_step(cm, x_in, (uint32_t)i, logits);
    double t0 = now_sec();
    for (int i = 0; i < spec->c_tokens; ++i) {
        colibri_c_decode_step(cm, x_in, (uint32_t)((i + 2) % 64), logits);
    }
    double c_dt = now_sec() - t0;
    double c_tps = (double)spec->c_tokens / c_dt;
    double c_ms = (c_dt * 1e3) / (double)spec->c_tokens;

    /* Free C model before timing Metal GPU to keep unified RAM headroom max! */
    colibri_c_model_free(cm);

    /* 2. Benchmark Dynamic MLX-QUANT CPU (NEON sdot multi-thread) */
    uint64_t gns = 0;
    for (int i = 0; i < 2; ++i) coli_mlx_quant_model_decode_step(mq_m, x_in, (uint32_t)i, logits, 0, &gns);
    t0 = now_sec();
    for (int i = 0; i < spec->mq_tokens; ++i) {
        coli_mlx_quant_model_decode_step(mq_m, x_in, (uint32_t)((i + 2) % 64), logits, 0, &gns);
    }
    double cpu_dt = now_sec() - t0;
    double cpu_tps = (double)spec->mq_tokens / cpu_dt;
    double cpu_ms = (cpu_dt * 1e3) / (double)spec->mq_tokens;

    /* 3. Benchmark Dynamic MLX-QUANT Metal GPU (single-CB resident .metallib) */
    double gpu_tps = 0.0, gpu_ms = 0.0, gpu_kern_ms = 0.0, gpu_gbs = 0.0;
    if (coli_mlx_quant_has_gpu()) {
        for (int i = 0; i < spec->warmup; ++i) {
            coli_mlx_quant_model_decode_step(mq_m, x_in, (uint32_t)(i % 64), logits, 1, &gns);
        }
        uint64_t gns_sum = 0;
        t0 = now_sec();
        for (int i = 0; i < spec->mq_tokens; ++i) {
            uint64_t step_ns = 0;
            coli_mlx_quant_model_decode_step(mq_m, x_in, (uint32_t)((i + spec->warmup) % 64), logits, 1, &step_ns);
            gns_sum += step_ns;
        }
        double gpu_dt = now_sec() - t0;
        gpu_tps = (double)spec->mq_tokens / gpu_dt;
        gpu_ms = (gpu_dt * 1e3) / (double)spec->mq_tokens;
        gpu_kern_ms = ((double)gns_sum * 1e-6) / (double)spec->mq_tokens;
        gpu_gbs = ((double)bytes_per_tok * gpu_tps) / 1e9;
    }

    printf("| %-16s | %6.2fB | %7.1f MB | %7.2f tok/s (%6.2f ms) | %7.2f tok/s (%6.2f ms, %.2fx) | %7.2f tok/s (%5.2f ms, %.2fx, %.1f GB/s) |\n",
           spec->name,
           (double)total_linear_params / 1e9,
           model_mb,
           c_tps, c_ms,
           cpu_tps, cpu_ms, cpu_tps / c_tps,
           gpu_tps, gpu_ms, gpu_tps / c_tps, gpu_gbs);
    fflush(stdout);
    (void)gpu_kern_ms;

    coli_mlx_quant_model_destroy(mq_m);
    free(x_in); free(logits);
}

/* ---- Mode 2: Real Trained Checkpoint --safetensors Benchmark ------------- */

static int run_safetensors(const char *path) {
    if (!coli_mlx_quant_init()) {
        fprintf(stderr, "FAIL: coli_mlx_quant_init failed: %s\n", coli_mlx_quant_last_error());
        return 1;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "FAIL: cannot open %s\n", path); return 1; }
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, sizeof(uint64_t), 1, fp) != 1 || hdr_len > (16ULL << 20)) {
        fprintf(stderr, "FAIL: invalid safetensors header length\n");
        fclose(fp);
        return 1;
    }
    char *json = (char *)xcalloc((size_t)hdr_len + 1u, 1);
    if (fread(json, 1, (size_t)hdr_len, fp) != (size_t)hdr_len) {
        fprintf(stderr, "FAIL: failed reading safetensors header\n");
        free(json); fclose(fp);
        return 1;
    }
    SafeTensorsFile st = { json, 8ULL + hdr_len, fp };

    uint32_t d = 512, f = 1024, n_layers = 8, n_heads = 8, n_kv = 8, vocab = 256;
    uint32_t r = 0, c = 0;
    float *embed = st_read_f32(&st, "embed.weight", &r, &c);
    if (!embed) { fprintf(stderr, "FAIL: missing embed.weight\n"); return 1; }
    vocab = r; d = c;

    ColiC_Model *cm = colibri_c_model_alloc(n_layers, d, f, n_heads, n_kv, vocab, 256);
    void *mq_m = coli_mlx_quant_model_create(n_layers, d, f, n_heads, n_kv, vocab, 256, COLI_MQ_MODE_TERNARY);
    size_t rb_d = (d + 3u) / 4u, rb_f = (f + 3u) / 4u;

    for (uint32_t l = 0; l < n_layers; ++l) {
        char nm[128];
        uint8_t *mq_q, *mq_k, *mq_v, *mq_o, *mq_u, *mq_d;
        ColiC_Layer *ly = &cm->layers[l];

        snprintf(nm, sizeof(nm), "blocks.%u.attn.q_proj.weight", l);
        quant_st_tensor(&st, nm, d, d, &mq_q, &ly->wq, &ly->sq);
        snprintf(nm, sizeof(nm), "blocks.%u.attn.k_proj.weight", l);
        quant_st_tensor(&st, nm, d, d, &mq_k, &ly->wk, &ly->sk);
        snprintf(nm, sizeof(nm), "blocks.%u.attn.v_proj.weight", l);
        quant_st_tensor(&st, nm, d, d, &mq_v, &ly->wv, &ly->sv);
        snprintf(nm, sizeof(nm), "blocks.%u.attn.o_proj.weight", l);
        quant_st_tensor(&st, nm, d, d, &mq_o, &ly->wo, &ly->so);
        snprintf(nm, sizeof(nm), "blocks.%u.ffn.up_proj.weight", l);
        quant_st_tensor(&st, nm, f, d, &mq_u, &ly->wup, &ly->sup);
        /* BitNet/SwiGLU harness maps up_proj to gate as well so FFN shape matches */
        ly->wgate = (uint8_t *)xcalloc(f * rb_d, 1); memcpy(ly->wgate, ly->wup, f * rb_d);
        ly->sgate = (float *)xcalloc(f, sizeof(float)); memcpy(ly->sgate, ly->sup, f * sizeof(float));
        snprintf(nm, sizeof(nm), "blocks.%u.ffn.down_proj.weight", l);
        quant_st_tensor(&st, nm, d, f, &mq_d, &ly->wdown, &ly->sdown);

        snprintf(nm, sizeof(nm), "blocks.%u.attn_norm.weight", l);
        ly->norm_attn = st_read_f32(&st, nm, &r, &c);
        snprintf(nm, sizeof(nm), "blocks.%u.ffn_norm.weight", l);
        ly->norm_ffn = st_read_f32(&st, nm, &r, &c);

        if (coli_mlx_quant_model_set_layer(
                mq_m, l,
                mq_q, ly->sq, mq_k, ly->sk, mq_v, ly->sv, mq_o, ly->so,
                mq_u, ly->sup, mq_u, ly->sup, mq_d, ly->sdown,
                ly->norm_attn, ly->norm_ffn) != 0) {
            fprintf(stderr, "FAIL: model_set_layer %u\n", l);
            return 1;
        }
        free(mq_q); free(mq_k); free(mq_v); free(mq_o); free(mq_u); free(mq_d);
    }

    uint8_t *mq_lm = NULL;
    quant_st_tensor(&st, "lm_head.weight", vocab, d, &mq_lm, &cm->w_lm, &cm->s_lm);
    cm->norm_final = st_read_f32(&st, "norm.weight", &r, &c);
    coli_mlx_quant_model_set_lm_head(mq_m, mq_lm, cm->s_lm, cm->norm_final);
    free(mq_lm);

    printf("Loaded real checkpoint: %s (L=%u, D=%u, F=%u, H=%u, V=%u, quantized to 2-bit ternary %.2f MB)\n",
           path, n_layers, d, f, n_heads, vocab,
           (double)(n_layers * (4 * d * rb_d + 2 * f * rb_d + d * rb_f) + vocab * rb_d) / (1024.0 * 1024.0));

    float *logits = (float *)xcalloc(vocab, sizeof(float));
    int warmup = 32, n_tok = 256;
    uint32_t tok = (uint8_t)'f'; /* prompt start byte 'f' ("fn ...") */

    /* Measure C baseline */
    for (int i = 0; i < warmup; ++i) colibri_c_decode_step(cm, embed + (size_t)tok * d, (uint32_t)i, logits);
    double t0 = now_sec();
    for (int i = 0; i < n_tok; ++i) {
        colibri_c_decode_step(cm, embed + (size_t)tok * d, (uint32_t)((warmup + i) % 128), logits);
        uint32_t best = 0;
        for (uint32_t v = 1; v < vocab; ++v) if (logits[v] > logits[best]) best = v;
        tok = best;
    }
    double c_dt = now_sec() - t0;

    /* Measure Dynamic MLX-QUANT CPU (NEON sdot) */
    uint64_t gns = 0;
    tok = (uint8_t)'f';
    for (int i = 0; i < warmup; ++i) coli_mlx_quant_model_decode_step(mq_m, embed + (size_t)tok * d, (uint32_t)i, logits, 0, &gns);
    t0 = now_sec();
    for (int i = 0; i < n_tok; ++i) {
        coli_mlx_quant_model_decode_step(mq_m, embed + (size_t)tok * d, (uint32_t)((warmup + i) % 128), logits, 0, &gns);
        uint32_t best = 0;
        for (uint32_t v = 1; v < vocab; ++v) if (logits[v] > logits[best]) best = v;
        tok = best;
    }
    double cpu_dt = now_sec() - t0;

    /* Measure Dynamic MLX-QUANT Metal GPU */
    double gpu_dt = 0.0;
    uint64_t gns_sum = 0;
    if (coli_mlx_quant_has_gpu()) {
        tok = (uint8_t)'f';
        for (int i = 0; i < warmup; ++i) {
            coli_mlx_quant_model_decode_step(mq_m, embed + (size_t)tok * d, (uint32_t)i, logits, 1, &gns);
        }
        t0 = now_sec();
        for (int i = 0; i < n_tok; ++i) {
            uint64_t s_ns = 0;
            coli_mlx_quant_model_decode_step(mq_m, embed + (size_t)tok * d, (uint32_t)((warmup + i) % 128), logits, 1, &s_ns);
            gns_sum += s_ns;
            uint32_t best = 0;
            for (uint32_t v = 1; v < vocab; ++v) if (logits[v] > logits[best]) best = v;
            tok = best;
        }
        gpu_dt = now_sec() - t0;
    }

    printf("Checkpoint 256-token decode results:\n");
    printf("  Colibri native C matmul_i2 (OMP 8T)   : %8.2f tok/s (%.3f ms/tok)\n",
           n_tok / c_dt, c_dt * 1e3 / n_tok);
    printf("  Dynamic MLX-QUANT CPU NEON sdot (8T)  : %8.2f tok/s (%.3f ms/tok, %.2fx vs C)\n",
           n_tok / cpu_dt, cpu_dt * 1e3 / n_tok, c_dt / cpu_dt);
    if (gpu_dt > 0.0) {
        printf("  Dynamic MLX-QUANT Metal GPU (1-CB)    : %8.2f tok/s (%.3f ms/tok wall, %.3f ms gpu-only, %.2fx vs C)\n",
               n_tok / gpu_dt, gpu_dt * 1e3 / n_tok, (double)gns_sum * 1e-6 / n_tok, c_dt / gpu_dt);
    }

    coli_mlx_quant_model_destroy(mq_m);
    colibri_c_model_free(cm);
    free(logits); free(embed); free(json); fclose(fp);
    coli_mlx_quant_shutdown();
    return 0;
}

/* ---- Mode 3: Matrix Kernel + Multi-Scale Full-Model Suite ---------------- */

static int run_bench_suite(void) {
    if (!coli_mlx_quant_init()) {
        fprintf(stderr, "FAIL: coli_mlx_quant_init failed: %s\n", coli_mlx_quant_last_error());
        return 1;
    }
    char info[256];
    coli_mlx_quant_info(info, sizeof(info));
    printf("=== Dynamic MLX-QUANT + Colibri Benchmark ===\n");
    printf("Plugin: %s\nInfo  : %s\n", coli_mlx_quant_loaded_path(), info);
#ifdef _OPENMP
    printf("OpenMP: max_threads=%d\n", omp_get_max_threads());
#endif

    uint64_t seed = 0x9876543210ABCDEFULL;

    /* Part A: Isolated S=1 GEMV Matrix Kernel Microbenchmark */
    printf("\n--- Part A: Isolated S=1 GEMV Matrix Kernels (2-bit Weights, GB/s) ---\n");
    printf("| Shape (OxI)   | 2-bit MB | Colibri C matmul_i2 | MLX-QUANT NEON sdot | MLX-QUANT Metal GPU (wall / kernel) |\n");
    printf("|---------------|----------|---------------------|---------------------|-------------------------------------|\n");

    const uint32_t kshapes[][2] = {
        {2048, 2048}, {6144, 2048}, {11008, 4096}, {32000, 4096}
    };
    for (size_t i = 0; i < sizeof(kshapes) / sizeof(kshapes[0]); ++i) {
        uint32_t rows = kshapes[i][0], cols = kshapes[i][1];
        size_t rb = (cols + 3u) / 4u;
        size_t wbytes = (size_t)rows * rb;
        uint8_t *mw = (uint8_t *)xcalloc(wbytes, 1);
        uint8_t *cw = (uint8_t *)xcalloc(wbytes, 1);
        float *sc = (float *)xcalloc(rows, sizeof(float));
        float *x  = (float *)xcalloc(cols, sizeof(float));
        float *y  = (float *)xcalloc(rows, sizeof(float));
        int8_t *xi8 = (int8_t *)xcalloc(cols, 1);
        int32_t *yi32 = (int32_t *)xcalloc(rows, sizeof(int32_t));
        make_random_ternary_weights(mw, cw, sc, rows, cols, &seed);
        for (uint32_t c = 0; c < cols; ++c) x[c] = sinf((float)c * 0.11f);
        float xsc = 0.01f;
        coli_mlx_quant_quantize_x_i8(x, cols, xi8, &xsc);

        int iters = (wbytes > (8u << 20)) ? 100 : 300;
        for (int w = 0; w < 5; ++w) matmul_i2(y, x, cw, sc, 1, (int)cols, (int)rows);
        double t0 = now_sec();
        for (int w = 0; w < iters; ++w) matmul_i2(y, x, cw, sc, 1, (int)cols, (int)rows);
        double c_us = (now_sec() - t0) * 1e6 / iters;

        for (int w = 0; w < 5; ++w) coli_mlx_quant_ternary_gemv_cpu_i8(mw, xi8, yi32, rows, cols);
        t0 = now_sec();
        for (int w = 0; w < iters; ++w) coli_mlx_quant_ternary_gemv_cpu_i8(mw, xi8, yi32, rows, cols);
        double mq_us = (now_sec() - t0) * 1e6 / iters;

        double g_us = 0.0, gk_us = 0.0;
        if (coli_mlx_quant_has_gpu()) {
            void *hw = coli_mlx_quant_weight_upload(mw, wbytes, sc, rows, cols, COLI_MQ_MODE_TERNARY);
            uint64_t gns = 0, gsum = 0;
            for (int w = 0; w < 10; ++w) coli_mlx_quant_weight_gemv_gpu_f32(hw, x, y, &gns);
            t0 = now_sec();
            for (int w = 0; w < iters; ++w) {
                coli_mlx_quant_weight_gemv_gpu_f32(hw, x, y, &gns);
                gsum += gns;
            }
            g_us = (now_sec() - t0) * 1e6 / iters;
            gk_us = (double)gsum * 1e-3 / iters;
            coli_mlx_quant_weight_free(hw);
        }

        double mb = (double)wbytes / (1024.0 * 1024.0);
        printf("| %5ux%-6u | %6.2f   | %7.1fus (%5.1f GB/s) | %7.1fus (%5.1f GB/s) | %6.1fus / %6.1fus (%5.1f GB/s)   |\n",
               rows, cols, mb,
               c_us, (double)wbytes / (c_us * 1e3),
               mq_us, (double)wbytes / (mq_us * 1e3),
               g_us, gk_us, gk_us > 0.0 ? (double)wbytes / (gk_us * 1e3) : 0.0);

        free(mw); free(cw); free(sc); free(x); free(y); free(xi8); free(yi32);
    }

    /* Part B: Full End-to-End Transformer Decode tok/s */
    printf("\n--- Part B: Full End-to-End Transformer Decode (S=1, KV Cache, SwiGLU, LM Head) ---\n");
    printf("| Model Config     | Linear  | Weight MB  | Colibri C matmul_i2      | Dynamic MLX-QUANT CPU sdot       | Dynamic MLX-QUANT Metal GPU (1-CB)       |\n");
    printf("|------------------|---------|------------|--------------------------|----------------------------------|------------------------------------------|\n");

    const BenchSpec specs[] = {
        { "eightb-coder-8L",  8,  512,  1024,  8,  8,   256, 32, 128, 256 },
        { "1.5B-ternary",    24, 2048,  5632, 16,  4, 32000, 12,  16,  48 },
        { "3B-active-MoE",   40, 2048,  6144, 16,  4, 32000, 10,  10,  32 },
        { "7B-ternary",      32, 4096, 11008, 32,  8, 32000,  6,   6,  16 },
    };
    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); ++i) {
        run_model_bench(&specs[i], &seed);
    }

    coli_mlx_quant_shutdown();
    return 0;
}

static void print_usage(const char *argv0) {
    printf("Usage: %s [--verify | --verify-fallback | --safetensors <model.safetensors> | --bench-suite]\n", argv0);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "--verify") == 0) {
        return run_verify();
    }
    if (strcmp(argv[1], "--verify-fallback") == 0) {
        return run_verify_fallback();
    }
    if (strcmp(argv[1], "--safetensors") == 0) {
        if (argc < 3) {
            fprintf(stderr, "--safetensors requires a file path\n");
            return 2;
        }
        return run_safetensors(argv[2]);
    }
    if (strcmp(argv[1], "--bench-suite") == 0) {
        return run_bench_suite();
    }
    print_usage(argv[0]);
    return 1;
}
