/* Dynamic runtime loader ABI for the external MLX-QUANT Rust/ASM/Metal engine.
 *
 * Mirrors backend_xdna.{h,c}: default colibri builds never link libcoli_mlx_quant
 * and never touch Rust crates or GPU SDKs. Under COLI_MLX_QUANT (or standalone
 * tools like mlx_quant_engine), this header resolves libcoli_mlx_quant.dylib/.so
 * via dlopen/dlsym (or LoadLibraryExA/GetProcAddress on Windows) at runtime.
 */
#ifndef COLIBRI_BACKEND_MLX_QUANT_H
#define COLIBRI_BACKEND_MLX_QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COLI_MLX_QUANT_ABI_VERSION 1u

#define COLI_MQ_DEV_AUTO  0
#define COLI_MQ_DEV_CPU   1
#define COLI_MQ_DEV_METAL 2

#define COLI_MQ_MODE_TERNARY    0
#define COLI_MQ_MODE_COLIBRI_I2 1

typedef enum {
    COLI_MQ_STATE_UNINITIALIZED = 0,
    COLI_MQ_STATE_READY         = 1,
    COLI_MQ_STATE_ABSENT        = 2,
    COLI_MQ_STATE_BAD_ABI       = 3
} ColiMlxQuantState;

/* Initialize dynamic plugin and runtime backend. Returns 1 on success, 0 if absent/failed. */
int  coli_mlx_quant_init(void);
void coli_mlx_quant_shutdown(void);
int  coli_mlx_quant_available(void);
int  coli_mlx_quant_has_gpu(void);
ColiMlxQuantState coli_mlx_quant_state(void);
int  coli_mlx_quant_info(char *buf, size_t cap);
const char *coli_mlx_quant_last_error(void);
const char *coli_mlx_quant_loaded_path(void);

/* Quantization & BITCOS packing helpers */
int coli_mlx_quant_quantize_f32_to_ternary(
    const float *w_f32, uint32_t rows, uint32_t cols,
    uint8_t *w_packed_out, float *row_scales_out);
int coli_mlx_quant_quantize_x_i8(
    const float *x_f32, uint32_t cols, int8_t *x_i8_out, float *x_scale_out);
int coli_mlx_quant_pack_bitcos(
    const uint8_t *w_packed, uint32_t rows, uint32_t cols,
    uint8_t *presence_out, uint8_t *signs_out, size_t signs_cap,
    uint32_t *row_sign_byte_offsets_out, size_t *signs_used_out);

/* Multi-threaded CPU ASM (NEON sdot / AVX-512) & GPU dispatch */
int coli_mlx_quant_ternary_gemv_cpu_i8(
    const uint8_t *w_packed, const int8_t *x_i8, int32_t *y_i32,
    uint32_t rows, uint32_t cols);
int coli_mlx_quant_ternary_gemv_cpu_f32(
    const uint8_t *w_packed, const float *row_scales,
    const float *x_f32, float *y_f32, uint32_t rows, uint32_t cols);
int coli_mlx_quant_colibri_i2_cpu(
    float *y_f32, const float *x_f32, const uint8_t *q2, const float *row_scales,
    uint32_t s_rows, uint32_t cols, uint32_t rows);
int coli_mlx_quant_colibri_i2_auto(
    float *y_f32, const float *x_f32, const uint8_t *q2, const float *row_scales,
    uint32_t s_rows, uint32_t cols, uint32_t rows);
int coli_mlx_quant_bitcos_cpu_i8(
    const uint8_t *presence, const uint8_t *signs, const uint32_t *row_sign_byte_offsets,
    const int8_t *x_i8, int32_t *y_i32, uint32_t rows, uint32_t cols);
int coli_mlx_quant_bitcos_gpu_i8(
    const uint8_t *presence, size_t p_bytes,
    const uint8_t *signs, size_t s_bytes,
    const uint32_t *row_sign_byte_offsets,
    const int8_t *x_i8, int32_t *y_i32,
    uint32_t rows, uint32_t cols, uint64_t *gpu_ns_out);
int coli_mlx_quant_hadamard_wht_16(int32_t *x_i32, uint32_t len);

/* Resident GPU weights & cache */
void *coli_mlx_quant_weight_upload(
    const uint8_t *packed, size_t packed_bytes, const float *row_scales,
    uint32_t rows, uint32_t cols, int mode);
void coli_mlx_quant_weight_free(void *handle);
int  coli_mlx_quant_weight_gemv_gpu_i8(
    const void *handle, const int8_t *x_i8, int32_t *y_i32, uint64_t *gpu_ns_out);
int  coli_mlx_quant_weight_gemv_gpu_f32(
    const void *handle, const float *x_f32, float *y_f32, uint64_t *gpu_ns_out);
void coli_mlx_quant_cache_clear(void);

/* Full Resident Transformer Decode Graph */
void *coli_mlx_quant_model_create(
    uint32_t n_layers, uint32_t d_model, uint32_t ffn_dim,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t vocab_size,
    uint32_t max_seq, int mode);
int coli_mlx_quant_model_set_layer(
    void *handle, uint32_t layer,
    const uint8_t *wq, const float *sq,
    const uint8_t *wk, const float *sk,
    const uint8_t *wv, const float *sv,
    const uint8_t *wo, const float *so,
    const uint8_t *wgate, const float *sgate,
    const uint8_t *wup, const float *sup,
    const uint8_t *wdown, const float *sdown,
    const float *norm_attn, const float *norm_ffn);
int coli_mlx_quant_model_set_lm_head(
    void *handle, const uint8_t *w_lm, const float *s_lm, const float *norm_final);
int coli_mlx_quant_model_decode_step(
    void *handle, const float *x_in_f32, uint32_t pos,
    float *logits_out_f32, int use_gpu, uint64_t *gpu_ns_out);
void coli_mlx_quant_model_destroy(void *handle);

#ifdef __cplusplus
}
#endif

#endif /* COLIBRI_BACKEND_MLX_QUANT_H */
