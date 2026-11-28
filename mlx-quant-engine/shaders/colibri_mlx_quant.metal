// Vectorized Apple Silicon Metal kernels for MLX-QUANT dynamic Colibri engine.
// Supports both exact integer 1.58-bit ternary ({0,1,2} -> {-1,0,+1}), scaled
// float ternary / fused SwiGLU, Colibri fmt=3 ({0,1,2,3} -> {-2,-1,0,+1}),
// and single-command-buffer resident Transformer decode.

#include <metal_stdlib>
using namespace metal;

// Decode 4 MLX-QUANT 2-bit codes packed in the low byte of `b` into {-1, 0, +1}.
// Encoding: 0 -> -1, 1 -> 0, 2 -> +1, 3 -> 0 (invalid sentinel maps to 0).
static inline int4 decode_mlx_ternary4(uint32_t b) {
    uint4 c = uint4(b, b >> 2u, b >> 4u, b >> 6u) & 3u;
    return (1 - int4(c & 1u)) * (int4(c & 2u) - 1);
}

// Decode 4 Colibri fmt=3 2-bit codes packed in the low byte of `b` into {-2, -1, 0, +1}.
static inline int4 decode_colibri_i2_4(uint32_t b) {
    uint4 c = uint4(b, b >> 2u, b >> 4u, b >> 6u) & 3u;
    return int4(c) - 2;
}

// 1. Exact integer 1.58-bit ternary GEMV: y_i32[rows] = W[rows, cols] * x[cols].
//    1 SIMD group (32 lanes) per output row; 4 SIMD groups per threadgroup.
kernel void mq_ternary_2bit_gemv_i8_vec(
    device const uint8_t* w_packed [[buffer(0)]],
    device const int8_t* x [[buffer(1)]],
    device int32_t* y_i32 [[buffer(2)]],
    constant uint32_t& rows [[buffer(3)]],
    constant uint32_t& cols [[buffer(4)]],
    constant uint32_t& row_stride_bytes [[buffer(5)]],
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]],
    uint32_t sg_count [[simdgroups_per_threadgroup]]
) {
    uint32_t row = tgid * sg_count + sg_idx;
    if (row >= rows) {
        return;
    }

    device const uint8_t* row_ptr = w_packed + (size_t(row) * size_t(row_stride_bytes));
    int32_t acc = 0;

    if ((cols & 15u) == 0u && ((ulong(row_ptr) & 3UL) == 0UL) && ((ulong(x) & 3UL) == 0UL)) {
        uint32_t n_words = cols >> 4;
        device const uint32_t* w32 = (device const uint32_t*)row_ptr;
        device const char4* x4 = (device const char4*)x;
        for (uint32_t wi = sg_lane; wi < n_words; wi += 32u) {
            uint32_t word = w32[wi];
            uint32_t c_base = wi << 2;
            int4 s0 = decode_mlx_ternary4(word);
            int4 s1 = decode_mlx_ternary4(word >> 8u);
            int4 s2 = decode_mlx_ternary4(word >> 16u);
            int4 s3 = decode_mlx_ternary4(word >> 24u);
            int4 xv0 = int4(x4[c_base]);
            int4 xv1 = int4(x4[c_base + 1u]);
            int4 xv2 = int4(x4[c_base + 2u]);
            int4 xv3 = int4(x4[c_base + 3u]);
            acc += s0.x * xv0.x + s0.y * xv0.y + s0.z * xv0.z + s0.w * xv0.w;
            acc += s1.x * xv1.x + s1.y * xv1.y + s1.z * xv1.z + s1.w * xv1.w;
            acc += s2.x * xv2.x + s2.y * xv2.y + s2.z * xv2.z + s2.w * xv2.w;
            acc += s3.x * xv3.x + s3.y * xv3.y + s3.z * xv3.z + s3.w * xv3.w;
        }
    } else {
        uint32_t cols_ceil4 = (cols + 3u) >> 2;
        for (uint32_t b = sg_lane; b < cols_ceil4; b += 32u) {
            uint32_t packed = uint32_t(row_ptr[b]);
            uint32_t col_base = b << 2;
            if (col_base + 3u < cols) {
                int4 s = decode_mlx_ternary4(packed);
                acc += s.x * int32_t(x[col_base])
                     + s.y * int32_t(x[col_base + 1u])
                     + s.z * int32_t(x[col_base + 2u])
                     + s.w * int32_t(x[col_base + 3u]);
            } else {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t col = col_base + k;
                    if (col < cols) {
                        uint32_t code = (packed >> (k * 2u)) & 0x03u;
                        int32_t xv = int32_t(x[col]);
                        acc += (code == 2u) ? xv : ((code == 0u) ? -xv : 0);
                    }
                }
            }
        }
    }

    int32_t total = simd_sum(acc);
    if (sg_lane == 0u) {
        y_i32[row] = total;
    }
}

// 2. Scaled float 1.58-bit ternary GEMV: y_f32[row] = (W[row] . x) * row_scales[row].
kernel void mq_ternary_2bit_gemv_f32_vec(
    device const uint8_t* w_packed [[buffer(0)]],
    device const float* row_scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y_out [[buffer(3)]],
    constant uint32_t& rows [[buffer(4)]],
    constant uint32_t& cols [[buffer(5)]],
    constant uint32_t& row_stride_bytes [[buffer(6)]],
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]],
    uint32_t sg_count [[simdgroups_per_threadgroup]]
) {
    uint32_t row = tgid * sg_count + sg_idx;
    if (row >= rows) {
        return;
    }

    device const uint8_t* row_ptr = w_packed + (size_t(row) * size_t(row_stride_bytes));
    float acc = 0.0f;

    if ((cols & 15u) == 0u && ((ulong(row_ptr) & 3UL) == 0UL) && ((ulong(x) & 15UL) == 0UL)) {
        uint32_t n_words = cols >> 4;
        device const uint32_t* w32 = (device const uint32_t*)row_ptr;
        device const float4* x4 = (device const float4*)x;
        for (uint32_t wi = sg_lane; wi < n_words; wi += 32u) {
            uint32_t word = w32[wi];
            uint32_t c_base = wi << 2;
            acc += dot(float4(decode_mlx_ternary4(word)), x4[c_base]);
            acc += dot(float4(decode_mlx_ternary4(word >> 8u)), x4[c_base + 1u]);
            acc += dot(float4(decode_mlx_ternary4(word >> 16u)), x4[c_base + 2u]);
            acc += dot(float4(decode_mlx_ternary4(word >> 24u)), x4[c_base + 3u]);
        }
    } else {
        uint32_t cols_ceil4 = (cols + 3u) >> 2;
        for (uint32_t b = sg_lane; b < cols_ceil4; b += 32u) {
            uint32_t packed = uint32_t(row_ptr[b]);
            uint32_t col_base = b << 2;
            if (col_base + 3u < cols) {
                float4 s = float4(decode_mlx_ternary4(packed));
                acc += s.x * x[col_base]
                     + s.y * x[col_base + 1u]
                     + s.z * x[col_base + 2u]
                     + s.w * x[col_base + 3u];
            } else {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t col = col_base + k;
                    if (col < cols) {
                        uint32_t code = (packed >> (k * 2u)) & 0x03u;
                        float s = (code == 2u) ? 1.0f : ((code == 0u) ? -1.0f : 0.0f);
                        acc += s * x[col];
                    }
                }
            }
        }
    }

    float total = simd_sum(acc);
    if (sg_lane == 0u) {
        float sc = row_scales ? row_scales[row] : 1.0f;
        y_out[row] = total * sc;
    }
}

// 3. Fused 2-bit ternary Gate + Up + SwiGLU:
//    y[row] = silu((W_gate[row] . x) * s_gate[row]) * ((W_up[row] . x) * s_up[row])
kernel void mq_ternary_swiglu_fused_f32(
    device const uint8_t* w_gate [[buffer(0)]],
    device const float* s_gate [[buffer(1)]],
    device const uint8_t* w_up [[buffer(2)]],
    device const float* s_up [[buffer(3)]],
    device const float* x [[buffer(4)]],
    device float* y_out [[buffer(5)]],
    constant uint32_t& rows [[buffer(6)]],
    constant uint32_t& cols [[buffer(7)]],
    constant uint32_t& row_stride_bytes [[buffer(8)]],
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]],
    uint32_t sg_count [[simdgroups_per_threadgroup]]
) {
    uint32_t row = tgid * sg_count + sg_idx;
    if (row >= rows) {
        return;
    }

    size_t row_off = size_t(row) * size_t(row_stride_bytes);
    device const uint8_t* g_ptr = w_gate + row_off;
    device const uint8_t* u_ptr = w_up + row_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((cols & 15u) == 0u && ((ulong(g_ptr) & 3UL) == 0UL) && ((ulong(u_ptr) & 3UL) == 0UL) && ((ulong(x) & 15UL) == 0UL)) {
        uint32_t n_words = cols >> 4;
        device const uint32_t* g32 = (device const uint32_t*)g_ptr;
        device const uint32_t* u32 = (device const uint32_t*)u_ptr;
        device const float4* x4 = (device const float4*)x;
        for (uint32_t wi = sg_lane; wi < n_words; wi += 32u) {
            uint32_t gw = g32[wi];
            uint32_t uw = u32[wi];
            uint32_t c_base = wi << 2;
            float4 xv0 = x4[c_base];
            float4 xv1 = x4[c_base + 1u];
            float4 xv2 = x4[c_base + 2u];
            float4 xv3 = x4[c_base + 3u];
            acc_g += dot(float4(decode_mlx_ternary4(gw)), xv0);
            acc_u += dot(float4(decode_mlx_ternary4(uw)), xv0);
            acc_g += dot(float4(decode_mlx_ternary4(gw >> 8u)), xv1);
            acc_u += dot(float4(decode_mlx_ternary4(uw >> 8u)), xv1);
            acc_g += dot(float4(decode_mlx_ternary4(gw >> 16u)), xv2);
            acc_u += dot(float4(decode_mlx_ternary4(uw >> 16u)), xv2);
            acc_g += dot(float4(decode_mlx_ternary4(gw >> 24u)), xv3);
            acc_u += dot(float4(decode_mlx_ternary4(uw >> 24u)), xv3);
        }
    } else {
        uint32_t cols_ceil4 = (cols + 3u) >> 2;
        for (uint32_t b = sg_lane; b < cols_ceil4; b += 32u) {
            uint32_t gp = uint32_t(g_ptr[b]);
            uint32_t up = uint32_t(u_ptr[b]);
            uint32_t col_base = b << 2;
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t col = col_base + k;
                if (col < cols) {
                    float xv = x[col];
                    uint32_t gc = (gp >> (k * 2u)) & 0x03u;
                    uint32_t uc = (up >> (k * 2u)) & 0x03u;
                    acc_g += ((gc == 2u) ? 1.0f : ((gc == 0u) ? -1.0f : 0.0f)) * xv;
                    acc_u += ((uc == 2u) ? 1.0f : ((uc == 0u) ? -1.0f : 0.0f)) * xv;
                }
            }
        }
    }

    float tg = simd_sum(acc_g);
    float tu = simd_sum(acc_u);
    if (sg_lane == 0u) {
        float g = tg * (s_gate ? s_gate[row] : 1.0f);
        float u = tu * (s_up ? s_up[row] : 1.0f);
        float sig = 1.0f / (1.0f + exp(-g));
        y_out[row] = (g * sig) * u;
    }
}

// 3b. Fused Colibri fmt=3 (int2 {0,1,2,3} -> {-2,-1,0,+1}) Gate + Up + SwiGLU.
kernel void mq_colibri_i2_swiglu_fused_f32(
    device const uint8_t* w_gate [[buffer(0)]],
    device const float* s_gate [[buffer(1)]],
    device const uint8_t* w_up [[buffer(2)]],
    device const float* s_up [[buffer(3)]],
    device const float* x [[buffer(4)]],
    device float* y_out [[buffer(5)]],
    constant uint32_t& rows [[buffer(6)]],
    constant uint32_t& cols [[buffer(7)]],
    constant uint32_t& row_stride_bytes [[buffer(8)]],
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]],
    uint32_t sg_count [[simdgroups_per_threadgroup]]
) {
    uint32_t row = tgid * sg_count + sg_idx;
    if (row >= rows) {
        return;
    }

    size_t row_off = size_t(row) * size_t(row_stride_bytes);
    device const uint8_t* g_ptr = w_gate + row_off;
    device const uint8_t* u_ptr = w_up + row_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((cols & 15u) == 0u && ((ulong(g_ptr) & 3UL) == 0UL) && ((ulong(u_ptr) & 3UL) == 0UL) && ((ulong(x) & 15UL) == 0UL)) {
        uint32_t n_words = cols >> 4;
        device const uint32_t* g32 = (device const uint32_t*)g_ptr;
        device const uint32_t* u32 = (device const uint32_t*)u_ptr;
        device const float4* x4 = (device const float4*)x;
        for (uint32_t wi = sg_lane; wi < n_words; wi += 32u) {
            uint32_t gw = g32[wi];
            uint32_t uw = u32[wi];
            uint32_t c_base = wi << 2;
            float4 xv0 = x4[c_base];
            float4 xv1 = x4[c_base + 1u];
            float4 xv2 = x4[c_base + 2u];
            float4 xv3 = x4[c_base + 3u];
            acc_g += dot(float4(decode_colibri_i2_4(gw)), xv0);
            acc_u += dot(float4(decode_colibri_i2_4(uw)), xv0);
            acc_g += dot(float4(decode_colibri_i2_4(gw >> 8u)), xv1);
            acc_u += dot(float4(decode_colibri_i2_4(uw >> 8u)), xv1);
            acc_g += dot(float4(decode_colibri_i2_4(gw >> 16u)), xv2);
            acc_u += dot(float4(decode_colibri_i2_4(uw >> 16u)), xv2);
            acc_g += dot(float4(decode_colibri_i2_4(gw >> 24u)), xv3);
            acc_u += dot(float4(decode_colibri_i2_4(uw >> 24u)), xv3);
        }
    } else {
        uint32_t cols_ceil4 = (cols + 3u) >> 2;
        for (uint32_t b = sg_lane; b < cols_ceil4; b += 32u) {
            uint32_t gp = uint32_t(g_ptr[b]);
            uint32_t up = uint32_t(u_ptr[b]);
            uint32_t col_base = b << 2;
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t col = col_base + k;
                if (col < cols) {
                    float xv = x[col];
                    int32_t gv = int32_t((gp >> (k * 2u)) & 0x03u) - 2;
                    int32_t uv = int32_t((up >> (k * 2u)) & 0x03u) - 2;
                    acc_g += float(gv) * xv;
                    acc_u += float(uv) * xv;
                }
            }
        }
    }

    float tg = simd_sum(acc_g);
    float tu = simd_sum(acc_u);
    if (sg_lane == 0u) {
        float g = tg * (s_gate ? s_gate[row] : 1.0f);
        float u = tu * (s_up ? s_up[row] : 1.0f);
        float sig = 1.0f / (1.0f + exp(-g));
        y_out[row] = (g * sig) * u;
    }
}

// 4. Colibri fmt=3 (int2 {0,1,2,3} -> {-2,-1,0,+1}) float GEMV with per-row scale.
kernel void mq_colibri_i2_gemv_f32_vec(
    device const uint8_t* w_packed [[buffer(0)]],
    device const float* row_scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y_out [[buffer(3)]],
    constant uint32_t& rows [[buffer(4)]],
    constant uint32_t& cols [[buffer(5)]],
    constant uint32_t& row_stride_bytes [[buffer(6)]],
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]],
    uint32_t sg_count [[simdgroups_per_threadgroup]]
) {
    uint32_t row = tgid * sg_count + sg_idx;
    if (row >= rows) {
        return;
    }

    device const uint8_t* row_ptr = w_packed + (size_t(row) * size_t(row_stride_bytes));
    float acc = 0.0f;

    if ((cols & 15u) == 0u && ((ulong(row_ptr) & 3UL) == 0UL) && ((ulong(x) & 15UL) == 0UL)) {
        uint32_t n_words = cols >> 4;
        device const uint32_t* w32 = (device const uint32_t*)row_ptr;
        device const float4* x4 = (device const float4*)x;
        for (uint32_t wi = sg_lane; wi < n_words; wi += 32u) {
            uint32_t word = w32[wi];
            uint32_t c_base = wi << 2;
            acc += dot(float4(decode_colibri_i2_4(word)), x4[c_base]);
            acc += dot(float4(decode_colibri_i2_4(word >> 8u)), x4[c_base + 1u]);
            acc += dot(float4(decode_colibri_i2_4(word >> 16u)), x4[c_base + 2u]);
            acc += dot(float4(decode_colibri_i2_4(word >> 24u)), x4[c_base + 3u]);
        }
    } else {
        uint32_t cols_ceil4 = (cols + 3u) >> 2;
        for (uint32_t b = sg_lane; b < cols_ceil4; b += 32u) {
            uint32_t packed = uint32_t(row_ptr[b]);
            uint32_t col_base = b << 2;
            if (col_base + 3u < cols) {
                float4 s = float4(decode_colibri_i2_4(packed));
                acc += s.x * x[col_base]
                     + s.y * x[col_base + 1u]
                     + s.z * x[col_base + 2u]
                     + s.w * x[col_base + 3u];
            } else {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t col = col_base + k;
                    if (col < cols) {
                        int32_t wv = int32_t((packed >> (k * 2u)) & 0x03u) - 2;
                        acc += float(wv) * x[col];
                    }
                }
            }
        }
    }

    float total = simd_sum(acc);
    if (sg_lane == 0u) {
        float sc = row_scales ? row_scales[row] : 1.0f;
        y_out[row] = total * sc;
    }
}

// 5. RMSNorm over [D] vector (single threadgroup of <= 256 threads).
kernel void mq_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device float* y_out [[buffer(2)]],
    constant uint32_t& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint32_t tid [[thread_index_in_threadgroup]],
    uint32_t tg_size [[threads_per_threadgroup]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]],
    uint32_t sg_count [[simdgroups_per_threadgroup]]
) {
    float partial = 0.0f;
    for (uint32_t i = tid; i < dim; i += tg_size) {
        float v = x[i];
        partial += v * v;
    }
    float sg_sum = simd_sum(partial);
    threadgroup float shared_sums[32];
    if (sg_lane == 0u && sg_idx < 32u) {
        shared_sums[sg_idx] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0u) {
        float val = (sg_lane < sg_count) ? shared_sums[sg_lane] : 0.0f;
        float tot = simd_sum(val);
        if (sg_lane == 0u) {
            shared_sums[0] = rsqrt(tot / float(dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sums[0];
    for (uint32_t i = tid; i < dim; i += tg_size) {
        float nw = norm_w ? norm_w[i] : 1.0f;
        y_out[i] = x[i] * inv_rms * nw;
    }
}

// 6. In-place residual add: y[i] += a[i].
kernel void mq_residual_add_f32(
    device float* y [[buffer(0)]],
    device const float* a [[buffer(1)]],
    constant uint32_t& n [[buffer(2)]],
    uint32_t gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        y[gid] += a[gid];
    }
}

// 7. RoPE + KV cache store + online-softmax GQA single-token decode attention.
//    Writes K, V into kv caches for `pos`, applies NeoX/LLaMA-style half-split RoPE to Q and K,
//    then computes GQA attention over t in [0..=pos]. Dispatched as 1 simdgroup (32 lanes) per Q head.
kernel void mq_rope_kv_write_f32(
    device float* q [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* k_cache_layer [[buffer(3)]],
    device float* v_cache_layer [[buffer(4)]],
    constant uint32_t& n_heads [[buffer(5)]],
    constant uint32_t& n_kv_heads [[buffer(6)]],
    constant uint32_t& head_dim [[buffer(7)]],
    constant uint32_t& pos [[buffer(8)]],
    uint32_t gid [[thread_position_in_grid]]
) {
    uint32_t half_d = head_dim >> 1;
    uint32_t total_pairs = (n_heads + n_kv_heads) * half_d;
    if (gid >= total_pairs) {
        return;
    }

    uint32_t kv_dim = n_kv_heads * head_dim;
    size_t cache_base = size_t(pos) * size_t(kv_dim);
    uint32_t q_pairs = n_heads * half_d;

    if (gid < q_pairs) {
        uint32_t h = gid / half_d;
        uint32_t j = gid % half_d;
        float freq = 1.0f / pow(10000.0f, float(2u * j) / float(head_dim));
        float angle = float(pos) * freq;
        float cs = cos(angle);
        float sn = sin(angle);
        uint32_t i0 = h * head_dim + j;
        uint32_t i1 = i0 + half_d;
        float v0 = q[i0];
        float v1 = q[i1];
        q[i0] = v0 * cs - v1 * sn;
        q[i1] = v0 * sn + v1 * cs;
    } else {
        uint32_t k_gid = gid - q_pairs;
        uint32_t hk = k_gid / half_d;
        uint32_t j = k_gid % half_d;
        float freq = 1.0f / pow(10000.0f, float(2u * j) / float(head_dim));
        float angle = float(pos) * freq;
        float cs = cos(angle);
        float sn = sin(angle);
        uint32_t i0 = hk * head_dim + j;
        uint32_t i1 = i0 + half_d;
        float k0 = k_in[i0];
        float k1 = k_in[i1];
        k_cache_layer[cache_base + i0] = k0 * cs - k1 * sn;
        k_cache_layer[cache_base + i1] = k0 * sn + k1 * cs;
        v_cache_layer[cache_base + i0] = v_in[i0];
        v_cache_layer[cache_base + i1] = v_in[i1];
    }
}

kernel void mq_gqa_attn_decode_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache_layer [[buffer(1)]],
    device const float* v_cache_layer [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant uint32_t& n_heads [[buffer(4)]],
    constant uint32_t& n_kv_heads [[buffer(5)]],
    constant uint32_t& head_dim [[buffer(6)]],
    constant uint32_t& pos [[buffer(7)]],
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]],
    uint32_t sg_count [[simdgroups_per_threadgroup]]
) {
    uint32_t h = tgid * sg_count + sg_idx;
    if (h >= n_heads) {
        return;
    }

    uint32_t kv_group = (n_kv_heads > 0u) ? max(1u, n_heads / n_kv_heads) : 1u;
    uint32_t hk = min(h / kv_group, n_kv_heads - 1u);
    uint32_t kv_dim = n_kv_heads * head_dim;
    float inv_sqrt_d = rsqrt(float(head_dim));

    device const float* q_h = q + size_t(h) * size_t(head_dim);
    device float* out_h = attn_out + size_t(h) * size_t(head_dim);

    // Each of the 32 lanes owns up to 8 head dimensions (supports head_dim <= 256 in registers).
    float q_reg[8];
    float acc_reg[8];
    uint32_t n_chunks = (head_dim + 31u) >> 5;
    if (n_chunks > 8u) {
        n_chunks = 8u;
    }
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        uint32_t d = sg_lane + (c << 5);
        q_reg[c] = (d < head_dim) ? q_h[d] : 0.0f;
        acc_reg[c] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint32_t t = 0u; t <= pos; ++t) {
        size_t off = size_t(t) * size_t(kv_dim) + size_t(hk) * size_t(head_dim);
        device const float* k_t = k_cache_layer + off;
        device const float* v_t = v_cache_layer + off;

        float partial = 0.0f;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t d = sg_lane + (c << 5);
            if (d < head_dim) {
                partial += q_reg[c] * k_t[d];
            }
        }
        float score = simd_sum(partial) * inv_sqrt_d;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            uint32_t d = sg_lane + (c << 5);
            if (d < head_dim) {
                acc_reg[c] = acc_reg[c] * alpha + beta * v_t[d];
            }
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        uint32_t d = sg_lane + (c << 5);
        if (d < head_dim) {
            out_h[d] = acc_reg[c] * inv_l;
        }
    }
}
