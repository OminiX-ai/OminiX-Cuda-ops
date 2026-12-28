// SM120 Native CUDA Kernels + cuBLASLt FP8(E4M3)/BF16 GEMM + Tensor-Core WMMA Flash-SDPA
// Compiled with: nvcc -O3 -std=c++17 -arch=sm_120a

#include "qwen_image21_kernels.cuh"
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ominix::img21 {

using namespace nvcuda;

namespace {

constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__global__ void dequant_f32_row_col_bias_to_bf16_kernel(
    const float* __restrict__ y_f32,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias_f32,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int N) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(M) * N;
    if (idx >= tot) return;
    const int m = static_cast<int>(idx / N);
    const int n = static_cast<int>(idx - static_cast<int64_t>(m) * N);
    float val = y_f32[idx] * (scale_x[m] * scale_w[n]);
    if (bias_f32) val += bias_f32[n];
    y_bf16[idx] = __float2bfloat16(val);
}

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ bias,
    int M, int N) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(M) * N;
    if (idx >= tot) return;
    const int n = static_cast<int>(idx % N);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + bias[n]);
}

// 1 CTA (256 threads = 8 warps) per row m in [0..M-1]
__global__ void rmsnorm_adaln_quant_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w_norm,
    const float* __restrict__ mod_table,
    const int* __restrict__ d_step_idx,
    int mod_row_stride,
    int mod_col_offset,
    int prefix_clean_tokens,
    const float* __restrict__ clean_mod_row,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_fp8_storage_t* __restrict__ out_fp8,
    float* __restrict__ out_row_scales,
    int M, int K, float eps,
    bool is_layernorm) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int kNumWarps = 8; // 256 threads

    __shared__ float s_sum[kNumWarps];
    __shared__ float s_sum2[kNumWarps];
    __shared__ float s_amax[kNumWarps];
    __shared__ float s_mean;
    __shared__ float s_rstd;
    __shared__ float s_row_scale;

    const __nv_bfloat16* row_in = x_in + static_cast<int64_t>(m) * K;
    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        float v = __bfloat162float(row_in[c]);
        sum += v;
        sum2 += v * v;
    }
    sum = warp_reduce_sum(sum);
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) {
        s_sum[warp_id] = sum;
        s_sum2[warp_id] = sum2;
    }
    __syncthreads();

    if (warp_id == 0) {
        float b_sum = (lane < kNumWarps) ? s_sum[lane] : 0.0f;
        float b_sum2 = (lane < kNumWarps) ? s_sum2[lane] : 0.0f;
        b_sum = warp_reduce_sum(b_sum);
        b_sum2 = warp_reduce_sum(b_sum2);
        if (lane == 0) {
            float inv_k = 1.0f / static_cast<float>(K);
            if (is_layernorm) {
                float mean = b_sum * inv_k;
                float var = fmaxf(0.0f, b_sum2 * inv_k - mean * mean);
                s_mean = mean;
                s_rstd = rsqrtf(var + eps);
            } else {
                s_mean = 0.0f;
                s_rstd = rsqrtf(b_sum2 * inv_k + eps);
            }
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float rstd = s_rstd;
    const float* mod_ptr = nullptr;
    if (m < prefix_clean_tokens && clean_mod_row != nullptr) {
        mod_ptr = clean_mod_row + mod_col_offset;
    } else if (mod_table != nullptr) {
        int step = (d_step_idx != nullptr) ? (*d_step_idx) : 0;
        mod_ptr = mod_table + static_cast<int64_t>(step) * mod_row_stride + mod_col_offset;
    }

    __nv_bfloat16* row_bf16 = out_bf16 ? (out_bf16 + static_cast<int64_t>(m) * K) : nullptr;
    float local_amax = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        float v = (__bfloat162float(row_in[c]) - mean) * rstd;
        if (w_norm) v *= w_norm[c];
        if (mod_ptr) v *= mod_ptr[c];
        if (row_bf16) row_bf16[c] = __float2bfloat16(v);
        if (out_fp8) local_amax = fmaxf(local_amax, fabsf(v));
    }

    if (out_fp8) {
        local_amax = warp_reduce_max(local_amax);
        if (lane == 0) s_amax[warp_id] = local_amax;
        __syncthreads();
        if (warp_id == 0) {
            float b_max = (lane < kNumWarps) ? s_amax[lane] : 0.0f;
            b_max = warp_reduce_max(b_max);
            if (lane == 0) {
                float sc = (b_max > 0.0f) ? (b_max / kFp8Max) : 1.0f;
                s_row_scale = sc;
                if (out_row_scales) out_row_scales[m] = sc;
            }
        }
        __syncthreads();
        const float inv_sc = 1.0f / s_row_scale;
        __nv_fp8_storage_t* row_fp8 = out_fp8 + static_cast<int64_t>(m) * K;
        for (int c = tid; c < K; c += blockDim.x) {
            float v;
            if (row_bf16) {
                v = __bfloat162float(row_bf16[c]);
            } else {
                v = (__bfloat162float(row_in[c]) - mean) * rstd;
                if (w_norm) v *= w_norm[c];
                if (mod_ptr) v *= mod_ptr[c];
            }
            float q = fminf(fmaxf(v * inv_sc, -kFp8Max), kFp8Max);
            row_fp8[c] = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

__global__ void rmsnorm_gated_residual_kernel(
    __nv_bfloat16* __restrict__ u_inout,
    const __nv_bfloat16* __restrict__ delta_in,
    const float* __restrict__ w_norm2,
    const float* __restrict__ mod_table,
    const int* __restrict__ d_step_idx,
    int mod_row_stride,
    int gate_col_offset,
    int prefix_clean_tokens,
    const float* __restrict__ clean_mod_row,
    int M, int K, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int kNumWarps = 8;

    __shared__ float s_sum2[kNumWarps];
    __shared__ float s_rstd;

    const __nv_bfloat16* d_row = delta_in + static_cast<int64_t>(m) * K;
    __nv_bfloat16* u_row = u_inout + static_cast<int64_t>(m) * K;

    float rstd = 1.0f;
    if (w_norm2 != nullptr) {
        float sum2 = 0.0f;
        for (int c = tid; c < K; c += blockDim.x) {
            float v = __bfloat162float(d_row[c]);
            sum2 += v * v;
        }
        sum2 = warp_reduce_sum(sum2);
        if (lane == 0) s_sum2[warp_id] = sum2;
        __syncthreads();
        if (warp_id == 0) {
            float b_sum2 = (lane < kNumWarps) ? s_sum2[lane] : 0.0f;
            b_sum2 = warp_reduce_sum(b_sum2);
            if (lane == 0) s_rstd = rsqrtf(b_sum2 / static_cast<float>(K) + eps);
        }
        __syncthreads();
        rstd = s_rstd;
    }

    const float* gate_ptr = nullptr;
    if (m < prefix_clean_tokens && clean_mod_row != nullptr) {
        gate_ptr = clean_mod_row + gate_col_offset;
    } else if (mod_table != nullptr) {
        int step = (d_step_idx != nullptr) ? (*d_step_idx) : 0;
        gate_ptr = mod_table + static_cast<int64_t>(step) * mod_row_stride + gate_col_offset;
    }

    for (int c = tid; c < K; c += blockDim.x) {
        float d = __bfloat162float(d_row[c]) * rstd;
        if (w_norm2) d *= w_norm2[c];
        if (gate_ptr) d *= gate_ptr[c];
        float u = __bfloat162float(u_row[c]) + d;
        u_row[c] = __float2bfloat16(u);
    }
}

__global__ void swiglu_quant_kernel(
    const __nv_bfloat16* __restrict__ gu_in,
    __nv_bfloat16* __restrict__ out_bf16,
    __nv_fp8_storage_t* __restrict__ out_fp8,
    float* __restrict__ out_row_scales,
    int M, int INTER) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int kNumWarps = 8;

    __shared__ float s_amax[kNumWarps];
    __shared__ float s_row_scale;

    const __nv_bfloat16* g_row = gu_in + static_cast<int64_t>(m) * (2 * INTER);
    const __nv_bfloat16* u_row = g_row + INTER;
    __nv_bfloat16* o_bf16 = out_bf16 + static_cast<int64_t>(m) * INTER;

    float local_amax = 0.0f;
    for (int c = tid; c < INTER; c += blockDim.x) {
        float g = __bfloat162float(g_row[c]);
        float u = __bfloat162float(u_row[c]);
        float silu_g = g / (1.0f + __expf(-g));
        float val = silu_g * u;
        o_bf16[c] = __float2bfloat16(val);
        if (out_fp8) local_amax = fmaxf(local_amax, fabsf(val));
    }

    if (out_fp8) {
        local_amax = warp_reduce_max(local_amax);
        if (lane == 0) s_amax[warp_id] = local_amax;
        __syncthreads();
        if (warp_id == 0) {
            float b_max = (lane < kNumWarps) ? s_amax[lane] : 0.0f;
            b_max = warp_reduce_max(b_max);
            if (lane == 0) {
                float sc = (b_max > 0.0f) ? (b_max / kFp8Max) : 1.0f;
                s_row_scale = sc;
                if (out_row_scales) out_row_scales[m] = sc;
            }
        }
        __syncthreads();
        const float inv_sc = 1.0f / s_row_scale;
        __nv_fp8_storage_t* o_fp8 = out_fp8 + static_cast<int64_t>(m) * INTER;
        for (int c = tid; c < INTER; c += blockDim.x) {
            float val = __bfloat162float(o_bf16[c]);
            float q = fminf(fmaxf(val * inv_sc, -kFp8Max), kFp8Max);
            o_fp8[c] = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

__global__ void quantize_bf16_rowwise_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_fp8_storage_t* __restrict__ out_fp8,
    float* __restrict__ out_row_scales,
    int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int kNumWarps = 8;
    __shared__ float s_amax[kNumWarps];
    __shared__ float s_sc;

    const __nv_bfloat16* r_in = x_in + static_cast<int64_t>(m) * K;
    float amax = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(r_in[c])));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) s_amax[warp_id] = amax;
    __syncthreads();
    if (warp_id == 0) {
        float b_max = (lane < kNumWarps) ? s_amax[lane] : 0.0f;
        b_max = warp_reduce_max(b_max);
        if (lane == 0) {
            float sc = (b_max > 0.0f) ? (b_max / kFp8Max) : 1.0f;
            s_sc = sc;
            out_row_scales[m] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_sc;
    __nv_fp8_storage_t* r_out = out_fp8 + static_cast<int64_t>(m) * K;
    for (int c = tid; c < K; c += blockDim.x) {
        float q = fminf(fmaxf(__bfloat162float(r_in[c]) * inv_sc, -kFp8Max), kFp8Max);
        r_out[c] = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void gelu_tanh_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void silu_bf16_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    y[i] = __float2bfloat16(v / (1.0f + __expf(-v)));
}

// Grid: (M, Hq + 2*Hkv), Block: 64 threads (1 thread per complex pair / split pair of head_dim=128!)
__global__ void qk_rmsnorm_rope_scatter_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const float* __restrict__ norm_q,
    const float* __restrict__ norm_k,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ q_hm_out,
    __nv_bfloat16* __restrict__ k_cache_out,
    __nv_bfloat16* __restrict__ v_cache_out,
    int M, int Hq, int Hkv,
    int kv_max_seq, int kv_write_offset,
    float eps, bool split_half_rope) {
    const int m = blockIdx.x;
    const int h_all = blockIdx.y;
    const int tid = threadIdx.x; // 0..63
    if (m >= M) return;

    const int total_h = Hq + 2 * Hkv;
    const __nv_bfloat16* head_src = qkv_in + (static_cast<int64_t>(m) * total_h + h_all) * 128;

    if (h_all >= Hq + Hkv) {
        // V head: pure transpose scatter into [Hkv, kv_max_seq, 128]
        const int h_v = h_all - (Hq + Hkv);
        __nv_bfloat16* v_dst = v_cache_out + (static_cast<int64_t>(h_v) * kv_max_seq + (kv_write_offset + m)) * 128;
        v_dst[tid] = head_src[tid];
        v_dst[tid + 64] = head_src[tid + 64];
        return;
    }

    const bool is_q = (h_all < Hq);
    const float* nw = is_q ? norm_q : norm_k;

    int idx0 = split_half_rope ? tid : (2 * tid);
    int idx1 = split_half_rope ? (tid + 64) : (2 * tid + 1);
    float v0 = __bfloat162float(head_src[idx0]);
    float v1 = __bfloat162float(head_src[idx1]);

    if (nw != nullptr) {
        __shared__ float warp_sum[2];
        float sq = v0 * v0 + v1 * v1;
        const int lane = tid & 31;
        const int wid = tid >> 5;
        sq = warp_reduce_sum(sq);
        if (lane == 0) warp_sum[wid] = sq;
        __syncthreads();
        float tot_sq = warp_sum[0] + warp_sum[1];
        float rstd = rsqrtf(tot_sq * (1.0f / 128.0f) + eps);
        v0 = v0 * rstd * nw[idx0];
        v1 = v1 * rstd * nw[idx1];
    }

    if (rope_cos != nullptr && rope_sin != nullptr) {
        float c = rope_cos[static_cast<int64_t>(m) * 64 + tid];
        float s = rope_sin[static_cast<int64_t>(m) * 64 + tid];
        float r0 = v0 * c - v1 * s;
        float r1 = v1 * c + v0 * s;
        v0 = r0;
        v1 = r1;
    }

    __nv_bfloat16* dst = is_q
        ? (q_hm_out + (static_cast<int64_t>(h_all) * M + m) * 128)
        : (k_cache_out + (static_cast<int64_t>(h_all - Hq) * kv_max_seq + (kv_write_offset + m)) * 128);
    dst[idx0] = __float2bfloat16(v0);
    dst[idx1] = __float2bfloat16(v1);
}

__global__ void copy_kv_prefix_slice_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int Hkv, int s_prefix, int src_stride_seq, int dst_stride_seq) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(Hkv) * s_prefix * 128;
    if (idx >= tot) return;
    const int d = static_cast<int>(idx & 127);
    const int64_t tmp = idx >> 7;
    const int s = static_cast<int>(tmp % s_prefix);
    const int h = static_cast<int>(tmp / s_prefix);
    dst[(static_cast<int64_t>(h) * dst_stride_seq + s) * 128 + d] =
        src[(static_cast<int64_t>(h) * src_stride_seq + s) * 128 + d];
}

// ============================================================================
// SM120 Tensor-Core WMMA (16x16x16 BF16 -> FP32) Tiled FlashAttention-2 Kernel
// Br = 64, Bc = 32, D = 128, 4 warps (128 threads) per CTA.
// Static shared memory = ~30 KB (< 48 KB default limit -> 3 CTAs/SM high occupancy!)
// ============================================================================
__global__ __launch_bounds__(128, 3) void flash_sdpa_wmma_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ Q, // [Hq, S_q, 128]
    const __nv_bfloat16* __restrict__ K, // [Hkv, kv_stride_seq, 128]
    const __nv_bfloat16* __restrict__ V, // [Hkv, kv_stride_seq, 128]
    __nv_bfloat16* __restrict__ Out,     // [S_q, Hq * 128] token-major!
    int S_q, int S_kv, int kv_stride_seq,
    int Hq, int Hkv,
    int q_global_offset,
    int s_prefix,
    AttnMaskMode mask_mode,
    bool causal_within_prefix) {
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int D = 128;
    constexpr int kSmemStride = 136; // 128 + 8 BF16 padding (16-byte aligned, bank-conflict free)

    const int q_cta_base = blockIdx.x * Br;
    if (q_cta_base >= S_q) return;
    const int h_q = blockIdx.y;
    const int h_kv = h_q / (Hq / Hkv);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;      // 0..31

    // Union reuses Q staging space for K & V tiles once Q is in warp registers!
    __shared__ union {
        alignas(16) __nv_bfloat16 q_stage[Br * kSmemStride];
        struct {
            alignas(16) __nv_bfloat16 k_tile[Bc * kSmemStride];
            alignas(16) __nv_bfloat16 v_tile[Bc * kSmemStride];
        } kv;
    } u_smem;

    __shared__ alignas(16) float smem_s[4][16 * 32];
    __shared__ alignas(16) __nv_bfloat16 smem_p[4][16 * 32];
    __shared__ float smem_alpha[4][16];
    __shared__ float smem_inv_l[4][16];

    // 1. Cooperative load Q [Br, 128] -> u_smem.q_stage -> load into warp registers q_frag[0..7]
    const __nv_bfloat16* q_head = Q + static_cast<int64_t>(h_q) * S_q * D;
    for (int idx = tid * 2; idx < Br * D; idx += 128 * 2) {
        int r = idx >> 7;
        int c = idx & 127;
        if (q_cta_base + r < S_q) {
            u_smem.q_stage[r * kSmemStride + c]     = q_head[(q_cta_base + r) * D + c];
            u_smem.q_stage[r * kSmemStride + c + 1] = q_head[(q_cta_base + r) * D + c + 1];
        } else {
            u_smem.q_stage[r * kSmemStride + c]     = __float2bfloat16(0.0f);
            u_smem.q_stage[r * kSmemStride + c + 1] = __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[8];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        wmma::load_matrix_sync(q_frag[d], &u_smem.q_stage[(warp_id * 16) * kSmemStride + d * 16], kSmemStride);
        wmma::fill_fragment(o_acc[d], 0.0f);
    }
    __syncthreads();

    // Determine early-exit KV bound for causal / block-causal prefix queries
    int kv_limit = S_kv;
    const int q_max_global = q_global_offset + min(S_q, q_cta_base + Br) - 1;
    if (mask_mode == ATTN_MASK_CAUSAL) {
        kv_limit = min(S_kv, q_max_global + 1);
    } else if (mask_mode == ATTN_MASK_BLOCK_CAUSAL && q_max_global < s_prefix) {
        kv_limit = causal_within_prefix ? min(S_kv, q_max_global + 1) : min(S_kv, s_prefix);
    }

    // 2 lanes per row within each warp: row_in_warp = lane >> 1 (0..15), col_half = lane & 1 (0..1)
    const int row_in_warp = lane >> 1;
    const int col_half = lane & 1;
    const int q_local_row = q_cta_base + warp_id * 16 + row_in_warp;
    const int q_global_row = q_global_offset + q_local_row;
    const float softmax_scale = 0.08838834764831845f; // 1.0f / sqrt(128.0f)

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;

    const __nv_bfloat16* k_head = K + static_cast<int64_t>(h_kv) * kv_stride_seq * D;
    const __nv_bfloat16* v_head = V + static_cast<int64_t>(h_kv) * kv_stride_seq * D;

    for (int kv_base = 0; kv_base < kv_limit; kv_base += Bc) {
        // Load K [32, 128] and V [32, 128] into shared memory
        for (int idx = tid * 2; idx < Bc * D; idx += 128 * 2) {
            int r = idx >> 7;
            int c = idx & 127;
            if (kv_base + r < S_kv) {
                u_smem.kv.k_tile[r * kSmemStride + c]     = k_head[(kv_base + r) * D + c];
                u_smem.kv.k_tile[r * kSmemStride + c + 1] = k_head[(kv_base + r) * D + c + 1];
                u_smem.kv.v_tile[r * kSmemStride + c]     = v_head[(kv_base + r) * D + c];
                u_smem.kv.v_tile[r * kSmemStride + c + 1] = v_head[(kv_base + r) * D + c + 1];
            } else {
                u_smem.kv.k_tile[r * kSmemStride + c]     = __float2bfloat16(0.0f);
                u_smem.kv.k_tile[r * kSmemStride + c + 1] = __float2bfloat16(0.0f);
                u_smem.kv.v_tile[r * kSmemStride + c]     = __float2bfloat16(0.0f);
                u_smem.kv.v_tile[r * kSmemStride + c + 1] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // S [16, 32] = Q_warp [16, 128] @ K_tile^T [128, 32]
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, &u_smem.kv.k_tile[(j * 16) * kSmemStride + d * 16], kSmemStride);
                wmma::mma_sync(s_acc, q_frag[d], k_frag, s_acc);
            }
            wmma::store_matrix_sync(&smem_s[warp_id][j * 16], s_acc, 32, wmma::mem_row_major);
        }
        __syncwarp();

        // Online softmax across 32 cols (16 cols per lane pair)
        float local_max = -1.0e30f;
        float vals[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = col_half * 16 + i;
            const int kv_idx = kv_base + c;
            bool valid = (q_local_row < S_q) && (kv_idx < S_kv);
            if (valid) {
                if (mask_mode == ATTN_MASK_CAUSAL) {
                    valid = (kv_idx <= q_global_row);
                } else if (mask_mode == ATTN_MASK_BLOCK_CAUSAL && q_global_row < s_prefix) {
                    valid = causal_within_prefix ? (kv_idx <= q_global_row) : (kv_idx < s_prefix);
                }
            }
            float s = valid ? (smem_s[warp_id][row_in_warp * 32 + c] * softmax_scale) : -1.0e30f;
            vals[i] = s;
            local_max = fmaxf(local_max, s);
        }
        float row_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
        float m_new = fmaxf(m_prev, row_max);
        float alpha = (m_prev <= -1.0e29f) ? 0.0f : ((m_new == m_prev) ? 1.0f : __expf(m_prev - m_new));

        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = col_half * 16 + i;
            float p = (vals[i] <= -1.0e29f || m_new <= -1.0e29f) ? 0.0f : __expf(vals[i] - m_new);
            local_sum += p;
            smem_p[warp_id][row_in_warp * 32 + c] = __float2bfloat16(p);
        }
        float row_sum = local_sum + __shfl_xor_sync(0xffffffffu, local_sum, 1);
        l_prev = l_prev * alpha + row_sum;
        m_prev = m_new;
        if (col_half == 0) smem_alpha[warp_id][row_in_warp] = alpha;
        __syncwarp();

        // Architecture-independent fast rescale of o_acc[0..7] ONLY when kv_base > 0 && any row updated max
        if (kv_base > 0 && !__all_sync(0xffffffffu, alpha == 1.0f)) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                wmma::store_matrix_sync(&smem_s[warp_id][0],  o_acc[2 * g],     32, wmma::mem_row_major);
                wmma::store_matrix_sync(&smem_s[warp_id][16], o_acc[2 * g + 1], 32, wmma::mem_row_major);
                __syncwarp();
                float a = smem_alpha[warp_id][row_in_warp];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    smem_s[warp_id][row_in_warp * 32 + col_half * 16 + i] *= a;
                }
                __syncwarp();
                wmma::load_matrix_sync(o_acc[2 * g],     &smem_s[warp_id][0],  32, wmma::mem_row_major);
                wmma::load_matrix_sync(o_acc[2 * g + 1], &smem_s[warp_id][16], 32, wmma::mem_row_major);
                __syncwarp();
            }
        }

        // O_acc += P_warp [16, 32] @ V_tile [32, 128]
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag0, p_frag1;
        wmma::load_matrix_sync(p_frag0, &smem_p[warp_id][0],  32);
        wmma::load_matrix_sync(p_frag1, &smem_p[warp_id][16], 32);

        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag0, v_frag1;
            wmma::load_matrix_sync(v_frag0, &u_smem.kv.v_tile[0  * kSmemStride + d * 16], kSmemStride);
            wmma::load_matrix_sync(v_frag1, &u_smem.kv.v_tile[16 * kSmemStride + d * 16], kSmemStride);
            wmma::mma_sync(o_acc[d], p_frag0, v_frag0, o_acc[d]);
            wmma::mma_sync(o_acc[d], p_frag1, v_frag1, o_acc[d]);
        }
        __syncthreads();
    }

    // Final normalization by 1 / l_prev and token-major write to Out [S_q, Hq * 128]
    if (col_half == 0) {
        smem_inv_l[warp_id][row_in_warp] = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    }
    __syncwarp();

    const int64_t out_row_stride = static_cast<int64_t>(Hq) * D;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        wmma::store_matrix_sync(&smem_s[warp_id][0],  o_acc[2 * g],     32, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem_s[warp_id][16], o_acc[2 * g + 1], 32, wmma::mem_row_major);
        __syncwarp();
        if (q_local_row < S_q) {
            float inv_l = smem_inv_l[warp_id][row_in_warp];
            __nv_bfloat16* dst = Out + static_cast<int64_t>(q_local_row) * out_row_stride + h_q * D + g * 32;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int c = col_half * 16 + i;
                dst[c] = __float2bfloat16(smem_s[warp_id][row_in_warp * 32 + c] * inv_l);
            }
        }
        __syncwarp();
    }
}

// Patchify [C, H_lat, W_lat] -> [S_img_pad, p*p*C] matching ZImageTransformer2DModel._patchify_image:
// view(C, H_t, p, W_t, p).permute(1, 3, 2, 4, 0).reshape(H_t * W_t, p * p * C)
__global__ void patchify_nchw_to_seq_bf16_kernel(
    const float* __restrict__ lat_nchw,
    __nv_bfloat16* __restrict__ out,
    int C, int H_lat, int W_lat, int p, int ori_tokens, int s_img_pad, int patch_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= s_img_pad * patch_dim) return;
    int tok = idx / patch_dim;
    int d = idx - tok * patch_dim;
    if (tok >= ori_tokens) tok = ori_tokens - 1; // repeat last token before pad_token overwrite

    const int W_t = W_lat / p;
    const int ht = tok / W_t;
    const int wt = tok - ht * W_t;

    const int c = d % C;
    const int tmp = d / C;
    const int pw = tmp % p;
    const int ph = tmp / p;

    const int y = ht * p + ph;
    const int x = wt * p + pw;
    out[idx] = __float2bfloat16(lat_nchw[(c * H_lat + y) * W_lat + x]);
}

__global__ void overwrite_pad_tokens_bf16_kernel(
    __nv_bfloat16* __restrict__ seq,
    const __nv_bfloat16* __restrict__ pad_tok,
    int ori_len, int pad_total_len, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pad_rows = pad_total_len - ori_len;
    if (pad_rows <= 0 || idx >= pad_rows * D) return;
    const int r = ori_len + (idx / D);
    const int c = idx % D;
    seq[static_cast<int64_t>(r) * D + c] = pad_tok[c];
}

__global__ void unpatchify_and_euler_step_kernel(
    const __nv_bfloat16* __restrict__ model_out,
    float* __restrict__ lat_nchw,
    int row_offset,
    int C, int H_lat, int W_lat, int p, int patch_dim,
    float dt, bool negate_model_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = C * H_lat * W_lat;
    if (idx >= tot) return;

    const int x = idx % W_lat;
    const int tmp = idx / W_lat;
    const int y = tmp % H_lat;
    const int c = tmp / H_lat;

    const int ht = y / p;
    const int ph = y - ht * p;
    const int wt = x / p;
    const int pw = x - wt * p;
    const int W_t = W_lat / p;

    const int tok = row_offset + ht * W_t + wt;
    const int d = (ph * p + pw) * C + c;
    float pred = __bfloat162float(model_out[static_cast<int64_t>(tok) * patch_dim + d]);
    if (negate_model_out) pred = -pred;
    lat_nchw[idx] += dt * pred;
}

// ============================================================================
// VAE Native CUDA Kernels
// ============================================================================
// Grid: num_groups (32 for AutoencoderKL; or H*W for channel-RMSNorm when beta == nullptr && num_groups == 0)
__global__ void groupnorm_act_nchw_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ y_out,
    int C, int HW, int num_groups, float eps, bool apply_silu) {
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const int c_per_g = C / num_groups;
    const int64_t group_elems = static_cast<int64_t>(c_per_g) * HW;
    const int64_t base_off = static_cast<int64_t>(g) * group_elems;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    constexpr int kWarps = 8; // 256 threads
    __shared__ float s_sum[kWarps];
    __shared__ float s_sum2[kWarps];
    __shared__ float s_mean, s_rstd;

    double sum = 0.0, sum2 = 0.0;
    for (int64_t i = tid; i < group_elems; i += blockDim.x) {
        float v = __bfloat162float(x_in[base_off + i]);
        sum += static_cast<double>(v);
        sum2 += static_cast<double>(v) * static_cast<double>(v);
    }
    float fsum = warp_reduce_sum(static_cast<float>(sum));
    float fsum2 = warp_reduce_sum(static_cast<float>(sum2));
    if (lane == 0) { s_sum[wid] = fsum; s_sum2[wid] = fsum2; }
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < kWarps) ? s_sum[lane] : 0.0f;
        float bs2 = (lane < kWarps) ? s_sum2[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        bs2 = warp_reduce_sum(bs2);
        if (lane == 0) {
            float inv_n = 1.0f / static_cast<float>(group_elems);
            float m = bs * inv_n;
            float var = fmaxf(0.0f, bs2 * inv_n - m * m);
            s_mean = m;
            s_rstd = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float rstd = s_rstd;
    const int c_base = g * c_per_g;
    for (int64_t i = tid; i < group_elems; i += blockDim.x) {
        int c = c_base + static_cast<int>(i / HW);
        float v = (__bfloat162float(x_in[base_off + i]) - mean) * rstd;
        v = v * gamma[c] + (beta ? beta[c] : 0.0f);
        if (apply_silu) v = v / (1.0f + __expf(-v));
        y_out[base_off + i] = __float2bfloat16(v);
    }
}

__global__ void pixel_chan_rmsnorm_nchw_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ gamma, // pre-scaled by sqrt(C)
    __nv_bfloat16* __restrict__ y_out,
    int C, int HW, float eps, bool apply_silu) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    if (px >= HW) return;
    float sum2 = 0.0f;
    for (int c = 0; c < C; ++c) {
        float v = __bfloat162float(x_in[static_cast<int64_t>(c) * HW + px]);
        sum2 += v * v;
    }
    float rstd = rsqrtf(sum2 / static_cast<float>(C) + eps);
    for (int c = 0; c < C; ++c) {
        float v = __bfloat162float(x_in[static_cast<int64_t>(c) * HW + px]) * rstd * gamma[c];
        if (apply_silu) v = v / (1.0f + __expf(-v));
        y_out[static_cast<int64_t>(c) * HW + px] = __float2bfloat16(v);
    }
}

__global__ void im2col_strip_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_nchw,
    __nv_bfloat16* __restrict__ col_out,
    int C_in, int H_in, int W_in,
    int k, int stride, int pad_tl,
    int y_out_start, int strip_h_out, int W_out) {
    const int K_col = C_in * k * k;
    const int64_t M_strip = static_cast<int64_t>(strip_h_out) * W_out;
    const int64_t tot = M_strip * K_col;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;

    const int kc = static_cast<int>(idx % K_col);
    const int m = static_cast<int>(idx / K_col);
    const int yo = y_out_start + (m / W_out);
    const int xo = m % W_out;

    const int kw = kc % k;
    const int tmp = kc / k;
    const int kh = tmp % k;
    const int ci = tmp / k;

    const int yi = yo * stride - pad_tl + kh;
    const int xi = xo * stride - pad_tl + kw;
    if (yi >= 0 && yi < H_in && xi >= 0 && xi < W_in) {
        col_out[idx] = x_nchw[(static_cast<int64_t>(ci) * H_in + yi) * W_in + xi];
    } else {
        col_out[idx] = __float2bfloat16(0.0f);
    }
}

__global__ void col2nchw_strip_bias_bf16_kernel(
    const __nv_bfloat16* __restrict__ gemm_out, // [M_strip, C_out]
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_nchw,         // [C_out, H_out, W_out]
    int C_out, int H_out, int W_out,
    int y_out_start, int strip_h_out) {
    const int64_t M_strip = static_cast<int64_t>(strip_h_out) * W_out;
    const int64_t tot = M_strip * C_out;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;

    const int co = static_cast<int>(idx % C_out);
    const int m = static_cast<int>(idx / C_out);
    const int yo = y_out_start + (m / W_out);
    const int xo = m % W_out;

    float v = __bfloat162float(gemm_out[idx]);
    if (bias) v += bias[co];
    y_nchw[(static_cast<int64_t>(co) * H_out + yo) * W_out + xo] = __float2bfloat16(v);
}

__global__ void upsample_nearest2x_nchw_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ y_out,
    int C, int H, int W) {
    const int H2 = 2 * H;
    const int W2 = 2 * W;
    const int64_t tot = static_cast<int64_t>(C) * H2 * W2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const int xo = static_cast<int>(idx % W2);
    const int64_t tmp = idx / W2;
    const int yo = static_cast<int>(tmp % H2);
    const int c = static_cast<int>(tmp / H2);
    y_out[idx] = x_in[(static_cast<int64_t>(c) * H + (yo >> 1)) * W + (xo >> 1)];
}

__global__ void add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void nchw_to_hwc_bf16_kernel(const __nv_bfloat16* __restrict__ nchw, __nv_bfloat16* __restrict__ hwc, int C, int HW) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(C) * HW) return;
    const int c = static_cast<int>(idx % C);
    const int px = static_cast<int>(idx / C);
    hwc[idx] = nchw[static_cast<int64_t>(c) * HW + px];
}

__global__ void hwc_to_nchw_add_bf16_kernel(const __nv_bfloat16* __restrict__ hwc, __nv_bfloat16* __restrict__ nchw_acc, int C, int HW) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(C) * HW) return;
    const int px = static_cast<int>(idx % HW);
    const int c = static_cast<int>(idx / HW);
    float v = __bfloat162float(nchw_acc[idx]) + __bfloat162float(hwc[static_cast<int64_t>(px) * C + c]);
    nchw_acc[idx] = __float2bfloat16(v);
}

__global__ void row_softmax_scale_bf16_kernel(__nv_bfloat16* __restrict__ scores, int rows, int cols, float scale) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    constexpr int kWarps = 8;
    __shared__ float s_buf[kWarps];
    __shared__ float s_max, s_inv_sum;

    __nv_bfloat16* row = scores + static_cast<int64_t>(r) * cols;
    float m = -1.0e30f;
    for (int c = tid; c < cols; c += blockDim.x) {
        m = fmaxf(m, __bfloat162float(row[c]) * scale);
    }
    m = warp_reduce_max(m);
    if (lane == 0) s_buf[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < kWarps) ? s_buf[lane] : -1.0e30f;
        bm = warp_reduce_max(bm);
        if (lane == 0) s_max = bm;
    }
    __syncthreads();

    const float rmax = s_max;
    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        sum += __expf(__bfloat162float(row[c]) * scale - rmax);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_buf[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < kWarps) ? s_buf[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        if (lane == 0) s_inv_sum = (bs > 0.0f) ? (1.0f / bs) : 0.0f;
    }
    __syncthreads();

    const float inv_s = s_inv_sum;
    for (int c = tid; c < cols; c += blockDim.x) {
        float p = __expf(__bfloat162float(row[c]) * scale - rmax) * inv_s;
        row[c] = __float2bfloat16(p);
    }
}

__global__ void vae_pre_decode_latents_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ mean,
    const float* __restrict__ std_v,
    float scaling_factor, float shift_factor,
    __nv_bfloat16* __restrict__ z_out,
    int C, int HW) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(C) * HW) return;
    const int c = static_cast<int>(idx / HW);
    float v = lat[idx];
    if (mean && std_v) {
        v = v * std_v[c] + mean[c];
    } else {
        v = (v / scaling_factor) + shift_factor;
    }
    z_out[idx] = __float2bfloat16(v);
}

__global__ void vae_post_decode_rgb_u8_kernel(
    const __nv_bfloat16* __restrict__ dec_nchw,
    uint8_t* __restrict__ rgb_u8,
    int HW) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    if (px >= HW) return;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = __bfloat162float(dec_nchw[static_cast<int64_t>(c) * HW + px]);
        float u = fminf(fmaxf(v * 0.5f + 0.5f, 0.0f), 1.0f) * 255.0f + 0.5f;
        rgb_u8[px * 3 + c] = static_cast<uint8_t>(u > 255.0f ? 255.0f : u);
    }
}

__global__ void vae_pre_encode_rgb_u8_kernel(
    const uint8_t* __restrict__ rgb_u8,
    __nv_bfloat16* __restrict__ x_nchw,
    int HW) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    if (px >= HW) return;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = (static_cast<float>(rgb_u8[px * 3 + c]) * (1.0f / 255.0f)) * 2.0f - 1.0f;
        x_nchw[static_cast<int64_t>(c) * HW + px] = __float2bfloat16(v);
    }
}

__global__ void vae_post_encode_latents_kernel(
    const __nv_bfloat16* __restrict__ enc_nchw,
    float* __restrict__ lat_out,
    float scaling_factor, float shift_factor,
    int C_lat, int HW_lat) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_lat * HW_lat) return;
    float mean = __bfloat162float(enc_nchw[idx]); // first C_lat channels of [2*C_lat, H, W]
    lat_out[idx] = (mean - shift_factor) * scaling_factor;
}

} // namespace

bool CublasLtRunner::init(void* static_workspace_dev, size_t workspace_bytes, float* d_one_scalar_f32) {
    d_ws_ = static_workspace_dev;
    ws_bytes_ = workspace_bytes;
    d_one_f32_ = d_one_scalar_f32;
    if (cublasLtCreate(&lt_) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasCreate(&blas_) != CUBLAS_STATUS_SUCCESS) return false;
    if (d_ws_ && ws_bytes_ > 0) {
        cublasSetWorkspace(blas_, d_ws_, ws_bytes_);
    }
    return true;
}

void CublasLtRunner::destroy() {
    if (blas_) { cublasDestroy(blas_); blas_ = nullptr; }
    if (lt_) { cublasLtDestroy(lt_); lt_ = nullptr; }
    fp8_algos_.clear();
    fp8_algo_valid_.clear();
}

bool CublasLtRunner::gemm_fp8_per_tok_chan(
    const void* W_fp8,
    const float* d_scale_w,
    const void* X_fp8,
    const float* d_scale_x,
    const float* d_bias_f32,
    float* Y_f32_scratch,
    __nv_bfloat16* Y_bf16,
    int M, int N, int K,
    cudaStream_t stream) {
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32_, sizeof(d_one_f32_));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one_f32_, sizeof(d_one_f32_));

    // Column-major view: A = W_fp8 [K, N], op(A) = [N, K]; B = X_fp8 [K, M], op(B) = [K, M]; D = Y_f32 [N, M]
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F, N, M, N);
    cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_32F, N, M, N);

    AlgoKey key{M, N, K};
    auto it = fp8_algo_valid_.find(key);
    if (it == fp8_algo_valid_.end()) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_));
        cublasLtMatmulHeuristicResult_t heur{};
        int retAlgo = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt_, opDesc, aDesc, bDesc, cDesc, dDesc, pref, 1, &heur, &retAlgo);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs == CUBLAS_STATUS_SUCCESS && retAlgo > 0) {
            fp8_algos_[key] = heur.algo;
            fp8_algo_valid_[key] = true;
        } else {
            fp8_algo_valid_[key] = false;
        }
        it = fp8_algo_valid_.find(key);
    }

    bool ok = false;
    if (it->second) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(
            lt_, opDesc,
            &alpha,
            W_fp8, aDesc,
            X_fp8, bDesc,
            &beta,
            Y_f32_scratch, cDesc,
            Y_f32_scratch, dDesc,
            &fp8_algos_[key],
            d_ws_, ws_bytes_,
            stream);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    }

    cublasLtMatrixLayoutDestroy(dDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    if (!ok) return false;

    const int64_t tot = static_cast<int64_t>(M) * N;
    const int threads = 256;
    const int blocks = static_cast<int>((tot + threads - 1) / threads);
    dequant_f32_row_col_bias_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        Y_f32_scratch, d_scale_x, d_scale_w, d_bias_f32, Y_bf16, M, N);
    return true;
}

bool CublasLtRunner::gemm_bf16(
    const __nv_bfloat16* W_bf16,
    const __nv_bfloat16* X_bf16,
    const float* d_bias_f32,
    __nv_bfloat16* Y_bf16,
    int M, int N, int K,
    cudaStream_t stream) {
    cublasSetStream(blas_, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        blas_,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W_bf16, CUDA_R_16BF, K,
        X_bf16, CUDA_R_16BF, K,
        &beta,
        Y_bf16, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return false;
    if (d_bias_f32) {
        const int64_t tot = static_cast<int64_t>(M) * N;
        const int threads = 256;
        const int blocks = static_cast<int>((tot + threads - 1) / threads);
        add_bias_bf16_kernel<<<blocks, threads, 0, stream>>>(Y_bf16, d_bias_f32, M, N);
    }
    return true;
}

void launch_rmsnorm_adaln_quant(
    const __nv_bfloat16* x_in,
    const float* w_norm_f32,
    const float* d_mod_table,
    const int* d_step_idx,
    int mod_row_stride,
    int mod_col_offset,
    int prefix_clean_tokens,
    const float* d_clean_mod_row,
    __nv_bfloat16* out_bf16,
    void* out_fp8,
    float* out_row_scales,
    int M, int K, float eps,
    bool is_layernorm,
    cudaStream_t stream) {
    if (M <= 0) return;
    rmsnorm_adaln_quant_kernel<<<M, 256, 0, stream>>>(
        x_in, w_norm_f32, d_mod_table, d_step_idx, mod_row_stride, mod_col_offset,
        prefix_clean_tokens, d_clean_mod_row, out_bf16,
        static_cast<__nv_fp8_storage_t*>(out_fp8), out_row_scales, M, K, eps, is_layernorm);
}

void launch_rmsnorm_gated_residual(
    __nv_bfloat16* u_inout,
    const __nv_bfloat16* delta_in,
    const float* w_norm2_f32,
    const float* d_mod_table,
    const int* d_step_idx,
    int mod_row_stride,
    int gate_col_offset,
    int prefix_clean_tokens,
    const float* d_clean_mod_row,
    int M, int K, float eps,
    cudaStream_t stream) {
    if (M <= 0) return;
    rmsnorm_gated_residual_kernel<<<M, 256, 0, stream>>>(
        u_inout, delta_in, w_norm2_f32, d_mod_table, d_step_idx, mod_row_stride,
        gate_col_offset, prefix_clean_tokens, d_clean_mod_row, M, K, eps);
}

void launch_swiglu_quant(
    const __nv_bfloat16* gu_in,
    __nv_bfloat16* out_bf16,
    void* out_fp8,
    float* out_row_scales,
    int M, int INTER,
    cudaStream_t stream) {
    if (M <= 0) return;
    swiglu_quant_kernel<<<M, 256, 0, stream>>>(
        gu_in, out_bf16, static_cast<__nv_fp8_storage_t*>(out_fp8), out_row_scales, M, INTER);
}

void launch_gelu_tanh_bf16(__nv_bfloat16* x_inout, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    int blocks = static_cast<int>((n_elems + 255) / 256);
    gelu_tanh_bf16_kernel<<<blocks, 256, 0, stream>>>(x_inout, n_elems);
}

void launch_silu_bf16(const __nv_bfloat16* x_in, __nv_bfloat16* y_out, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    int blocks = static_cast<int>((n_elems + 255) / 256);
    silu_bf16_kernel<<<blocks, 256, 0, stream>>>(x_in, y_out, n_elems);
}

void launch_quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* x_in,
    void* out_fp8,
    float* out_row_scales,
    int M, int K,
    cudaStream_t stream) {
    if (M <= 0) return;
    quantize_bf16_rowwise_kernel<<<M, 256, 0, stream>>>(
        x_in, static_cast<__nv_fp8_storage_t*>(out_fp8), out_row_scales, M, K);
}

void launch_qk_rmsnorm_rope_scatter(
    const __nv_bfloat16* qkv_in,
    const float* norm_q_f32,
    const float* norm_k_f32,
    const float* rope_cos_f32,
    const float* rope_sin_f32,
    __nv_bfloat16* q_head_major_out,
    __nv_bfloat16* k_cache_out,
    __nv_bfloat16* v_cache_out,
    int M, int Hq, int Hkv,
    int kv_max_seq, int kv_write_offset,
    float eps, bool split_half_rope,
    cudaStream_t stream) {
    if (M <= 0) return;
    dim3 grid(M, Hq + 2 * Hkv, 1);
    qk_rmsnorm_rope_scatter_kernel<<<grid, 64, 0, stream>>>(
        qkv_in, norm_q_f32, norm_k_f32, rope_cos_f32, rope_sin_f32,
        q_head_major_out, k_cache_out, v_cache_out, M, Hq, Hkv,
        kv_max_seq, kv_write_offset, eps, split_half_rope);
}

void launch_copy_kv_prefix_slice(
    const __nv_bfloat16* src_cache,
    __nv_bfloat16* dst_contig,
    int Hkv, int s_prefix, int src_stride_seq, int dst_stride_seq,
    cudaStream_t stream) {
    const int64_t tot = static_cast<int64_t>(Hkv) * s_prefix * 128;
    if (tot <= 0) return;
    int blocks = static_cast<int>((tot + 255) / 256);
    copy_kv_prefix_slice_kernel<<<blocks, 256, 0, stream>>>(
        src_cache, dst_contig, Hkv, s_prefix, src_stride_seq, dst_stride_seq);
}

void launch_flash_sdpa_wmma_bf16(
    const __nv_bfloat16* q_hm,
    const __nv_bfloat16* k_hm,
    const __nv_bfloat16* v_hm,
    __nv_bfloat16* out_tok_major,
    int S_q, int S_kv, int kv_stride_seq,
    int Hq, int Hkv,
    int q_global_offset,
    int s_prefix,
    AttnMaskMode mask_mode,
    bool causal_within_prefix,
    cudaStream_t stream) {
    if (S_q <= 0 || S_kv <= 0) return;
    dim3 grid((S_q + 63) / 64, Hq, 1);
    flash_sdpa_wmma_bf16_d128_kernel<<<grid, 128, 0, stream>>>(
        q_hm, k_hm, v_hm, out_tok_major, S_q, S_kv, kv_stride_seq,
        Hq, Hkv, q_global_offset, s_prefix, mask_mode, causal_within_prefix);
}

void launch_patchify_nchw_to_seq_bf16(
    const float* latents_nchw,
    __nv_bfloat16* patches_out,
    int C, int H_lat, int W_lat, int patch_size, int s_img_pad,
    cudaStream_t stream) {
    const int ori_tokens = (H_lat / patch_size) * (W_lat / patch_size);
    const int patch_dim = patch_size * patch_size * C;
    const int tot = s_img_pad * patch_dim;
    if (tot <= 0) return;
    patchify_nchw_to_seq_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        latents_nchw, patches_out, C, H_lat, W_lat, patch_size, ori_tokens, s_img_pad, patch_dim);
}

void launch_overwrite_pad_tokens_bf16(
    __nv_bfloat16* seq_inout,
    const __nv_bfloat16* pad_tok,
    int ori_len, int pad_total_len, int D,
    cudaStream_t stream) {
    const int pad_rows = pad_total_len - ori_len;
    if (pad_rows <= 0) return;
    const int tot = pad_rows * D;
    overwrite_pad_tokens_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        seq_inout, pad_tok, ori_len, pad_total_len, D);
}

void launch_unpatchify_and_euler_step(
    const __nv_bfloat16* model_out,
    float* latents_nchw_inout,
    int row_offset,
    int C, int H_lat, int W_lat, int patch_size,
    float dt, bool negate_model_out,
    cudaStream_t stream) {
    const int tot = C * H_lat * W_lat;
    const int patch_dim = patch_size * patch_size * C;
    if (tot <= 0) return;
    unpatchify_and_euler_step_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        model_out, latents_nchw_inout, row_offset, C, H_lat, W_lat, patch_size, patch_dim, dt, negate_model_out);
}

void launch_groupnorm_act_nchw_bf16(
    const __nv_bfloat16* x_in,
    const float* gamma_f32,
    const float* beta_f32,
    __nv_bfloat16* y_out,
    int C, int H, int W, int num_groups, float eps, bool apply_silu,
    cudaStream_t stream) {
    const int HW = H * W;
    if (num_groups <= 0) {
        pixel_chan_rmsnorm_nchw_bf16_kernel<<<(HW + 255) / 256, 256, 0, stream>>>(
            x_in, gamma_f32, y_out, C, HW, eps, apply_silu);
    } else {
        groupnorm_act_nchw_bf16_kernel<<<num_groups, 256, 0, stream>>>(
            x_in, gamma_f32, beta_f32, y_out, C, HW, num_groups, eps, apply_silu);
    }
}

void launch_im2col_strip_bf16(
    const __nv_bfloat16* x_nchw,
    __nv_bfloat16* col_out,
    int C_in, int H_in, int W_in,
    int k, int stride, int pad_top_left,
    int y_out_start, int strip_h_out, int W_out,
    cudaStream_t stream) {
    const int64_t tot = static_cast<int64_t>(strip_h_out) * W_out * C_in * k * k;
    if (tot <= 0) return;
    im2col_strip_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        x_nchw, col_out, C_in, H_in, W_in, k, stride, pad_top_left, y_out_start, strip_h_out, W_out);
}

void launch_col2nchw_strip_bias_bf16(
    const __nv_bfloat16* gemm_out,
    const float* bias_f32,
    __nv_bfloat16* y_nchw,
    int C_out, int H_out, int W_out,
    int y_out_start, int strip_h_out,
    cudaStream_t stream) {
    const int64_t tot = static_cast<int64_t>(strip_h_out) * W_out * C_out;
    if (tot <= 0) return;
    col2nchw_strip_bias_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        gemm_out, bias_f32, y_nchw, C_out, H_out, W_out, y_out_start, strip_h_out);
}

void launch_upsample_nearest2x_nchw_bf16(
    const __nv_bfloat16* x_in,
    __nv_bfloat16* y_out,
    int C, int H, int W,
    cudaStream_t stream) {
    const int64_t tot = static_cast<int64_t>(C) * (2 * H) * (2 * W);
    if (tot <= 0) return;
    upsample_nearest2x_nchw_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        x_in, y_out, C, H, W);
}

void launch_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    add_inplace_bf16_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

void launch_nchw_to_hwc_bf16(const __nv_bfloat16* nchw, __nv_bfloat16* hwc, int C, int HW, cudaStream_t stream) {
    const int64_t tot = static_cast<int64_t>(C) * HW;
    nchw_to_hwc_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(nchw, hwc, C, HW);
}

void launch_hwc_to_nchw_add_bf16(const __nv_bfloat16* hwc, __nv_bfloat16* nchw_acc, int C, int HW, cudaStream_t stream) {
    const int64_t tot = static_cast<int64_t>(C) * HW;
    hwc_to_nchw_add_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(hwc, nchw_acc, C, HW);
}

void launch_row_softmax_scale_bf16(__nv_bfloat16* scores, int rows, int cols, float scale, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    row_softmax_scale_bf16_kernel<<<rows, 256, 0, stream>>>(scores, rows, cols, scale);
}

void launch_vae_pre_decode_latents(
    const float* latents_f32,
    const float* mean_f32,
    const float* std_f32,
    float scaling_factor, float shift_factor,
    __nv_bfloat16* z_bf16_out,
    int C, int HW,
    cudaStream_t stream) {
    const int64_t tot = static_cast<int64_t>(C) * HW;
    vae_pre_decode_latents_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        latents_f32, mean_f32, std_f32, scaling_factor, shift_factor, z_bf16_out, C, HW);
}

void launch_vae_post_decode_rgb_u8(
    const __nv_bfloat16* dec_nchw,
    uint8_t* d_rgb_u8,
    int H, int W,
    cudaStream_t stream) {
    const int HW = H * W;
    vae_post_decode_rgb_u8_kernel<<<(HW + 255) / 256, 256, 0, stream>>>(dec_nchw, d_rgb_u8, HW);
}

void launch_vae_pre_encode_rgb_u8(
    const uint8_t* d_rgb_u8,
    __nv_bfloat16* x_nchw_bf16,
    int H, int W,
    cudaStream_t stream) {
    const int HW = H * W;
    vae_pre_encode_rgb_u8_kernel<<<(HW + 255) / 256, 256, 0, stream>>>(d_rgb_u8, x_nchw_bf16, HW);
}

void launch_vae_post_encode_latents(
    const __nv_bfloat16* enc_nchw,
    float* latents_f32_out,
    float scaling_factor, float shift_factor,
    int C_lat, int HW_lat,
    cudaStream_t stream) {
    const int tot = C_lat * HW_lat;
    vae_post_encode_latents_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        enc_nchw, latents_f32_out, scaling_factor, shift_factor, C_lat, HW_lat);
}

} // namespace ominix::img21
