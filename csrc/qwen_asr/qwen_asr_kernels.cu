// SM120 Native CUDA Kernels & cuBLASLt Wrappers for Qwen3-ASR-1.7B (`csrc/qwen_asr/qwen_asr_kernels.cu`)
// Compiled with: nvcc -O3 -std=c++17 -arch=sm_120a -Xcompiler -fPIC

#include "qwen_asr_kernels.cuh"

#include <cmath>
#include <cstdio>

namespace ominix::qwen_asr {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kFp8E4m3Max = 448.0f;
constexpr int kKdnBlockElems = 64;

__device__ __forceinline__ float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ float sortable_u32_to_float(uint32_t s) {
    uint32_t u = (s & 0x80000000u) ? (s ^ 0x80000000u) : (~s);
    return __uint_as_float(u);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// 1. Precompute [201, 400] DFT table
__global__ void init_dft_tables_kernel(float* __restrict__ d_cos, float* __restrict__ d_sin) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 201 * 400) return;
    const int f = idx / 400;
    const int n = idx % 400;
    const float angle = (2.0f * kPi * static_cast<float>(f) * static_cast<float>(n)) / 400.0f;
    d_cos[idx] = cosf(angle);
    d_sin[idx] = sinf(angle);
}

// 2. GPU STFT + Mel Filterbank + Log10 + Sortable Max
__global__ void stft_mel_log10_kernel(
    const float* __restrict__ d_pcm,
    int num_samples,
    int mel_T,
    const float* __restrict__ d_hann,
    const float* __restrict__ d_dft_cos,
    const float* __restrict__ d_dft_sin,
    const float* __restrict__ d_mel_filters, // [201, 128]
    float* __restrict__ d_mel_raw,           // [128, mel_T]
    uint32_t* __restrict__ d_max_sortable) {
    const int t = blockIdx.x;
    if (t >= mel_T) return;
    const int tid = threadIdx.x; // 256 threads

    __shared__ float s_win[400];
    __shared__ float s_pow[201];
    __shared__ float s_wmax[8];

    const int pad = 200;
    const int base_p = t * 160;
    for (int i = tid; i < 400; i += blockDim.x) {
        int p = base_p + i;
        int src_idx = 0;
        if (p < pad) {
            src_idx = pad - p;
            if (src_idx >= num_samples) src_idx = num_samples - 1;
        } else if (p < pad + num_samples) {
            src_idx = p - pad;
        } else {
            int r = p - (pad + num_samples);
            src_idx = num_samples - 2 - r;
            if (src_idx < 0) src_idx = 0;
        }
        s_win[i] = d_pcm[src_idx] * d_hann[i];
    }
    __syncthreads();

    if (tid < 201) {
        const float* c_row = d_dft_cos + tid * 400;
        const float* s_row = d_dft_sin + tid * 400;
        float re = 0.0f;
        float im = 0.0f;
        #pragma unroll 8
        for (int n = 0; n < 400; ++n) {
            float wv = s_win[n];
            re += wv * c_row[n];
            im += wv * s_row[n];
        }
        s_pow[tid] = re * re + im * im;
    }
    __syncthreads();

    float local_lv = -1e30f;
    if (tid < 128) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int f = 0; f < 201; ++f) {
            acc += s_pow[f] * d_mel_filters[f * 128 + tid];
        }
        local_lv = log10f(fmaxf(acc, 1e-10f));
        d_mel_raw[static_cast<size_t>(tid) * mel_T + t] = local_lv;
    }

    float wmax = warp_reduce_max(local_lv);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) s_wmax[wid] = wmax;
    __syncthreads();

    if (wid == 0) {
        float bmax = (lane < 8) ? s_wmax[lane] : -1e30f;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) {
            atomicMax(d_max_sortable, float_to_sortable_u32(bmax));
        }
    }
}

__global__ void mel_norm_to_chunks_bf16_kernel(
    const float* __restrict__ d_mel_raw,     // [128, mel_T]
    const uint32_t* __restrict__ d_max_sortable,
    __nv_bfloat16* __restrict__ d_chunks_out,// [num_chunks, 1, 128, 100]
    int mel_T,
    int num_chunks) {
    const int total = num_chunks * 128 * 100;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int tc = idx % 100;
    const int tmp = idx / 100;
    const int m = tmp % 128;
    const int c = tmp / 128;
    const int gt = c * 100 + tc;

    float out_v = 0.0f;
    if (gt < mel_T) {
        const float gmax = sortable_u32_to_float(d_max_sortable[0]);
        const float clamp_min = gmax - 8.0f;
        const float raw = d_mel_raw[static_cast<size_t>(m) * mel_T + gt];
        out_v = (fmaxf(raw, clamp_min) + 4.0f) * 0.25f;
    }
    d_chunks_out[idx] = __float2bfloat16(out_v);
}

// 3. Direct Conv2d1: [N_c, 1, 128, 100] -> [N_c, 480, 64, 50]
__global__ void conv2d1_1x3x3_s2_p1_gelu_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_in,
    const __nv_bfloat16* __restrict__ d_w, // [480, 9]
    const float* __restrict__ d_b,         // [480]
    __nv_bfloat16* __restrict__ d_out,
    int num_chunks) {
    const int spatial = 64 * 50; // 3200
    const int total = num_chunks * 480 * spatial;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int sp = idx % spatial;
    const int ow = sp % 50;
    const int oh = sp / 50;
    const int tmp = idx / spatial;
    const int oc = tmp % 480;
    const int c = tmp / 480;

    const __nv_bfloat16* in_c = d_in + static_cast<size_t>(c) * (128 * 100);
    const __nv_bfloat16* w_oc = d_w + oc * 9;

    const int ih0 = oh * 2 - 1;
    const int iw0 = ow * 2 - 1;
    float acc = d_b[oc];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = ih0 + kh;
        if (ih >= 0 && ih < 128) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const int iw = iw0 + kw;
                if (iw >= 0 && iw < 100) {
                    acc += __bfloat162float(in_c[ih * 100 + iw]) * __bfloat162float(w_oc[kh * 3 + kw]);
                }
            }
        }
    }
    d_out[idx] = __float2bfloat16(gelu_erf_f32(acc));
}

// 4. Im2col 3x3 s=2 p=1 for Conv2/Conv3
__global__ void im2col_3x3_s2_p1_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_in, // [N_c, C, H, W]
    __nv_bfloat16* __restrict__ d_col,      // [N_c * H_out * W_out, C * 9]
    int num_chunks,
    int C,
    int H,
    int W,
    int H_out,
    int W_out) {
    const int K_col = C * 9;
    const int M_rows = num_chunks * H_out * W_out;
    const int64_t total = static_cast<int64_t>(M_rows) * K_col;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int k = static_cast<int>(idx % K_col);
    const int m = static_cast<int>(idx / K_col);

    const int kw = k % 3;
    const int kh = (k / 3) % 3;
    const int ic = k / 9;

    const int ow = m % W_out;
    const int oh = (m / W_out) % H_out;
    const int c = m / (H_out * W_out);

    const int ih = oh * 2 - 1 + kh;
    const int iw = ow * 2 - 1 + kw;

    __nv_bfloat16 val = __float2bfloat16(0.0f);
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        val = d_in[((static_cast<size_t>(c) * C + ic) * H + ih) * W + iw];
    }
    d_col[idx] = val;
}

__global__ void conv_bias_gelu_to_nchw_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_gemm_out, // [N_c * H_out * W_out, OC]
    const float* __restrict__ d_bias,
    __nv_bfloat16* __restrict__ d_nchw_out,       // [N_c, OC, H_out, W_out]
    int num_chunks,
    int OC,
    int H_out,
    int W_out) {
    const int spatial = H_out * W_out;
    const int64_t total = static_cast<int64_t>(num_chunks) * OC * spatial;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int oc = static_cast<int>(idx % OC);
    const int m = static_cast<int>(idx / OC);
    const int sp = m % spatial;
    const int c = m / spatial;

    float v = __bfloat162float(d_gemm_out[idx]) + d_bias[oc];
    v = gelu_erf_f32(v);
    d_nchw_out[(static_cast<size_t>(c) * OC + oc) * spatial + sp] = __float2bfloat16(v);
}

// Conv3 output [N_c * 16 * 13, 480] -> permuted (0, 3, 1, 2) [N_c * 13, 480 * 16 = 7680]
__global__ void conv3_bias_gelu_permute_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_gemm_out, // [(c * 16 + oh) * 13 + ow, oc]
    const float* __restrict__ d_bias,             // [480]
    __nv_bfloat16* __restrict__ d_flat_out,       // [c * 13 + ow, oc * 16 + oh]
    int num_chunks) {
    const int64_t total = static_cast<int64_t>(num_chunks) * 16 * 13 * 480;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int oc = static_cast<int>(idx % 480);
    const int m = static_cast<int>(idx / 480);
    const int ow = m % 13;
    const int oh = (m / 13) % 16;
    const int c = m / (16 * 13);

    float v = __bfloat162float(d_gemm_out[idx]) + d_bias[oc];
    v = gelu_erf_f32(v);
    const size_t dst_row = static_cast<size_t>(c) * 13 + ow;
    const size_t dst_col = static_cast<size_t>(oc) * 16 + oh;
    d_flat_out[dst_row * 7680 + dst_col] = __float2bfloat16(v);
}

__global__ void pack_audio_frames_pos_emb_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_conv_proj, // [total_chunks * 13, d_model]
    const __nv_bfloat16* __restrict__ d_pos_emb,   // [1500, d_model]
    const int32_t* __restrict__ d_src_chunk,
    const int32_t* __restrict__ d_src_fpos,
    __nv_bfloat16* __restrict__ d_out,
    int total_valid_frames,
    int d_model) {
    const int64_t total = static_cast<int64_t>(total_valid_frames) * d_model;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int d = static_cast<int>(idx % d_model);
    const int f = static_cast<int>(idx / d_model);
    const int c = d_src_chunk[f];
    const int fp = d_src_fpos[f];

    float v = __bfloat162float(d_conv_proj[(static_cast<size_t>(c) * 13 + fp) * d_model + d]) +
              __bfloat162float(d_pos_emb[static_cast<size_t>(fp) * d_model + d]);
    d_out[idx] = __float2bfloat16(v);
}

// 5. LayerNorm (1 block per row, 256 threads)
__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_x,
    const float* __restrict__ d_w,
    const float* __restrict__ d_b,
    __nv_bfloat16* __restrict__ d_y,
    int rows,
    int cols,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x_row = d_x + static_cast<size_t>(row) * cols;
    __nv_bfloat16* y_row = d_y + static_cast<size_t>(row) * cols;

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = __bfloat162float(x_row[c]);
        sum += v;
        sq += v * v;
    }
    sum = warp_reduce_sum(sum);
    sq = warp_reduce_sum(sq);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_sum[wid] = sum;
        s_sq[wid] = sq;
    }
    __syncthreads();

    if (wid == 0) {
        float bsum = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        float bsq = (lane < (blockDim.x >> 5)) ? s_sq[lane] : 0.0f;
        bsum = warp_reduce_sum(bsum);
        bsq = warp_reduce_sum(bsq);
        if (lane == 0) {
            float mean = bsum / static_cast<float>(cols);
            float var = fmaxf(bsq / static_cast<float>(cols) - mean * mean, 0.0f);
            s_mean = mean;
            s_inv_std = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float inv_std = s_inv_std;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = (__bfloat162float(x_row[c]) - mean) * inv_std;
        y_row[c] = __float2bfloat16(v * d_w[c] + d_b[c]);
    }
}

// 6. AudioEncoder Windowed Bidirectional MHA (W <= 128, 16 heads, head_dim=64)
__global__ void audio_window_mha_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_qkv,   // [total_frames, 3072]
    const float* __restrict__ d_qkv_bias,      // [3072]
    const int32_t* __restrict__ d_cu_seqlens,  // [num_windows + 1]
    __nv_bfloat16* __restrict__ d_attn_out) {  // [total_frames, 1024]
    const int win_id = blockIdx.x;
    const int head = blockIdx.y; // 0..15
    const int start = d_cu_seqlens[win_id];
    const int end = d_cu_seqlens[win_id + 1];
    const int W = end - start;
    if (W <= 0) return;

    const int tid = threadIdx.x; // 128 threads = 4 warps
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __nv_bfloat16 s_k[128][64];
    __shared__ __nv_bfloat16 s_v[128][64];

    const int k_col_off = 1024 + head * 64;
    const int v_col_off = 2048 + head * 64;
    const int q_col_off = head * 64;

    // Cooperative load of K and V (+ bias -> BF16, matching PyTorch Linear BF16 output)
    for (int idx = tid; idx < W * 64; idx += blockDim.x) {
        int kj = idx >> 6;
        int d = idx & 63;
        if (kj < 128) {
            const __nv_bfloat16* row = d_qkv + static_cast<size_t>(start + kj) * 3072;
            float kv = __bfloat162float(row[k_col_off + d]) + d_qkv_bias[k_col_off + d];
            float vv = __bfloat162float(row[v_col_off + d]) + d_qkv_bias[v_col_off + d];
            s_k[kj][d] = __float2bfloat16(kv);
            s_v[kj][d] = __float2bfloat16(vv);
        }
    }
    __syncthreads();

    const int d0 = lane * 2;
    const int d1 = lane * 2 + 1;
    const float qb0 = d_qkv_bias[q_col_off + d0];
    const float qb1 = d_qkv_bias[q_col_off + d1];
    constexpr float kScale = 0.125f; // 1 / sqrt(64)

    for (int qi = wid; qi < W; qi += 4) {
        const __nv_bfloat16* qrow = d_qkv + static_cast<size_t>(start + qi) * 3072;
        float q0 = __bfloat162float(__float2bfloat16(__bfloat162float(qrow[q_col_off + d0]) + qb0)) * kScale;
        float q1 = __bfloat162float(__float2bfloat16(__bfloat162float(qrow[q_col_off + d1]) + qb1)) * kScale;

        float m_i = -1e30f;
        float l_i = 0.0f;
        float o0 = 0.0f;
        float o1 = 0.0f;

        const int w_lim = (W <= 128) ? W : 128;
        for (int kj = 0; kj < w_lim; ++kj) {
            float dot = q0 * __bfloat162float(s_k[kj][d0]) + q1 * __bfloat162float(s_k[kj][d1]);
            float score = warp_allreduce_sum(dot);
            float m_new = fmaxf(m_i, score);
            float alpha = expf(m_i - m_new);
            float p = expf(score - m_new);
            l_i = l_i * alpha + p;
            o0 = o0 * alpha + p * __bfloat162float(s_v[kj][d0]);
            o1 = o1 * alpha + p * __bfloat162float(s_v[kj][d1]);
            m_i = m_new;
        }
        __nv_bfloat16* out_row = d_attn_out + static_cast<size_t>(start + qi) * 1024 + head * 64;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        out_row[d0] = __float2bfloat16(o0 * inv_l);
        out_row[d1] = __float2bfloat16(o1 * inv_l);
    }
}

__global__ void bias_gelu_erf_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_in,
    const float* __restrict__ d_bias,
    __nv_bfloat16* __restrict__ d_out,
    int rows,
    int cols) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % cols);
    float v = __bfloat162float(d_in[idx]) + d_bias[c];
    d_out[idx] = __float2bfloat16(gelu_erf_f32(v));
}

__global__ void bias_residual_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_in,
    const __nv_bfloat16* __restrict__ d_residual,
    const float* __restrict__ d_bias,
    __nv_bfloat16* __restrict__ d_out,
    int rows,
    int cols) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % cols);
    float b = d_bias ? d_bias[c] : 0.0f;
    float v = __bfloat162float(d_residual[idx]) + __bfloat162float(d_in[idx]) + b;
    d_out[idx] = __float2bfloat16(v);
}

__global__ void embed_tokens_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_embed_table,
    const int32_t* __restrict__ d_token_ids,
    __nv_bfloat16* __restrict__ d_out,
    int count,
    int hidden_size) {
    const int64_t total = static_cast<int64_t>(count) * hidden_size;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % hidden_size);
    const int i = static_cast<int>(idx / hidden_size);
    int tok = d_token_ids[i];
    if (tok < 0 || tok >= 151936) tok = 0;
    d_out[idx] = d_embed_table[static_cast<size_t>(tok) * hidden_size + d];
}

// 7. Qwen3 RMSNorm (BF16 weight, eps=1e-6)
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_x,
    const __nv_bfloat16* __restrict__ d_w,
    __nv_bfloat16* __restrict__ d_y,
    int rows,
    int cols,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x_row = d_x + static_cast<size_t>(row) * cols;
    __nv_bfloat16* y_row = d_y + static_cast<size_t>(row) * cols;

    __shared__ float s_sq[8];
    __shared__ float s_rms;

    float sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = __bfloat162float(x_row[c]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();

    if (wid == 0) {
        float bsq = (lane < (blockDim.x >> 5)) ? s_sq[lane] : 0.0f;
        bsq = warp_reduce_sum(bsq);
        if (lane == 0) {
            s_rms = rsqrtf(bsq / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    const float rms = s_rms;
    for (int c = tid; c < cols; c += blockDim.x) {
        float normed = __bfloat162float(x_row[c]) * rms;
        // Match HF Qwen3RMSNorm: `(x.float() * rsqrt).to(bf16) * weight`
        float out_v = __bfloat162float(__float2bfloat16(normed)) * __bfloat162float(d_w[c]);
        y_row[c] = __float2bfloat16(out_v);
    }
}

// 8. Fused QK-RMSNorm (head_dim=128) + Qwen3 NeoX RoPE + KV Cache Write
// Grid: (B * S, 24) where head_idx 0..15 = Q heads, 16..23 = K heads (+ writes V head in parallel!)
// Block: 64 threads (2 warps) per 128-dim head!
__global__ void qknorm_rope_kvcache_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_qkv,      // [B, S, 4096]
    const __nv_bfloat16* __restrict__ d_q_norm_w, // [128]
    const __nv_bfloat16* __restrict__ d_k_norm_w, // [128]
    const int32_t* __restrict__ d_base_pos,       // [B]
    __nv_bfloat16* __restrict__ d_q_out,          // [B, S, 16, 128]
    __nv_bfloat16* __restrict__ d_k_cache,        // [max_batch, max_seq, 8, 128]
    __nv_bfloat16* __restrict__ d_v_cache,        // [max_batch, max_seq, 8, 128]
    int B,
    int S,
    int max_seq,
    float eps,
    float rope_theta) {
    const int bs_idx = blockIdx.x;
    if (bs_idx >= B * S) return;
    const int b = bs_idx / S;
    const int s = bs_idx % S;
    const int pos = d_base_pos[b] + s;
    if (pos < 0 || pos >= max_seq) return;

    const int h_idx = blockIdx.y; // 0..23
    const int tid = threadIdx.x;  // 0..63 (tid handles pair (tid, tid + 64)!)

    const __nv_bfloat16* qkv_row = d_qkv + static_cast<size_t>(bs_idx) * 4096;
    const bool is_q = (h_idx < 16);
    const int sub_h = is_q ? h_idx : (h_idx - 16);
    const __nv_bfloat16* src_head = is_q ? (qkv_row + sub_h * 128) : (qkv_row + 2048 + sub_h * 128);
    const __nv_bfloat16* nw = is_q ? d_q_norm_w : d_k_norm_w;

    float v0 = __bfloat162float(src_head[tid]);
    float v1 = __bfloat162float(src_head[tid + 64]);
    float sq = v0 * v0 + v1 * v1;

    __shared__ float s_wsum[2];
    __shared__ float s_rms;
    sq = warp_reduce_sum(sq);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) s_wsum[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        s_rms = rsqrtf((s_wsum[0] + s_wsum[1]) * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    const float rms = s_rms;
    float x0 = __bfloat162float(__float2bfloat16(v0 * rms)) * __bfloat162float(nw[tid]);
    float x1 = __bfloat162float(__float2bfloat16(v1 * rms)) * __bfloat162float(nw[tid + 64]);
    x0 = __bfloat162float(__float2bfloat16(x0));
    x1 = __bfloat162float(__float2bfloat16(x1));

    const float inv_freq = powf(rope_theta, -static_cast<float>(2 * tid) / 128.0f);
    const float angle = static_cast<float>(pos) * inv_freq;
    const float c = cosf(angle);
    const float sn = sinf(angle);

    const float r0 = x0 * c - x1 * sn;
    const float r1 = x1 * c + x0 * sn;

    if (is_q) {
        __nv_bfloat16* q_dst = d_q_out + (static_cast<size_t>(bs_idx) * 16 + sub_h) * 128;
        q_dst[tid] = __float2bfloat16(r0);
        q_dst[tid + 64] = __float2bfloat16(r1);
    } else {
        const size_t kv_off = ((static_cast<size_t>(b) * max_seq + pos) * 8 + sub_h) * 128;
        d_k_cache[kv_off + tid] = __float2bfloat16(r0);
        d_k_cache[kv_off + tid + 64] = __float2bfloat16(r1);

        // Also copy V head [3072 + sub_h * 128] into d_v_cache!
        const __nv_bfloat16* v_src = qkv_row + 3072 + sub_h * 128;
        d_v_cache[kv_off + tid] = v_src[tid];
        d_v_cache[kv_off + tid + 64] = v_src[tid + 64];
    }
}

// 9. Prefill Causal GQA Flash-Tiled Attention (16 Q heads, 8 KV heads, head_dim=128)
__global__ void gqa_prefill_causal_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_q,        // [B, S, 16, 128]
    const __nv_bfloat16* __restrict__ d_k_cache,  // [max_batch, max_seq, 8, 128]
    const __nv_bfloat16* __restrict__ d_v_cache,  // [max_batch, max_seq, 8, 128]
    const int32_t* __restrict__ d_base_pos,       // [B]
    const int32_t* __restrict__ d_valid_s,        // [B] or nullptr
    __nv_bfloat16* __restrict__ d_out,            // [B, S, 2048]
    int B,
    int S,
    int max_seq) {
    const int b = blockIdx.z;
    const int q_head = blockIdx.y; // 0..15
    const int kv_head = q_head >> 1;
    const int s_block = blockIdx.x * 4;
    if (b >= B) return;

    const int valid_s = d_valid_s ? d_valid_s[b] : S;
    if (s_block >= valid_s) return;

    const int tid = threadIdx.x; // 128 threads = 4 warps
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int s = s_block + wid;
    const int base_pos = max(0, d_base_pos[b]);
    const int causal_limit = (s < valid_s) ? min(max_seq, base_pos + s + 1) : 0;
    const int block_max_t = min(max_seq, base_pos + min(s_block + 3, valid_s - 1) + 1);

    __shared__ __nv_bfloat16 s_k[32][128];
    __shared__ __nv_bfloat16 s_v[32][128];

    const int d0 = lane * 4;
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (s < valid_s) {
        const __nv_bfloat16* q_ptr = d_q + ((static_cast<size_t>(b) * S + s) * 16 + q_head) * 128 + d0;
        q0 = __bfloat162float(q_ptr[0]) * kScale;
        q1 = __bfloat162float(q_ptr[1]) * kScale;
        q2 = __bfloat162float(q_ptr[2]) * kScale;
        q3 = __bfloat162float(q_ptr[3]) * kScale;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t_base = 0; t_base < block_max_t; t_base += 32) {
        const int tile_len = min(32, block_max_t - t_base);
        for (int idx = tid; idx < tile_len * 128; idx += 128) {
            int tj = idx >> 7;
            int d = idx & 127;
            const size_t kv_off = ((static_cast<size_t>(b) * max_seq + (t_base + tj)) * 8 + kv_head) * 128 + d;
            s_k[tj][d] = d_k_cache[kv_off];
            s_v[tj][d] = d_v_cache[kv_off];
        }
        __syncthreads();

        if (s < valid_s) {
            const int j_end = min(tile_len, max(0, causal_limit - t_base));
            for (int tj = 0; tj < j_end; ++tj) {
                float dot = q0 * __bfloat162float(s_k[tj][d0 + 0]) +
                            q1 * __bfloat162float(s_k[tj][d0 + 1]) +
                            q2 * __bfloat162float(s_k[tj][d0 + 2]) +
                            q3 * __bfloat162float(s_k[tj][d0 + 3]);
                float score = warp_allreduce_sum(dot);
                float m_new = fmaxf(m_i, score);
                float alpha = expf(m_i - m_new);
                float p = expf(score - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * __bfloat162float(s_v[tj][d0 + 0]);
                o1 = o1 * alpha + p * __bfloat162float(s_v[tj][d0 + 1]);
                o2 = o2 * alpha + p * __bfloat162float(s_v[tj][d0 + 2]);
                o3 = o3 * alpha + p * __bfloat162float(s_v[tj][d0 + 3]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (s < valid_s) {
        __nv_bfloat16* out_ptr = d_out + (static_cast<size_t>(b) * S + s) * 2048 + q_head * 128 + d0;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        out_ptr[0] = __float2bfloat16(o0 * inv_l);
        out_ptr[1] = __float2bfloat16(o1 * inv_l);
        out_ptr[2] = __float2bfloat16(o2 * inv_l);
        out_ptr[3] = __float2bfloat16(o3 * inv_l);
    }
}

// 10. Decode GQA Flash-Split Attention (100% CUDA Graph safe)
// Grid: (16, B), Block: 128 threads (4 warps split KV sequence)
__global__ void gqa_decode_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_q,        // [B, 1, 16, 128]
    const __nv_bfloat16* __restrict__ d_k_cache,  // [max_batch, max_seq, 8, 128]
    const __nv_bfloat16* __restrict__ d_v_cache,  // [max_batch, max_seq, 8, 128]
    const int32_t* __restrict__ d_decode_pos,     // [B]
    __nv_bfloat16* __restrict__ d_out,            // [B, 2048]
    int B,
    int max_seq) {
    const int q_head = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B) return;

    const int kv_head = q_head >> 1;
    const int seq_len = min(max_seq, max(1, d_decode_pos[b] + 1));

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    constexpr float kScale = 0.08838834764831845f;

    const __nv_bfloat16* q_ptr = d_q + (static_cast<size_t>(b) * 16 + q_head) * 128 + d0;
    const float q0 = __bfloat162float(q_ptr[0]) * kScale;
    const float q1 = __bfloat162float(q_ptr[1]) * kScale;
    const float q2 = __bfloat162float(q_ptr[2]) * kScale;
    const float q3 = __bfloat162float(q_ptr[3]) * kScale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = wid; t < seq_len; t += 4) {
        const size_t kv_off = ((static_cast<size_t>(b) * max_seq + t) * 8 + kv_head) * 128 + d0;
        const __nv_bfloat16* kp = d_k_cache + kv_off;
        const __nv_bfloat16* vp = d_v_cache + kv_off;
        float dot = q0 * __bfloat162float(kp[0]) +
                    q1 * __bfloat162float(kp[1]) +
                    q2 * __bfloat162float(kp[2]) +
                    q3 * __bfloat162float(kp[3]);
        float score = warp_allreduce_sum(dot);
        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(vp[0]);
        o1 = o1 * alpha + p * __bfloat162float(vp[1]);
        o2 = o2 * alpha + p * __bfloat162float(vp[2]);
        o3 = o3 * alpha + p * __bfloat162float(vp[3]);
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    s_o[wid][d0 + 0] = o0;
    s_o[wid][d0 + 1] = o1;
    s_o[wid][d0 + 2] = o2;
    s_o[wid][d0 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float l_all = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                float ew = expf(s_m[w] - m_all);
                l_all += s_l[w] * ew;
                r0 += s_o[w][d0 + 0] * ew;
                r1 += s_o[w][d0 + 1] * ew;
                r2 += s_o[w][d0 + 2] * ew;
                r3 += s_o[w][d0 + 3] * ew;
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        __nv_bfloat16* out_ptr = d_out + static_cast<size_t>(b) * 2048 + q_head * 128 + d0;
        out_ptr[0] = __float2bfloat16(r0 * inv_l);
        out_ptr[1] = __float2bfloat16(r1 * inv_l);
        out_ptr[2] = __float2bfloat16(r2 * inv_l);
        out_ptr[3] = __float2bfloat16(r3 * inv_l);
    }
}

// 11. SwiGLU: d_gate_up [rows, 2 * inter] -> d_out [rows, inter]
__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_gate_up,
    __nv_bfloat16* __restrict__ d_out,
    int rows,
    int inter) {
    const int64_t total = static_cast<int64_t>(rows) * inter;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int c = static_cast<int>(idx % inter);
    const int r = static_cast<int>(idx / inter);
    const __nv_bfloat16* row = d_gate_up + static_cast<size_t>(r) * (2 * inter);
    const float g = __bfloat162float(row[c]);
    const float u = __bfloat162float(row[inter + c]);
    const float silu_g = g / (1.0f + expf(-g));
    d_out[idx] = __float2bfloat16(silu_g * u);
}

// 12. SM120 Native FP8 E4M3 Weight x BF16 Activation Warp-Specialized GEMV/GEMM (B = 1..16)
// 128 threads = 4 warps; each warp computes 4 output rows across all B batch items using 128-bit uint4 FP8 loads!
template <int MAX_B>
__global__ void sm120_fp8_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_x,          // [B, K]
    const __nv_fp8_storage_t* __restrict__ d_w_fp8, // [N, K] (16-byte aligned, K multiple of 512)
    const float* __restrict__ d_scale_row,          // [N]
    const __nv_bfloat16* __restrict__ d_residual,   // [B, N] or nullptr
    __nv_bfloat16* __restrict__ d_y,                // [B, N]
    int B,
    int N,
    int K) {
    const int tid = threadIdx.x; // 128 threads
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;   // 0..31
    const int n0 = (blockIdx.x * 4 + wid) * 4; // 16 rows per CTA

    __shared__ __nv_bfloat16 s_x[MAX_B][512];

    float acc[MAX_B][4];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[b][r] = 0.0f;
    }

    for (int k_base = 0; k_base < K; k_base += 512) {
        // Cooperative load of X[0..B-1, k_base .. k_base + 511] into shared memory
        for (int idx = tid; idx < B * 512; idx += 128) {
            int bi = idx >> 9;
            int ki = idx & 511;
            s_x[bi][ki] = (k_base + ki < K)
                              ? d_x[static_cast<size_t>(bi) * K + k_base + ki]
                              : __float2bfloat16(0.0f);
        }
        __syncthreads();

        const int k_lane = lane * 16;
        // Preload X values for this lane into registers across B
        float xv[MAX_B][16];
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    xv[b][j] = __bfloat162float(s_x[b][k_lane + j]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int n = n0 + r;
            if (n < N && (k_base + k_lane + 16 <= K)) {
                const uint4 w_u4 = *reinterpret_cast<const uint4*>(
                    d_w_fp8 + static_cast<size_t>(n) * K + k_base + k_lane);
                const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&w_u4);

                float wf[16];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2(pairs[p], __NV_E4M3);
                    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2r));
                    wf[p * 2 + 0] = f2.x;
                    wf[p * 2 + 1] = f2.y;
                }

                #pragma unroll
                for (int b = 0; b < MAX_B; ++b) {
                    if (b < B) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            s += wf[j] * xv[b][j];
                        }
                        acc[b][r] += s;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int n = n0 + r;
        if (n < N) {
            const float sc = d_scale_row[n];
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B) {
                    float sum = warp_reduce_sum(acc[b][r]);
                    if (lane == 0) {
                        float val = sum * sc;
                        if (d_residual) {
                            val += __bfloat162float(d_residual[static_cast<size_t>(b) * N + n]);
                        }
                        d_y[static_cast<size_t>(b) * N + n] = __float2bfloat16(val);
                    }
                }
            }
        }
    }
}

// 13. Unpack per-row-scaled FP8 E4M3 [N, K] -> BF16 [N, K] (128-bit vectorized)
__global__ void unpack_fp8_rowscale_to_bf16_kernel(
    const __nv_fp8_storage_t* __restrict__ d_w_fp8,
    const float* __restrict__ d_scale_row,
    __nv_bfloat16* __restrict__ d_w_bf16,
    int N,
    int K) {
    const int64_t total_vec8 = (static_cast<int64_t>(N) * K) >> 3; // 8 elements per thread
    const int64_t vidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vidx >= total_vec8) return;

    const int64_t elem_off = vidx << 3;
    const int n = static_cast<int>(elem_off / K);
    const float sc = d_scale_row[n];

    const uint2 u2 = *reinterpret_cast<const uint2*>(d_w_fp8 + elem_off);
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&u2);

    __nv_bfloat162 out_pairs[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2(pairs[p], __NV_E4M3);
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2r));
        out_pairs[p] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    }
    *reinterpret_cast<uint4*>(d_w_bf16 + elem_off) = *reinterpret_cast<const uint4*>(out_pairs);
}

// 14. Dynamic per-tensor BF16 -> FP8 activation quantization
__global__ void act_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_x,
    int total_elems,
    uint32_t* __restrict__ d_amax_u32) {
    float lmax = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_elems; i += gridDim.x * blockDim.x) {
        lmax = fmaxf(lmax, fabsf(__bfloat162float(d_x[i])));
    }
    lmax = warp_reduce_max(lmax);
    if ((threadIdx.x & 31) == 0) {
        atomicMax(d_amax_u32, __float_as_uint(lmax));
    }
}

__global__ void act_quant_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ d_x,
    __nv_fp8_storage_t* __restrict__ d_x_fp8,
    float* __restrict__ d_scale_out,
    const uint32_t* __restrict__ d_amax_u32,
    int total_elems) {
    const float amax = fmaxf(__uint_as_float(d_amax_u32[0]), 1e-12f);
    const float scale = amax / kFp8E4m3Max;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) d_scale_out[0] = scale;
    if (idx < total_elems) {
        float v = fminf(fmaxf(__bfloat162float(d_x[idx]) / scale, -kFp8E4m3Max), kFp8E4m3Max);
        d_x_fp8[idx] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

// 15. Gather last valid prefill hidden state per batch slot
__global__ void gather_last_hidden_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_prefill_h, // [B, S, H]
    const int32_t* __restrict__ d_valid_s,
    __nv_bfloat16* __restrict__ d_last_h,          // [B, H]
    int B,
    int S,
    int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    const int b = idx / H;
    const int d = idx % H;
    const int last_s = d_valid_s ? max(0, min(S - 1, d_valid_s[b] - 1)) : (S - 1);
    d_last_h[idx] = d_prefill_h[(static_cast<size_t>(b) * S + last_s) * H + d];
}

// 16. Two-Stage Greedy ArgMax + Next-Token Embed Lookup + Increment d_decode_pos[b]
// Stage 1: Grid (128, B), Block 256 -> finds top (val, idx) per chunk across vocab_size=151936
__global__ void argmax_stage1_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_logits,
    float* __restrict__ d_block_vals,   // [B, 128]
    int32_t* __restrict__ d_block_idxs, // [B, 128]
    int vocab_size) {
    const int chunk = blockIdx.x; // 0..127
    const int b = blockIdx.y;
    const int tid = threadIdx.x;  // 256

    const __nv_bfloat16* row = d_logits + static_cast<size_t>(b) * vocab_size;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;

    for (int i = chunk * 256 + tid; i < vocab_size; i += 128 * 256) {
        float v = __bfloat162float(row[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_v[wid] = best_v;
        s_i[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        int32_t ix = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, ix, off);
            if ((lane + off < 8) && (ov > v || (ov == v && oi < ix))) {
                v = ov;
                ix = oi;
            }
        }
        if (lane == 0) {
            if (ix < 0 || ix >= vocab_size) ix = 0;
            d_block_vals[b * 128 + chunk] = v;
            d_block_idxs[b * 128 + chunk] = ix;
        }
    }
}

// Stage 2: Grid (B), Block 256 -> final reduction of 128 chunks + embed copy [2048] + pos increment!
__global__ void argmax_stage2_embed_advance_kernel(
    const float* __restrict__ d_block_vals,
    const int32_t* __restrict__ d_block_idxs,
    const __nv_bfloat16* __restrict__ d_embed_table,
    int32_t* __restrict__ d_next_tokens,
    __nv_bfloat16* __restrict__ d_next_hidden,
    int32_t* __restrict__ d_decode_pos,
    int hidden_size,
    int advance_pos) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    __shared__ int32_t s_best_tok;

    float v = (tid < 128) ? d_block_vals[b * 128 + tid] : -3.402823466e+38f;
    int32_t ix = (tid < 128) ? d_block_idxs[b * 128 + tid] : 0;

    if (tid < 128) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, ix, off);
            if (ov > v || (ov == v && oi < ix)) {
                v = ov;
                ix = oi;
            }
        }
        if ((tid & 31) == 0) {
            s_v[tid >> 5] = v;
            s_i[tid >> 5] = ix;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        for (int w = 1; w < 4; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        if (bi < 0 || bi >= 151936) bi = 0;
        s_best_tok = bi;
        d_next_tokens[b] = bi;
        if (advance_pos && d_decode_pos) {
            d_decode_pos[b] += 1;
        }
    }
    __syncthreads();

    const int32_t tok = s_best_tok;
    const __nv_bfloat16* src_emb = d_embed_table + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst_emb = d_next_hidden + static_cast<size_t>(b) * hidden_size;
    for (int d = tid; d < hidden_size; d += blockDim.x) {
        dst_emb[d] = src_emb[d];
    }
}

// 17. Polymorphic KDN Gather/Scatter + SM120 Block-64 BF16 <-> FP8 E4M3 Pack/Unpack
__global__ void gather_kv_prefix_bf16_kernel(
    const __nv_bfloat16* const* __restrict__ d_k_ptrs,
    const __nv_bfloat16* const* __restrict__ d_v_ptrs,
    int batch_slot,
    int start_pos,
    int num_tokens,
    int max_seq,
    __nv_bfloat16* __restrict__ d_flat_out) {
    // Shape: [28, 2, num_tokens, 1024]
    const int64_t per_kv = static_cast<int64_t>(num_tokens) * 1024;
    const int64_t total = 28LL * 2LL * per_kv;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int d = static_cast<int>(idx & 1023);
    const int64_t t_rem = idx >> 10;
    const int t = static_cast<int>(t_rem % num_tokens);
    const int kv_flag = static_cast<int>((t_rem / num_tokens) & 1);
    const int layer = static_cast<int>((t_rem / num_tokens) >> 1);

    const __nv_bfloat16* base = (kv_flag == 0) ? d_k_ptrs[layer] : d_v_ptrs[layer];
    const size_t src_off = (static_cast<size_t>(batch_slot) * max_seq + (start_pos + t)) * 1024 + d;
    d_flat_out[idx] = base[src_off];
}

__global__ void scatter_kv_prefix_bf16_kernel(
    const __nv_bfloat16* __restrict__ d_flat_in,
    __nv_bfloat16* const* __restrict__ d_k_ptrs,
    __nv_bfloat16* const* __restrict__ d_v_ptrs,
    int batch_slot,
    int start_pos,
    int num_tokens,
    int max_seq) {
    const int64_t per_kv = static_cast<int64_t>(num_tokens) * 1024;
    const int64_t total = 28LL * 2LL * per_kv;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int d = static_cast<int>(idx & 1023);
    const int64_t t_rem = idx >> 10;
    const int t = static_cast<int>(t_rem % num_tokens);
    const int kv_flag = static_cast<int>((t_rem / num_tokens) & 1);
    const int layer = static_cast<int>((t_rem / num_tokens) >> 1);

    __nv_bfloat16* base = (kv_flag == 0) ? d_k_ptrs[layer] : d_v_ptrs[layer];
    const size_t dst_off = (static_cast<size_t>(batch_slot) * max_seq + (start_pos + t)) * 1024 + d;
    base[dst_off] = d_flat_in[idx];
}

__global__ void kdn_pack_bf16_to_fp8_e4m3_block64_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_storage_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int64_t total_elems) {
    const int64_t group_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x; // 0..63
    const int64_t idx = group_id * kKdnBlockElems + lane;
    const int64_t num_groups = (total_elems + kKdnBlockElems - 1) / kKdnBlockElems;
    const bool valid_group = (group_id < num_groups);

    __shared__ float warp_max[4][2];

    float val = (valid_group && idx < total_elems) ? __bfloat162float(src[idx]) : 0.0f;
    float aval = fabsf(val);

    const int sub_lane = lane & 31;
    const int warp_id = lane >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        aval = fmaxf(aval, __shfl_xor_sync(0xffffffffu, aval, offset));
    }
    if (sub_lane == 0) warp_max[threadIdx.y][warp_id] = aval;
    __syncthreads();
    if (!valid_group) return;

    const float amax = fmaxf(warp_max[threadIdx.y][0], warp_max[threadIdx.y][1]);
    const float scale = (amax > 0.0f) ? (amax / kFp8E4m3Max) : 1.0f;
    if (lane == 0) dst_scales[group_id] = scale;
    if (idx < total_elems) {
        const float scaled = fminf(fmaxf(val / scale, -kFp8E4m3Max), kFp8E4m3Max);
        dst_fp8[idx] = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void kdn_unpack_fp8_e4m3_block64_to_bf16_kernel(
    const __nv_fp8_storage_t* __restrict__ src_fp8,
    const float* __restrict__ src_scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const float scale = src_scales[idx / kKdnBlockElems];
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(src_fp8[idx], __NV_E4M3);
    const float restored = __half2float(*reinterpret_cast<const __half*>(&hr)) * scale;
    dst_bf16[idx] = __float2bfloat16(restored);
}

} // namespace

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

void launch_init_dft_tables(float* d_cos, float* d_sin, cudaStream_t stream) {
    const int total = 201 * 400;
    init_dft_tables_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_cos, d_sin);
}

void launch_stft_mel_chunk_bf16(
    const float* d_pcm,
    int num_samples,
    int mel_T,
    int num_chunks,
    const float* d_hann,
    const float* d_dft_cos,
    const float* d_dft_sin,
    const float* d_mel_filters,
    float* d_mel_raw,
    uint32_t* d_max_sortable,
    __nv_bfloat16* d_chunks_out,
    cudaStream_t stream) {
    cudaMemsetAsync(d_max_sortable, 0, sizeof(uint32_t), stream);
    stft_mel_log10_kernel<<<mel_T, 256, 0, stream>>>(
        d_pcm, num_samples, mel_T, d_hann, d_dft_cos, d_dft_sin, d_mel_filters, d_mel_raw, d_max_sortable);
    const int total_chunk_elems = num_chunks * 128 * 100;
    mel_norm_to_chunks_bf16_kernel<<<(total_chunk_elems + 255) / 256, 256, 0, stream>>>(
        d_mel_raw, d_max_sortable, d_chunks_out, mel_T, num_chunks);
}

void launch_conv2d1_gelu_bf16(
    const __nv_bfloat16* d_in,
    const __nv_bfloat16* d_w,
    const float* d_b,
    __nv_bfloat16* d_out,
    int num_chunks,
    cudaStream_t stream) {
    const int total = num_chunks * 480 * 64 * 50;
    conv2d1_1x3x3_s2_p1_gelu_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        d_in, d_w, d_b, d_out, num_chunks);
}

void launch_im2col_3x3_s2_p1_bf16(
    const __nv_bfloat16* d_in,
    __nv_bfloat16* d_col,
    int num_chunks,
    int C,
    int H,
    int W,
    int H_out,
    int W_out,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(num_chunks) * H_out * W_out * C * 9;
    im2col_3x3_s2_p1_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_in, d_col, num_chunks, C, H, W, H_out, W_out);
}

void launch_conv_bias_gelu_to_nchw_bf16(
    const __nv_bfloat16* d_gemm_out,
    const float* d_bias,
    __nv_bfloat16* d_nchw_out,
    int num_chunks,
    int OC,
    int H_out,
    int W_out,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(num_chunks) * OC * H_out * W_out;
    conv_bias_gelu_to_nchw_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_gemm_out, d_bias, d_nchw_out, num_chunks, OC, H_out, W_out);
}

void launch_conv3_bias_gelu_permute_bf16(
    const __nv_bfloat16* d_gemm_out,
    const float* d_bias,
    __nv_bfloat16* d_flat_out,
    int num_chunks,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(num_chunks) * 16 * 13 * 480;
    conv3_bias_gelu_permute_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_gemm_out, d_bias, d_flat_out, num_chunks);
}

void launch_pack_audio_frames_pos_emb_bf16(
    const __nv_bfloat16* d_conv_proj,
    const __nv_bfloat16* d_pos_emb,
    const int32_t* d_src_chunk,
    const int32_t* d_src_fpos,
    __nv_bfloat16* d_out,
    int total_valid_frames,
    int d_model,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(total_valid_frames) * d_model;
    pack_audio_frames_pos_emb_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_conv_proj, d_pos_emb, d_src_chunk, d_src_fpos, d_out, total_valid_frames, d_model);
}

void launch_layernorm_bf16(
    const __nv_bfloat16* d_x,
    const float* d_w,
    const float* d_b,
    __nv_bfloat16* d_y,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0) return;
    layernorm_bf16_kernel<<<rows, 256, 0, stream>>>(d_x, d_w, d_b, d_y, rows, cols, eps);
}

void launch_audio_window_mha_bf16(
    const __nv_bfloat16* d_qkv,
    const float* d_qkv_bias,
    const int32_t* d_cu_seqlens,
    __nv_bfloat16* d_attn_out,
    int num_windows,
    cudaStream_t stream) {
    if (num_windows <= 0) return;
    dim3 grid(num_windows, 16, 1);
    audio_window_mha_bf16_kernel<<<grid, 128, 0, stream>>>(d_qkv, d_qkv_bias, d_cu_seqlens, d_attn_out);
}

void launch_bias_gelu_erf_bf16(
    const __nv_bfloat16* d_in,
    const float* d_bias,
    __nv_bfloat16* d_out,
    int rows,
    int cols,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    bias_gelu_erf_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_in, d_bias, d_out, rows, cols);
}

void launch_bias_residual_add_bf16(
    const __nv_bfloat16* d_in,
    const __nv_bfloat16* d_residual,
    const float* d_bias,
    __nv_bfloat16* d_out,
    int rows,
    int cols,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    bias_residual_add_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_in, d_residual, d_bias, d_out, rows, cols);
}

void launch_embed_tokens_bf16(
    const __nv_bfloat16* d_embed_table,
    const int32_t* d_token_ids,
    __nv_bfloat16* d_out,
    int count,
    int hidden_size,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(count) * hidden_size;
    if (total <= 0) return;
    embed_tokens_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_embed_table, d_token_ids, d_out, count, hidden_size);
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    __nv_bfloat16* d_y,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0) return;
    rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(d_x, d_w, d_y, rows, cols, eps);
}

void launch_qknorm_rope_kvcache_bf16(
    const __nv_bfloat16* d_qkv,
    const __nv_bfloat16* d_q_norm_w,
    const __nv_bfloat16* d_k_norm_w,
    const int32_t* d_base_pos,
    __nv_bfloat16* d_q_out,
    __nv_bfloat16* d_k_cache,
    __nv_bfloat16* d_v_cache,
    int B,
    int S,
    int max_seq,
    float eps,
    float rope_theta,
    cudaStream_t stream) {
    if (B * S <= 0) return;
    dim3 grid(B * S, 24, 1);
    qknorm_rope_kvcache_bf16_kernel<<<grid, 64, 0, stream>>>(
        d_qkv, d_q_norm_w, d_k_norm_w, d_base_pos, d_q_out, d_k_cache, d_v_cache,
        B, S, max_seq, eps, rope_theta);
}

void launch_gqa_prefill_causal_attn_bf16(
    const __nv_bfloat16* d_q,
    const __nv_bfloat16* d_k_cache,
    const __nv_bfloat16* d_v_cache,
    const int32_t* d_base_pos,
    const int32_t* d_valid_s,
    __nv_bfloat16* d_out,
    int B,
    int S,
    int max_seq,
    cudaStream_t stream) {
    if (B <= 0 || S <= 0) return;
    dim3 grid((S + 3) / 4, 16, B);
    gqa_prefill_causal_attn_bf16_kernel<<<grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_base_pos, d_valid_s, d_out, B, S, max_seq);
}

void launch_gqa_decode_attn_bf16(
    const __nv_bfloat16* d_q,
    const __nv_bfloat16* d_k_cache,
    const __nv_bfloat16* d_v_cache,
    const int32_t* d_decode_pos,
    __nv_bfloat16* d_out,
    int B,
    int max_seq,
    cudaStream_t stream) {
    if (B <= 0) return;
    dim3 grid(16, B, 1);
    gqa_decode_attn_bf16_kernel<<<grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_decode_pos, d_out, B, max_seq);
}

void launch_swiglu_bf16(
    const __nv_bfloat16* d_gate_up,
    __nv_bfloat16* d_out,
    int rows,
    int inter_size,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * inter_size;
    if (total <= 0) return;
    swiglu_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_gate_up, d_out, rows, inter_size);
}

void launch_sm120_fp8_gemv_bf16(
    const __nv_bfloat16* d_x,
    const __nv_fp8_storage_t* d_w_fp8,
    const float* d_scale_row,
    const __nv_bfloat16* d_residual,
    __nv_bfloat16* d_y,
    int B,
    int N,
    int K,
    cudaStream_t stream) {
    const unsigned int blocks = static_cast<unsigned int>((N + 15) / 16);
    if (B <= 1) {
        sm120_fp8_gemv_bf16_kernel<1><<<blocks, 128, 0, stream>>>(d_x, d_w_fp8, d_scale_row, d_residual, d_y, B, N, K);
    } else if (B <= 2) {
        sm120_fp8_gemv_bf16_kernel<2><<<blocks, 128, 0, stream>>>(d_x, d_w_fp8, d_scale_row, d_residual, d_y, B, N, K);
    } else if (B <= 4) {
        sm120_fp8_gemv_bf16_kernel<4><<<blocks, 128, 0, stream>>>(d_x, d_w_fp8, d_scale_row, d_residual, d_y, B, N, K);
    } else if (B <= 8) {
        sm120_fp8_gemv_bf16_kernel<8><<<blocks, 128, 0, stream>>>(d_x, d_w_fp8, d_scale_row, d_residual, d_y, B, N, K);
    } else {
        sm120_fp8_gemv_bf16_kernel<16><<<blocks, 128, 0, stream>>>(d_x, d_w_fp8, d_scale_row, d_residual, d_y, B, N, K);
    }
}

void launch_unpack_fp8_rowscale_to_bf16(
    const __nv_fp8_storage_t* d_w_fp8,
    const float* d_scale_row,
    __nv_bfloat16* d_w_bf16,
    int N,
    int K,
    cudaStream_t stream) {
    const int64_t total_vec8 = (static_cast<int64_t>(N) * K) >> 3;
    unpack_fp8_rowscale_to_bf16_kernel<<<static_cast<unsigned int>((total_vec8 + 255) / 256), 256, 0, stream>>>(
        d_w_fp8, d_scale_row, d_w_bf16, N, K);
}

void launch_quantize_act_bf16_to_fp8_tensor(
    const __nv_bfloat16* d_x,
    __nv_fp8_storage_t* d_x_fp8,
    float* d_scale_out,
    int total_elems,
    uint32_t* d_amax_scratch,
    cudaStream_t stream) {
    cudaMemsetAsync(d_amax_scratch, 0, sizeof(uint32_t), stream);
    act_amax_bf16_kernel<<<min(256, (total_elems + 255) / 256), 256, 0, stream>>>(d_x, total_elems, d_amax_scratch);
    act_quant_bf16_to_fp8_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
        d_x, d_x_fp8, d_scale_out, d_amax_scratch, total_elems);
}

cudaError_t cublaslt_gemm_bf16(
    cublasLtHandle_t lt_handle,
    void* d_workspace,
    size_t workspace_bytes,
    const __nv_bfloat16* d_x, // [M, K] row-major
    const __nv_bfloat16* d_w, // [N, K] row-major
    __nv_bfloat16* d_y,       // [M, N] row-major
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return cudaSuccess;

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;

    if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        return cudaErrorInitializationError;
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));

    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);

    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        st = cublasLtMatmul(
            lt_handle, op_desc,
            &alpha,
            d_w, a_desc,
            d_x, b_desc,
            &beta,
            d_y, c_desc,
            d_y, c_desc,
            &heur.algo,
            d_workspace,
            workspace_bytes,
            stream);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op_desc);

    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorLaunchFailure;
}

void launch_gather_last_hidden_bf16(
    const __nv_bfloat16* d_prefill_h,
    const int32_t* d_valid_s,
    __nv_bfloat16* d_last_h,
    int B,
    int S,
    int H,
    cudaStream_t stream) {
    const int total = B * H;
    gather_last_hidden_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        d_prefill_h, d_valid_s, d_last_h, B, S, H);
}

void launch_argmax_embed_advance_pos(
    const __nv_bfloat16* d_logits,
    const __nv_bfloat16* d_embed_table,
    int32_t* d_next_tokens,
    __nv_bfloat16* d_next_hidden,
    int32_t* d_decode_pos,
    float* d_block_vals,
    int32_t* d_block_idxs,
    int B,
    int vocab_size,
    int hidden_size,
    int advance_pos,
    cudaStream_t stream) {
    dim3 g1(128, B, 1);
    argmax_stage1_bf16_kernel<<<g1, 256, 0, stream>>>(d_logits, d_block_vals, d_block_idxs, vocab_size);
    argmax_stage2_embed_advance_kernel<<<B, 256, 0, stream>>>(
        d_block_vals, d_block_idxs, d_embed_table, d_next_tokens, d_next_hidden, d_decode_pos, hidden_size, advance_pos);
}

void launch_gather_kv_prefix_bf16(
    const __nv_bfloat16* const* d_k_ptrs,
    const __nv_bfloat16* const* d_v_ptrs,
    int batch_slot,
    int start_pos,
    int num_tokens,
    int max_seq,
    __nv_bfloat16* d_flat_out,
    cudaStream_t stream) {
    const int64_t total = 28LL * 2LL * num_tokens * 1024LL;
    if (total <= 0) return;
    gather_kv_prefix_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_k_ptrs, d_v_ptrs, batch_slot, start_pos, num_tokens, max_seq, d_flat_out);
}

void launch_scatter_kv_prefix_bf16(
    const __nv_bfloat16* d_flat_in,
    __nv_bfloat16* const* d_k_ptrs,
    __nv_bfloat16* const* d_v_ptrs,
    int batch_slot,
    int start_pos,
    int num_tokens,
    int max_seq,
    cudaStream_t stream) {
    const int64_t total = 28LL * 2LL * num_tokens * 1024LL;
    if (total <= 0) return;
    scatter_kv_prefix_bf16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
        d_flat_in, d_k_ptrs, d_v_ptrs, batch_slot, start_pos, num_tokens, max_seq);
}

cudaError_t launch_kdn_pack_bf16_to_fp8_block64(
    const __nv_bfloat16* d_src_bf16,
    __nv_fp8_storage_t* d_dst_fp8,
    float* d_dst_scales,
    int64_t total_elems,
    cudaStream_t stream) {
    const int64_t num_groups = (total_elems + kKdnBlockElems - 1) / kKdnBlockElems;
    dim3 block(64, 4, 1);
    dim3 grid(static_cast<unsigned int>((num_groups + 3) / 4), 1, 1);
    kdn_pack_bf16_to_fp8_e4m3_block64_kernel<<<grid, block, 0, stream>>>(
        d_src_bf16, d_dst_fp8, d_dst_scales, total_elems);
    return cudaGetLastError();
}

cudaError_t launch_kdn_unpack_fp8_block64_to_bf16(
    const __nv_fp8_storage_t* d_src_fp8,
    const float* d_src_scales,
    __nv_bfloat16* d_dst_bf16,
    int64_t total_elems,
    cudaStream_t stream) {
    const int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total_elems + threads - 1) / threads);
    kdn_unpack_fp8_e4m3_block64_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        d_src_fp8, d_src_scales, d_dst_bf16, total_elems);
    return cudaGetLastError();
}

} // namespace ominix::qwen_asr
