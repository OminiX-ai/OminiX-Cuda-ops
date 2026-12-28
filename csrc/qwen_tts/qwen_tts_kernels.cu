// Hyperflare-Style Native SM120 C++17 + CUDA Engine for Qwen3-TTS-12Hz-1.7B-CustomVoice
// Zero-Python Serving Hot Path | AOT Static Scratch Arena (0 runtime cudaMalloc) |
// Captured Single-Graph 28L Talker + 15-Step 5L CodePredictor | Time-Major Tensor-Core 12Hz AudioVAE |
// Polymorphic FP8 (E4M3 Block-64) 3-Tier KDN (`LMKDN001`: L1 HBM <-> L2 Pinned RAM <-> L3 4K O_DIRECT NVMe)

#include "qwen_tts_cuda.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#define CUDA_CHECK(expr)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (expr);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[qwen_tts_cuda] CUDA error at %s:%d: %s\n", __FILE__,      \
                         __LINE__, cudaGetErrorString(err__));                               \
            return -1;                                                                       \
        }                                                                                    \
    } while (0)

#define CUDA_CHECK_PTR(expr)                                                                 \
    do {                                                                                     \
        cudaError_t err__ = (expr);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[qwen_tts_cuda] CUDA error at %s:%d: %s\n", __FILE__,      \
                         __LINE__, cudaGetErrorString(err__));                               \
            return nullptr;                                                                  \
        }                                                                                    \
    } while (0)

#define CUBLAS_CHECK(expr)                                                                   \
    do {                                                                                     \
        cublasStatus_t st__ = (expr);                                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                 \
            std::fprintf(stderr, "[qwen_tts_cuda] cuBLAS error at %s:%d: %d\n", __FILE__,    \
                         __LINE__, static_cast<int>(st__));                                  \
            return -2;                                                                       \
        }                                                                                    \
    } while (0)

// Model architectural constants (Qwen3-TTS-12Hz-1.7B)
constexpr int kTalkerLayers    = 28;
constexpr int kTalkerHidden    = 2048;
constexpr int kTalkerQHeads    = 16;
constexpr int kTalkerKVHeads   = 8;
constexpr int kTalkerHeadDim   = 128;
constexpr int kTalkerQDim      = 2048;
constexpr int kTalkerKVDim     = 1024;
constexpr int kTalkerQKVDim    = 4096;
constexpr int kTalkerInter     = 6144;
constexpr int kTalkerGateUpDim = 12288;
constexpr int kTalkerVocab     = 3072;
constexpr float kTalkerEps     = 1e-6f;
constexpr float kTalkerTheta   = 1000000.0f;

constexpr int kCodecBosId      = 2149;
constexpr int kCodecEosId      = 2150;
constexpr int kCodecPadId      = 2148;
constexpr int kCodecThinkId    = 2154;
constexpr int kCodecNothinkId  = 2155;
constexpr int kCodecThinkBosId = 2156;
constexpr int kCodecThinkEosId = 2157;

constexpr int kCpLayers        = 5;
constexpr int kCpHidden        = 1024;
constexpr int kCpQHeads        = 16;
constexpr int kCpKVHeads       = 8;
constexpr int kCpHeadDim       = 128;
constexpr int kCpQDim          = 2048;
constexpr int kCpKVDim         = 1024;
constexpr int kCpQKVDim        = 4096;
constexpr int kCpInter         = 3072;
constexpr int kCpGateUpDim     = 6144;
constexpr int kCpVocab         = 2048;
constexpr int kCpGroups        = 15;
constexpr int kCpMaxSeq        = 16;

constexpr int kVaeQuantizers   = 16;
constexpr int kVaePtLayers     = 8;
constexpr int kVaePtHidden     = 512;
constexpr int kVaePtHeads      = 16;
constexpr int kVaePtHeadDim    = 64;
constexpr int kVaePtQDim       = 1024;
constexpr int kVaePtQKVDim     = 3072;
constexpr int kVaePtInter      = 1024;
constexpr int kVaePtGateUpDim  = 2048;
constexpr int kVaeWindow       = 72;
constexpr int kVaeLatent       = 1024;
constexpr int kVaeUpsampleRate = 1920;

// Static AOT arena bounds (0 runtime cudaMalloc)
constexpr int kMaxTalkerSeq    = 1024;
constexpr int kMaxPrefill      = 384;
constexpr int kMaxGenFrames    = 384;
constexpr int kMaxKdnPrefix    = 256;
constexpr int kMaxKdnRefFrames = 256;
constexpr int kMaxVaeChunk     = 112;   // 96-frame chunk (> 72 sliding window) + margin
constexpr int kVaeChunkSize    = 96;
constexpr int kVaeOverlap      = 72;
constexpr int kMaxVaeSamples   = kMaxVaeChunk * kVaeUpsampleRate; // 215,040
constexpr size_t kCublasWsSize = 32ULL * 1024ULL * 1024ULL;

constexpr int kFp8BlockSize    = 64;
constexpr float kFp8E4m3Max    = 448.0f;

inline size_t align256(size_t x) { return ((x + 255ULL) / 256ULL) * 256ULL; }
inline size_t align4096(size_t x) { return ((x + 4095ULL) / 4096ULL) * 4096ULL; }

// ============================================================================
// IEEE 802.3 CRC32 (matches OminiX Rust `src/kdn/mod.rs` & `LMKDN001`)
// ============================================================================

uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(c & 1U);
            c = (c >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~c;
}

uint64_t fnv1a_hash64(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= static_cast<uint8_t>(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// SM120 Polymorphic FP8 (E4M3 Block-64) Pack / Unpack Kernels
// ============================================================================

__global__ void kdn_pack_bf16_to_fp8_block64_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_storage_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int64_t total_elems) {
    const int64_t group_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int64_t idx = group_id * kFp8BlockSize + lane;
    const int64_t num_groups = (total_elems + kFp8BlockSize - 1) / kFp8BlockSize;
    if (group_id >= num_groups) return;

    __shared__ float warp_max[4][2];
    float val = (idx < total_elems) ? __bfloat162float(src[idx]) : 0.0f;
    float aval = fabsf(val);
    for (int offset = 16; offset > 0; offset >>= 1) {
        aval = fmaxf(aval, __shfl_xor_sync(0xffffffffu, aval, offset));
    }
    if ((lane & 31) == 0) warp_max[threadIdx.y][lane >> 5] = aval;
    __syncthreads();

    float amax = fmaxf(warp_max[threadIdx.y][0], warp_max[threadIdx.y][1]);
    float scale = (amax > 0.0f) ? (amax / kFp8E4m3Max) : 1.0f;
    if (lane == 0) dst_scales[group_id] = scale;
    if (idx < total_elems) {
        float scaled = fminf(fmaxf(val / scale, -kFp8E4m3Max), kFp8E4m3Max);
        dst_fp8[idx] = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void kdn_unpack_fp8_block64_to_bf16_kernel(
    const __nv_fp8_storage_t* __restrict__ src_fp8,
    const float* __restrict__ src_scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float scale = src_scales[idx / kFp8BlockSize];
    __half h = __nv_cvt_fp8_to_halfraw(src_fp8[idx], __NV_E4M3);
    dst_bf16[idx] = __float2bfloat16(__half2float(h) * scale);
}

// Strided KV cache pack/unpack: [28, prefix_len, 1024] <-> talker k/v cache [28, kMaxTalkerSeq, 1024]
__global__ void gather_kv_prefix_kernel(
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ packed_kv_out,
    int prefix_len) {
    int64_t total = static_cast<int64_t>(kTalkerLayers) * prefix_len * kTalkerKVDim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = static_cast<int>(idx % kTalkerKVDim);
    int64_t tmp = idx / kTalkerKVDim;
    int t = static_cast<int>(tmp % prefix_len);
    int l = static_cast<int>(tmp / prefix_len);
    int64_t src_off = (static_cast<int64_t>(l) * kMaxTalkerSeq + t) * kTalkerKVDim + d;
    packed_kv_out[idx] = k_cache[src_off];
    packed_kv_out[total + idx] = v_cache[src_off];
}

__global__ void scatter_kv_prefix_kernel(
    const __nv_bfloat16* __restrict__ packed_kv_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int prefix_len) {
    int64_t total = static_cast<int64_t>(kTalkerLayers) * prefix_len * kTalkerKVDim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = static_cast<int>(idx % kTalkerKVDim);
    int64_t tmp = idx / kTalkerKVDim;
    int t = static_cast<int>(tmp % prefix_len);
    int l = static_cast<int>(tmp / prefix_len);
    int64_t dst_off = (static_cast<int64_t>(l) * kMaxTalkerSeq + t) * kTalkerKVDim + d;
    k_cache[dst_off] = packed_kv_in[idx];
    v_cache[dst_off] = packed_kv_in[total + idx];
}

// Per-tensor dynamic activation quantization to FP8 E4M3 (padded to M=16 rows for SM120 cuBLASLt)
__global__ void quantize_row_bf16_to_fp8_pad16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_storage_t* __restrict__ out_fp8_16xK,
    float* __restrict__ out_scale,
    int K) {
    __shared__ float smax[32];
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) smax[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? smax[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (threadIdx.x == 0) {
            smax[0] = (v > 0.0f) ? (v / kFp8E4m3Max) : 1.0f;
            *out_scale = smax[0];
        }
    }
    __syncthreads();
    float inv_s = 1.0f / smax[0];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float q = fminf(fmaxf(__bfloat162float(x[i]) * inv_s, -kFp8E4m3Max), kFp8E4m3Max);
        out_fp8_16xK[i] = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
    }
    // Zero rows 1..15
    for (int i = K + threadIdx.x; i < 16 * K; i += blockDim.x) {
        out_fp8_16xK[i] = 0;
    }
}

// ============================================================================
// Fused Transformer & CodePredictor Kernels
// ============================================================================

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* yr = out + static_cast<size_t>(row) * dim;

    __shared__ float warp_sum[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) warp_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? warp_sum[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (threadIdx.x == 0) warp_sum[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float rrms = warp_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float normed = __bfloat162float(__float2bfloat16(__bfloat162float(xr[i]) * rrms));
        float wb = __bfloat162float(__float2bfloat16(w[i]));
        yr[i] = __float2bfloat16(normed * wb);
    }
}

__global__ void add_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(delta[i]));
    }
}

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ bias,
    int rows,
    int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int c = idx % cols;
        x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + bias[c]);
    }
}

__global__ void add_scaled_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const float* __restrict__ scale,
    int rows,
    int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int c = idx % cols;
        float sc = __bfloat162float(__float2bfloat16(scale[c]));
        float dv = __bfloat162float(__float2bfloat16(__bfloat162float(delta[idx]) * sc));
        x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + dv);
    }
}

// Fused SwiGLU on concatenated [Gate | Up] row-major [rows, 2 * inter]
__global__ void swiglu_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int inter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * inter) return;
    int r = idx / inter;
    int c = idx % inter;
    float g = __bfloat162float(gate_up[static_cast<size_t>(r) * (2 * inter) + c]);
    float u = __bfloat162float(gate_up[static_cast<size_t>(r) * (2 * inter) + inter + c]);
    float silu_g = __bfloat162float(__float2bfloat16(g / (1.0f + expf(-g))));
    out[idx] = __float2bfloat16(silu_g * u);
}

// Fused QKNorm + NEOX RoPE + KV Cache Write for Prefill (seq_len >= 1, start_pos from host or device)
// Grid: (seq_len, n_q_heads + n_kv_heads), Block: head_dim (128 or 64)
__global__ void qknorm_rope_kvwrite_kernel(
    __nv_bfloat16* __restrict__ qkv,       // [seq_len, q_dim + 2 * kv_dim]
    const float* __restrict__ q_norm_w,    // [head_dim] or nullptr
    const float* __restrict__ k_norm_w,    // [head_dim] or nullptr
    __nv_bfloat16* __restrict__ k_cache,   // [max_seq, kv_dim]
    __nv_bfloat16* __restrict__ v_cache,   // [max_seq, kv_dim]
    int start_pos_const,
    const int32_t* __restrict__ d_pos_ptr, // if non-null, overrides start_pos_const (CUDA Graph safe!)
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float eps,
    float rope_theta) {
    const int s = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int base_pos = d_pos_ptr ? (*d_pos_ptr) : start_pos_const;
    const int pos = base_pos + s;
    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int row_stride = q_dim + 2 * kv_dim;
    __nv_bfloat16* row = qkv + static_cast<size_t>(s) * row_stride;

    // Copy V directly into v_cache when first KV head block runs
    if (h_idx < n_kv_heads) {
        v_cache[static_cast<size_t>(pos) * kv_dim + h_idx * head_dim + d] =
            row[q_dim + kv_dim + h_idx * head_dim + d];
    }

    __nv_bfloat16* vec = (h_idx < n_q_heads)
                             ? (row + h_idx * head_dim)
                             : (row + q_dim + (h_idx - n_q_heads) * head_dim);
    const float* nw = (h_idx < n_q_heads) ? q_norm_w : k_norm_w;

    float val = __bfloat162float(vec[d]);
    if (nw != nullptr) {
        __shared__ float smem_sq[4];
        float sq = val * val;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if ((d & 31) == 0) smem_sq[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float tot = (d < (head_dim >> 5)) ? smem_sq[d] : 0.0f;
            tot += __shfl_xor_sync(0x0fu, tot, 2);
            tot += __shfl_xor_sync(0x0fu, tot, 1);
            if (d == 0) smem_sq[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        float normed = __bfloat162float(__float2bfloat16(val * smem_sq[0]));
        val = __bfloat162float(__float2bfloat16(normed * __bfloat162float(__float2bfloat16(nw[d]))));
    }

    // NEOX split-half RoPE
    __shared__ float smem_vec[128];
    smem_vec[d] = val;
    __syncthreads();

    int half = head_dim >> 1;
    int pair = (d < half) ? d : (d - half);
    float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * pair) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * inv_freq;
    float c = __bfloat162float(__float2bfloat16(cosf(angle)));
    float sn = __bfloat162float(__float2bfloat16(sinf(angle)));

    float x0 = smem_vec[pair];
    float x1 = smem_vec[pair + half];
    float rot = (d < half) ? (x0 * c - x1 * sn) : (x1 * c + x0 * sn);
    __nv_bfloat16 out_bf16 = __float2bfloat16(rot);
    vec[d] = out_bf16;

    if (h_idx >= n_q_heads) {
        int kvh = h_idx - n_q_heads;
        k_cache[static_cast<size_t>(pos) * kv_dim + kvh * head_dim + d] = out_bf16;
    }
}

// Fused Single-Token GQA Decode Attention (CUDA Graph safe: reads dynamic *d_pos_ptr!)
// Grid: n_q_heads (16), Block: 128 threads (4 warps; each warp handles a slice of tokens 0..seq_len-1)
__global__ void gqa_decode_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [1, q_dim + 2*kv_dim] (Q is at [0..q_dim))
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, kv_dim]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, kv_dim]
    __nv_bfloat16* __restrict__ attn_out,      // [1, q_dim]
    int fixed_pos,
    const int32_t* __restrict__ d_pos_ptr,
    int n_q_heads,
    int n_kv_heads,
    int head_dim) {
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;
    const int gqa_group = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa_group;
    const int kv_dim = n_kv_heads * head_dim;
    const int seq_len = (d_pos_ptr ? (*d_pos_ptr) : fixed_pos) + 1;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const int tid = threadIdx.x; // 0..127 (head_dim == 128)
    __shared__ float sq[128];
    __shared__ float scores[kMaxTalkerSeq];
    __shared__ float warp_red[4];

    sq[tid] = __bfloat162float(qkv[qh * head_dim + tid]) * scale;
    __syncthreads();

    // Step 1: Compute scaled dot products across t = 0..seq_len-1 (4 warps collaborate, 1 warp per t)
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float w_max = -1e30f;
    for (int t = wid; t < seq_len; t += 4) {
        const __nv_bfloat16* kp = k_cache + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += sq[d] * __bfloat162float(kp[d]);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) {
            scores[t] = dot;
            w_max = fmaxf(w_max, dot);
        }
    }
    if (lane == 0) warp_red[wid] = w_max;
    __syncthreads();

    if (tid == 0) {
        float m = fmaxf(fmaxf(warp_red[0], warp_red[1]), fmaxf(warp_red[2], warp_red[3]));
        warp_red[0] = m;
    }
    __syncthreads();
    float max_s = warp_red[0];

    // Step 2: Exp & sum
    float local_sum = 0.0f;
    for (int t = tid; t < seq_len; t += 128) {
        float e = expf(scores[t] - max_s);
        scores[t] = e;
        local_sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    if (lane == 0) warp_red[wid] = local_sum;
    __syncthreads();
    if (tid == 0) {
        warp_red[0] = 1.0f / (warp_red[0] + warp_red[1] + warp_red[2] + warp_red[3]);
    }
    __syncthreads();
    float inv_sum = warp_red[0];

    // Step 3: Thread `tid` (0..127) accumulates dimension `d = tid` across all `t = 0..seq_len-1`
    float acc = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        float p = __bfloat162float(__float2bfloat16(scores[t] * inv_sum));
        acc += p * __bfloat162float(v_cache[static_cast<size_t>(t) * kv_dim + kvh * head_dim + tid]);
    }
    attn_out[qh * head_dim + tid] = __float2bfloat16(acc);
}

// Causal / Sliding-Window Prefill Attention (for Talker prefill & AudioVAE 8L PreTransformer)
// Grid: (seq_len, n_q_heads), Block: 128 threads
__global__ void prefill_causal_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [seq_len, q_dim + 2*kv_dim]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, kv_dim]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, kv_dim]
    __nv_bfloat16* __restrict__ attn_out,      // [seq_len, q_dim]
    int start_pos,
    int seq_len,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int sliding_window) {                      // 0 = full causal, >0 = sliding window
    const int s = blockIdx.x;
    const int qh = blockIdx.y;
    if (s >= seq_len || qh >= n_q_heads) return;

    const int kvh = qh / (n_q_heads / n_kv_heads);
    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const int abs_pos = start_pos + s;
    const int t_start = (sliding_window > 0) ? max(0, abs_pos - sliding_window + 1) : 0;
    const int t_end = abs_pos + 1;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    __shared__ float sq[128];
    __shared__ float scores[kMaxTalkerSeq];
    __shared__ float wred[4];

    const int tid = threadIdx.x;
    if (tid < head_dim) {
        sq[tid] = __bfloat162float(qkv[static_cast<size_t>(s) * qkv_stride + qh * head_dim + tid]) * scale;
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    float w_max = -1e30f;
    for (int t = t_start + wid; t < t_end; t += 4) {
        const __nv_bfloat16* kp = k_cache + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += sq[d] * __bfloat162float(kp[d]);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) {
            scores[t] = dot;
            w_max = fmaxf(w_max, dot);
        }
    }
    if (lane == 0) wred[wid] = w_max;
    __syncthreads();
    if (tid == 0) wred[0] = fmaxf(fmaxf(wred[0], wred[1]), fmaxf(wred[2], wred[3]));
    __syncthreads();
    float max_s = wred[0];

    float lsum = 0.0f;
    for (int t = t_start + tid; t < t_end; t += 128) {
        float e = expf(scores[t] - max_s);
        scores[t] = e;
        lsum += e;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    if (lane == 0) wred[wid] = lsum;
    __syncthreads();
    if (tid == 0) wred[0] = 1.0f / (wred[0] + wred[1] + wred[2] + wred[3]);
    __syncthreads();
    float inv_sum = wred[0];

    if (tid < head_dim) {
        float acc = 0.0f;
        for (int t = t_start; t < t_end; ++t) {
            float p = __bfloat162float(__float2bfloat16(scores[t] * inv_sum));
            acc += p * __bfloat162float(v_cache[static_cast<size_t>(t) * kv_dim + kvh * head_dim + tid]);
        }
        attn_out[static_cast<size_t>(s) * q_dim + qh * head_dim + tid] = __float2bfloat16(acc);
    }
}

// Device RNG helper (SplitMix64)
__device__ inline float next_uniform_f32(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

// GPU Sampling for Talker Group-0 (3072 vocab, masks 0 and >=2048 except EOS=2150 after min_new_frames)
// Single CTA of 256 threads
__global__ void talker_sample_g0_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    int32_t* __restrict__ d_is_eos,
    int32_t* __restrict__ d_code0,
    int32_t* __restrict__ d_hist_g0,
    const int32_t* __restrict__ d_gen_step,
    const int32_t* __restrict__ d_min_new_frames,
    const float* __restrict__ d_sample_params, // [0]=temp, [1]=rep_pen, [2]=cp_temp, [3]=greedy
    const int32_t* __restrict__ d_topk_params, // [0]=top_k, [1]=cp_top_k
    uint64_t* __restrict__ d_rng_state) {
    if (*d_is_eos != 0) return;

    __shared__ float s_logits[kTalkerVocab];
    const int tid = threadIdx.x;
    const int step = *d_gen_step;
    const int min_f = *d_min_new_frames;
    const float temp = d_sample_params[0];
    const float rep_pen = d_sample_params[1];
    const bool greedy = (d_sample_params[3] > 0.5f) || (temp <= 0.0f);

    for (int i = tid; i < kTalkerVocab; i += blockDim.x) {
        bool allowed = (i >= 1 && i < 2048) || (i == kCodecEosId && step >= min_f);
        s_logits[i] = allowed ? __bfloat162float(logits_bf16[i]) : -1e30f;
    }
    __syncthreads();

    if (tid == 0) {
        if (rep_pen != 1.0f && step > 0) {
            // Apply repetition penalty once per unique previous token (matches PyTorch index assignment)
            for (int h = 0; h < step; ++h) {
                int tok = d_hist_g0[h];
                bool seen = false;
                for (int p = 0; p < h; ++p) {
                    if (d_hist_g0[p] == tok) { seen = true; break; }
                }
                if (!seen && tok > 0 && tok < kTalkerVocab) {
                    float v = s_logits[tok];
                    s_logits[tok] = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                }
            }
        }
    }
    __syncthreads();

    // Parallel argmax or top-k sampling
    __shared__ float b_val[256];
    __shared__ int   b_idx[256];
    float best_v = -1e30f;
    int best_i = 1;
    for (int i = tid; i < kTalkerVocab; i += blockDim.x) {
        if (s_logits[i] > best_v) {
            best_v = s_logits[i];
            best_i = i;
        }
    }
    b_val[tid] = best_v;
    b_idx[tid] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (b_val[tid + stride] > b_val[tid] ||
                (b_val[tid + stride] == b_val[tid] && b_idx[tid + stride] < b_idx[tid])) {
                b_val[tid] = b_val[tid + stride];
                b_idx[tid] = b_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int chosen = b_idx[0];
        if (!greedy) {
            int k = min(max(d_topk_params[0], 1), 64);
            float top_v[64];
            int top_i[64];
            for (int j = 0; j < k; ++j) {
                float mv = -1e30f;
                int mi = 1;
                for (int v = 1; v < kTalkerVocab; ++v) {
                    if (v >= 2048 && v != kCodecEosId) continue;
                    if (s_logits[v] > mv) { mv = s_logits[v]; mi = v; }
                }
                top_v[j] = mv / temp;
                top_i[j] = mi;
                s_logits[mi] = -1e30f;
            }
            float m0 = top_v[0];
            float psum = 0.0f;
            for (int j = 0; j < k; ++j) {
                top_v[j] = expf(top_v[j] - m0);
                psum += top_v[j];
            }
            uint64_t rng = *d_rng_state;
            float r = next_uniform_f32(rng) * psum;
            *d_rng_state = rng;
            float acc = 0.0f;
            chosen = top_i[k - 1];
            for (int j = 0; j < k; ++j) {
                acc += top_v[j];
                if (r <= acc) { chosen = top_i[j]; break; }
            }
        }

        if (chosen == kCodecEosId) {
            *d_is_eos = 1;
            *d_code0 = 1; // safe fallback index for suppressed CP pass
        } else {
            *d_code0 = chosen;
            if (step < kMaxGenFrames) d_hist_g0[step] = chosen;
        }
    }
}

// GPU Sampling for CodePredictor Group g (2048 vocab)
__global__ void cp_sample_group_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    int32_t* __restrict__ d_cp_codes,
    int group_idx,
    const float* __restrict__ d_sample_params,
    const int32_t* __restrict__ d_topk_params,
    uint64_t* __restrict__ d_rng_state) {
    __shared__ float s_logits[kCpVocab];
    __shared__ float b_val[256];
    __shared__ int   b_idx[256];
    const int tid = threadIdx.x;
    const float temp = d_sample_params[2];
    const bool greedy = (d_sample_params[3] > 0.5f) || (temp <= 0.0f);

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < kCpVocab; i += blockDim.x) {
        float v = __bfloat162float(logits_bf16[i]);
        s_logits[i] = v;
        if (v > best_v) { best_v = v; best_i = i; }
    }
    b_val[tid] = best_v;
    b_idx[tid] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (b_val[tid + stride] > b_val[tid] ||
                (b_val[tid + stride] == b_val[tid] && b_idx[tid + stride] < b_idx[tid])) {
                b_val[tid] = b_val[tid + stride];
                b_idx[tid] = b_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int chosen = b_idx[0];
        if (!greedy) {
            int k = min(max(d_topk_params[1], 1), 64);
            float top_v[64];
            int top_i[64];
            for (int j = 0; j < k; ++j) {
                float mv = -1e30f;
                int mi = 0;
                for (int v = 0; v < kCpVocab; ++v) {
                    if (s_logits[v] > mv) { mv = s_logits[v]; mi = v; }
                }
                top_v[j] = mv / temp;
                top_i[j] = mi;
                s_logits[mi] = -1e30f;
            }
            float m0 = top_v[0];
            float psum = 0.0f;
            for (int j = 0; j < k; ++j) {
                top_v[j] = expf(top_v[j] - m0);
                psum += top_v[j];
            }
            uint64_t rng = *d_rng_state;
            float r = next_uniform_f32(rng) * psum;
            *d_rng_state = rng;
            float acc = 0.0f;
            chosen = top_i[k - 1];
            for (int j = 0; j < k; ++j) {
                acc += top_v[j];
                if (r <= acc) { chosen = top_i[j]; break; }
            }
        }
        d_cp_codes[group_idx] = chosen;
    }
}

__global__ void lookup_embedding_by_ptr_kernel(
    const __nv_bfloat16* __restrict__ table, // [vocab, dim]
    const int32_t* __restrict__ tok_ptr,
    int group_offset,
    int vocab_size,
    int dim,
    __nv_bfloat16* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    int tok = tok_ptr[0];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const __nv_bfloat16* base = table + (static_cast<size_t>(group_offset) * vocab_size + tok) * dim;
    out[idx] = base[idx];
}

// Commit 16 frame codes & fuse 16-codebook sum + trailing_text into d_talker_x for next step!
__global__ void commit_frame_and_fuse_next_emb_kernel(
    const int32_t* __restrict__ d_is_eos,
    const int32_t* __restrict__ d_code0,
    const int32_t* __restrict__ d_cp_codes,          // [15]
    int32_t* __restrict__ d_gen_step,
    int32_t* __restrict__ d_all_codes,               // [kMaxGenFrames, 16]
    const __nv_bfloat16* __restrict__ talker_codec_emb, // [3072, 2048]
    const __nv_bfloat16* __restrict__ cp_codec_emb,     // [15, 2048, 2048]
    const __nv_bfloat16* __restrict__ trailing_text,    // [kMaxPrefill, 2048]
    const int32_t* __restrict__ d_trailing_len,
    const __nv_bfloat16* __restrict__ tts_pad_proj,     // [2048]
    __nv_bfloat16* __restrict__ d_talker_x) {           // [2048]
    if (*d_is_eos != 0) return;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int step = *d_gen_step;
    if (d < kTalkerHidden) {
        int c0 = *d_code0;
        float sum = __bfloat162float(talker_codec_emb[static_cast<size_t>(c0) * kTalkerHidden + d]);
        for (int g = 0; g < kCpGroups; ++g) {
            int cg = d_cp_codes[g];
            float v = __bfloat162float(cp_codec_emb[(static_cast<size_t>(g) * kCpVocab + cg) * kTalkerHidden + d]);
            sum = __bfloat162float(__float2bfloat16(sum + v));
        }
        int tlen = *d_trailing_len;
        float txt = (tlen > 0 && step < tlen)
                        ? __bfloat162float(trailing_text[static_cast<size_t>(step) * kTalkerHidden + d])
                        : __bfloat162float(tts_pad_proj[d]);
        d_talker_x[d] = __float2bfloat16(sum + txt);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && step < kMaxGenFrames) {
        d_all_codes[step * 16 + 0] = *d_code0;
        for (int g = 0; g < kCpGroups; ++g) {
            d_all_codes[step * 16 + 1 + g] = d_cp_codes[g];
        }
    }
}

__global__ void advance_step_counters_kernel(
    const int32_t* __restrict__ d_is_eos,
    int32_t* __restrict__ d_gen_step,
    int32_t* __restrict__ d_talker_pos) {
    if (threadIdx.x == 0 && *d_is_eos == 0) {
        if (*d_gen_step < kMaxGenFrames) (*d_gen_step) += 1;
        if (*d_talker_pos + 1 < kMaxTalkerSeq) (*d_talker_pos) += 1;
    }
}

// Gather rows from talker.text_emb [151936, 2048]
__global__ void gather_text_emb_kernel(
    const __nv_bfloat16* __restrict__ text_emb,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int n_tokens) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * kTalkerHidden) return;
    int r = idx / kTalkerHidden;
    int c = idx % kTalkerHidden;
    int tid = token_ids[r];
    out[idx] = text_emb[static_cast<size_t>(tid) * kTalkerHidden + c];
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

// Sum 16 group codec embeddings for reference audio frames [n_ref, 16] -> [1 + n_ref, 2048] (row 0 = codec_bos)
__global__ void build_ref_codec_embed_sum_kernel(
    const int32_t* __restrict__ ref_codes_t16,
    int n_ref,
    const __nv_bfloat16* __restrict__ talker_codec_emb,
    const __nv_bfloat16* __restrict__ cp_codec_emb,
    __nv_bfloat16* __restrict__ out_sum) { // [1 + n_ref, 2048]
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (1 + n_ref) * kTalkerHidden;
    if (idx >= total) return;
    int r = idx / kTalkerHidden;
    int d = idx % kTalkerHidden;
    if (r == 0) {
        out_sum[idx] = talker_codec_emb[static_cast<size_t>(kCodecBosId) * kTalkerHidden + d];
        return;
    }
    int f = r - 1;
    int c0 = ref_codes_t16[f * 16 + 0];
    float s = __bfloat162float(talker_codec_emb[static_cast<size_t>(c0) * kTalkerHidden + d]);
    for (int g = 0; g < kCpGroups; ++g) {
        int cg = ref_codes_t16[f * 16 + 1 + g];
        s += __bfloat162float(cp_codec_emb[(static_cast<size_t>(g) * kCpVocab + cg) * kTalkerHidden + d]);
    }
    out_sum[idx] = __float2bfloat16(s);
}

// ============================================================================
// 12Hz AudioVAE Time-Major Tensor-Core Kernels
// ============================================================================

// Pre-folded 16-table RVQ sum: codes [T, 16] -> [T, 512] BF16
__global__ void vae_rvq_prefolded_sum_kernel(
    const int32_t* __restrict__ codes_t16,
    const __nv_bfloat16* __restrict__ rvq_table, // [16, 2048, 512]
    __nv_bfloat16* __restrict__ out,             // [T, 512]
    int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 512) return;
    int t = idx / 512;
    int c = idx % 512;
    float acc = 0.0f;
    for (int q = 0; q < 16; ++q) {
        int code = codes_t16[t * 16 + q];
        if (code < 0 || code >= 2048) code = 0;
        acc += __bfloat162float(rvq_table[(static_cast<size_t>(q) * 2048 + code) * 512 + c]);
    }
    out[idx] = __float2bfloat16(acc);
}

// Time-major causal im2col with optional pre-SnakeBeta: x [T, C] -> col [T, K * C]
__global__ void vae_snake_im2col_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ exp_alpha, // optional [C]
    const float* __restrict__ inv_beta,  // optional [C]
    __nv_bfloat16* __restrict__ out_col, // [T, K * C]
    int T,
    int C,
    int K,
    int dilation) {
    int64_t total = static_cast<int64_t>(T) * K * C;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int64_t tmp = idx / C;
    int j = static_cast<int>(tmp % K);
    int t = static_cast<int>(tmp / K);

    int shift = (K - 1 - j) * dilation;
    if (t < shift) {
        out_col[idx] = __float2bfloat16(0.0f);
        return;
    }
    float v = __bfloat162float(x[static_cast<size_t>(t - shift) * C + c]);
    if (exp_alpha != nullptr) {
        float s = sinf(v * exp_alpha[c]);
        v = v + inv_beta[c] * s * s;
    }
    out_col[idx] = __float2bfloat16(v);
}

// Transposed Conv1d overlap-add: z [T, K, C_out] -> out [T * stride, C_out] (K == stride or K == 2*stride)
__global__ void vae_transposed_overlap_add_kernel(
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T,
    int stride,
    int K,
    int C_out) {
    int64_t total = static_cast<int64_t>(T) * stride * C_out;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C_out);
    int64_t out_row = idx / C_out;
    int tap = static_cast<int>(out_row % stride);
    int src_t = static_cast<int>(out_row / stride);

    float acc = __bfloat162float(z[(static_cast<size_t>(src_t) * K + tap) * C_out + c]);
    if (K > stride && src_t > 0) {
        acc += __bfloat162float(z[(static_cast<size_t>(src_t - 1) * K + tap + stride) * C_out + c]);
    }
    acc += bias[c];
    out[idx] = __float2bfloat16(acc);
}

// ConvNeXt Causal Depthwise Conv1d (K=7) + LayerNorm(1024, eps=1e-6) fused!
// Grid: T_cur, Block: 256
__global__ void vae_convnext_dw_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x, // [T, 1024]
    const float* __restrict__ dw_w,      // [1024, 7]
    const float* __restrict__ dw_b,      // [1024]
    const float* __restrict__ ln_w,      // [1024]
    const float* __restrict__ ln_b,      // [1024]
    __nv_bfloat16* __restrict__ out,     // [T, 1024]
    int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    constexpr int C = 1024;
    __shared__ float vals[C];
    __shared__ float wsum[8];
    __shared__ float wsum2[8];

    float lsum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float acc = dw_b[c];
        const float* wc = dw_w + c * 7;
        for (int j = 0; j < 7; ++j) {
            int src_t = t - (6 - j);
            if (src_t >= 0) {
                acc += __bfloat162float(x[static_cast<size_t>(src_t) * C + c]) * wc[j];
            }
        }
        vals[c] = acc;
        lsum += acc;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) wsum[wid] = lsum;
    __syncthreads();

    if (wid == 0) {
        float v = (threadIdx.x < 8) ? wsum[threadIdx.x] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffu, v, off);
        if (threadIdx.x == 0) wsum[0] = v / static_cast<float>(C);
    }
    __syncthreads();
    float mean = wsum[0];

    float lvar = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = vals[c] - mean;
        lvar += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) lvar += __shfl_xor_sync(0xffffffffu, lvar, off);
    if ((threadIdx.x & 31) == 0) wsum2[wid] = lvar;
    __syncthreads();

    if (wid == 0) {
        float v = (threadIdx.x < 8) ? wsum2[threadIdx.x] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffu, v, off);
        if (threadIdx.x == 0) wsum2[0] = rsqrtf(v / static_cast<float>(C) + 1e-6f);
    }
    __syncthreads();
    float inv_std = wsum2[0];

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float n = (vals[c] - mean) * inv_std * ln_w[c] + ln_b[c];
        out[static_cast<size_t>(t) * C + c] = __float2bfloat16(n);
    }
}

__global__ void vae_bias_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ bias,
    int rows,
    int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int c = idx % cols;
        float v = __bfloat162float(x[idx]) + bias[c];
        float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        x[idx] = __float2bfloat16(g);
    }
}

__global__ void vae_bias_gamma_res_bf16_kernel(
    const __nv_bfloat16* __restrict__ pw2,
    const float* __restrict__ bias,
    const float* __restrict__ gamma,
    __nv_bfloat16* __restrict__ res_inout,
    int rows,
    int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int c = idx % cols;
        float v = (__bfloat162float(pw2[idx]) + bias[c]) * gamma[c];
        res_inout[idx] = __float2bfloat16(__bfloat162float(res_inout[idx]) + v);
    }
}

__global__ void vae_bias_res_bf16_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ res_inout,
    int64_t total_elems,
    int cols) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        int c = static_cast<int>(idx % cols);
        float v = __bfloat162float(conv_out[idx]) + bias[c];
        res_inout[idx] = __float2bfloat16(__bfloat162float(res_inout[idx]) + v);
    }
}

// Fused Zero-Im2col Final SnakeBeta(96) + CausalConv1d(96->1, K=7) + Clamp(-1, 1) -> F32 PCM!
__global__ void vae_final_snake_conv_clamp_kernel(
    const __nv_bfloat16* __restrict__ x, // [T_samples, 96]
    const float* __restrict__ exp_alpha, // [96]
    const float* __restrict__ inv_beta,  // [96]
    const float* __restrict__ w_tap,     // [7, 96]
    const float* __restrict__ bias,      // [1]
    float* __restrict__ pcm_out,         // [T_samples]
    int T_samples) {
    __shared__ float s_ea[96];
    __shared__ float s_ib[96];
    __shared__ float s_w[7 * 96];
    for (int i = threadIdx.x; i < 96; i += blockDim.x) {
        s_ea[i] = exp_alpha[i];
        s_ib[i] = inv_beta[i];
    }
    for (int i = threadIdx.x; i < 7 * 96; i += blockDim.x) {
        s_w[i] = w_tap[i];
    }
    __syncthreads();

    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T_samples) return;

    float acc = bias[0];
    for (int j = 0; j < 7; ++j) {
        int src_t = t - (6 - j);
        if (src_t >= 0) {
            const __nv_bfloat16* xr = x + static_cast<size_t>(src_t) * 96;
            const float* wj = s_w + j * 96;
            for (int c = 0; c < 96; ++c) {
                float v = __bfloat162float(xr[c]);
                float sn = sinf(v * s_ea[c]);
                v = v + s_ib[c] * sn * sn;
                acc += v * wj[c];
            }
        }
    }
    pcm_out[t] = fminf(fmaxf(acc, -1.0f), 1.0f);
}

// ============================================================================
// Polymorphic KDN Voice Entry Metadata & Structures
// ============================================================================

struct VoiceKdnMeta {
    std::string key;
    int32_t prefix_kv_len = 0;           // CausalPagedKv length: 9 + n_ref_text
    int32_t n_ref_text = 0;
    int32_t n_ref_frames = 0;            // reference audio codec frames
    int32_t language_codec_id = 2050;
    bool has_spk = false;
    bool pinned_l1 = false;
    int32_t l1_slot = -1;                // >=0 if resident in L1 HBM
    int32_t l2_slot = -1;                // >=0 if resident in L2 Pinned RAM
    bool on_l3_nvme = false;
    bool l3_used_o_direct = false;
    size_t frame_bytes = 0;
};

struct L1HbmSlot {
    bool occupied = false;
    std::string key;
    __nv_fp8_storage_t* d_kv_fp8 = nullptr;       // [2 * 28 * kMaxKdnPrefix * 1024]
    float*              d_kv_scales = nullptr;    // [kv_elems / 64]
    __nv_fp8_storage_t* d_ce_fp8 = nullptr;       // [(1 + kMaxKdnRefFrames) * 2048]
    float*              d_ce_scales = nullptr;    // [ce_elems / 64]
    int32_t*            d_ref_codes = nullptr;    // [kMaxKdnRefFrames * 16]
    __nv_bfloat16*      d_spk_bf16 = nullptr;     // [2048]
};

struct L2PinnedSlot {
    bool occupied = false;
    std::string key;
    uint8_t* h_pinned_frame = nullptr;
    size_t   capacity = 0;
    size_t   frame_len = 0;
};

} // namespace

// ============================================================================
// Main Engine Handle Struct
// ============================================================================

struct OminixQwenTtsHandle {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    volatile int32_t* external_yield_flag = nullptr;

    // 1. Static Device Weight Arena (single cudaMalloc)
    uint8_t* d_weight_arena = nullptr;
    size_t weight_hbm_bytes = 0;
    bool has_fp8_talker = false;
    std::unordered_map<std::string, QwenTtsCoreTensorEntry> tensor_dir;

    // Resolved weight pointers
    const __nv_bfloat16* w_text_emb = nullptr;
    const __nv_bfloat16* w_tp_fc1_w = nullptr;
    const float*         w_tp_fc1_b = nullptr;
    const __nv_bfloat16* w_tp_fc2_w = nullptr;
    const float*         w_tp_fc2_b = nullptr;
    const __nv_bfloat16* w_codec_emb = nullptr;
    const float*         w_talker_norm = nullptr;
    const __nv_bfloat16* w_codec_head = nullptr;
    const __nv_bfloat16* w_tts_bos_proj = nullptr;
    const __nv_bfloat16* w_tts_eos_proj = nullptr;
    const __nv_bfloat16* w_tts_pad_proj = nullptr;
    const __nv_bfloat16* w_role_proj = nullptr;
    const float*         w_talker_fp8_scales = nullptr; // [28 * 4]

    struct TalkerLayerPtrs {
        const float*         in_norm;
        const __nv_bfloat16* qkv_w;
        const float*         q_norm;
        const float*         k_norm;
        const __nv_bfloat16* o_w;
        const float*         post_norm;
        const __nv_bfloat16* gate_up_w;
        const __nv_bfloat16* down_w;
        const __nv_fp8_storage_t* qkv_fp8;
        const __nv_fp8_storage_t* o_fp8;
        const __nv_fp8_storage_t* gate_up_fp8;
        const __nv_fp8_storage_t* down_fp8;
    } talker_L[kTalkerLayers];

    const __nv_bfloat16* w_cp_proj_w = nullptr;
    const float*         w_cp_proj_b = nullptr;
    const float*         w_cp_norm = nullptr;
    const __nv_bfloat16* w_cp_codec_emb = nullptr; // [15, 2048, 2048]
    const __nv_bfloat16* w_cp_lm_head[kCpGroups] = {};
    struct CpLayerPtrs {
        const float*         in_norm;
        const __nv_bfloat16* qkv_w;
        const float*         q_norm;
        const float*         k_norm;
        const __nv_bfloat16* o_w;
        const float*         post_norm;
        const __nv_bfloat16* gate_up_w;
        const __nv_bfloat16* down_w;
    } cp_L[kCpLayers];

    // AudioVAE weight pointers
    const __nv_bfloat16* w_vae_rvq_table = nullptr;
    const __nv_bfloat16* w_vae_pre_conv_w = nullptr;
    const float*         w_vae_pre_conv_b = nullptr;
    const __nv_bfloat16* w_vae_pt_in_w = nullptr;
    const float*         w_vae_pt_in_b = nullptr;
    const float*         w_vae_pt_norm = nullptr;
    const __nv_bfloat16* w_vae_pt_out_w = nullptr;
    const float*         w_vae_pt_out_b = nullptr;
    struct VaePtLayerPtrs {
        const float*         in_norm;
        const __nv_bfloat16* qkv_w;
        const __nv_bfloat16* o_w;
        const float*         attn_scale;
        const float*         post_norm;
        const __nv_bfloat16* gate_up_w;
        const __nv_bfloat16* down_w;
        const float*         mlp_scale;
    } vae_pt_L[kVaePtLayers];

    struct VaeUpsamplePtrs {
        const __nv_bfloat16* trans_w;
        const float*         trans_b;
        const float*         dw_w;
        const float*         dw_b;
        const float*         ln_w;
        const float*         ln_b;
        const __nv_bfloat16* pw1_w;
        const float*         pw1_b;
        const __nv_bfloat16* pw2_w;
        const float*         pw2_b;
        const float*         gamma;
    } vae_up[2];

    const __nv_bfloat16* w_vae_voc_init_w = nullptr;
    const float*         w_vae_voc_init_b = nullptr;
    struct VaeVocBlockPtrs {
        const float*         snake_ea;
        const float*         snake_ib;
        const __nv_bfloat16* trans_w;
        const float*         trans_b;
        struct ResUnit {
            const float*         act1_ea;
            const float*         act1_ib;
            const __nv_bfloat16* c1_w;
            const float*         c1_b;
            const float*         act2_ea;
            const float*         act2_ib;
            const __nv_bfloat16* c2_w;
            const float*         c2_b;
        } ru[3];
    } vae_voc_B[4];
    const float* w_vae_final_ea = nullptr;
    const float* w_vae_final_ib = nullptr;
    const float* w_vae_final_w_tap = nullptr;
    const float* w_vae_final_b = nullptr;

    // 2. AOT Static Scratch Arena (single cudaMalloc — 0 runtime allocations!)
    uint8_t* d_scratch_arena = nullptr;
    size_t scratch_hbm_bytes = 0;

    void*          d_cublas_ws = nullptr;
    __nv_bfloat16* d_talker_k_cache = nullptr;  // [28, kMaxTalkerSeq, 1024]
    __nv_bfloat16* d_talker_v_cache = nullptr;  // [28, kMaxTalkerSeq, 1024]
    __nv_bfloat16* d_prefill_x = nullptr;       // [kMaxPrefill, 2048]
    __nv_bfloat16* d_talker_x = nullptr;        // [16, 2048] (row 0 active; 16 rows for FP8 pad)
    __nv_bfloat16* d_norm = nullptr;            // [kMaxPrefill, 2048]
    __nv_bfloat16* d_qkv = nullptr;             // [kMaxPrefill, 4096]
    __nv_bfloat16* d_attn_out = nullptr;        // [kMaxPrefill, 2048]
    __nv_bfloat16* d_o_out = nullptr;           // [kMaxPrefill, 2048]
    __nv_bfloat16* d_gate_up = nullptr;         // [kMaxPrefill, 12288]
    __nv_bfloat16* d_swi = nullptr;             // [kMaxPrefill, 6144]
    __nv_bfloat16* d_mlp_out = nullptr;         // [kMaxPrefill, 2048]
    __nv_bfloat16* d_last_hidden = nullptr;     // [2048]
    __nv_bfloat16* d_logits = nullptr;          // [3072]
    __nv_bfloat16* d_trailing_text = nullptr;   // [kMaxPrefill, 2048]
    __nv_bfloat16* d_ref_codec_sum = nullptr;   // [1 + kMaxKdnRefFrames, 2048]
    __nv_bfloat16* d_kdn_kv_staging = nullptr;  // [2 * 28 * kMaxKdnPrefix * 1024]
    int32_t*       d_tok_ids = nullptr;         // [kMaxPrefill]
    int32_t*       d_ref_codes_tmp = nullptr;   // [kMaxKdnRefFrames * 16]

    __nv_fp8_storage_t* d_fp8_act = nullptr;    // [16 * 12288]
    float*              d_fp8_act_scale = nullptr;

    // Device scalars for CUDA Graph capture
    int32_t*  d_talker_pos = nullptr;
    int32_t*  d_gen_step = nullptr;
    int32_t*  d_min_new_frames = nullptr;
    int32_t*  d_trailing_len = nullptr;
    int32_t*  d_is_eos = nullptr;
    int32_t*  d_code0 = nullptr;
    int32_t*  d_cp_codes = nullptr;             // [15]
    int32_t*  d_all_codes = nullptr;            // [kMaxGenFrames * 16]
    int32_t*  d_hist_g0 = nullptr;              // [kMaxGenFrames]
    float*    d_sample_params = nullptr;        // [4]
    int32_t*  d_topk_params = nullptr;          // [2]
    uint64_t* d_rng_state = nullptr;            // [1]

    // CodePredictor buffers
    __nv_bfloat16* d_cp_k_cache = nullptr;      // [5, 16, 1024]
    __nv_bfloat16* d_cp_v_cache = nullptr;      // [5, 16, 1024]
    __nv_bfloat16* d_cp_in_2048 = nullptr;      // [2048]
    __nv_bfloat16* d_cp_x = nullptr;            // [1024]
    __nv_bfloat16* d_cp_norm = nullptr;         // [1024]
    __nv_bfloat16* d_cp_qkv = nullptr;          // [4096]
    __nv_bfloat16* d_cp_attn = nullptr;         // [2048]
    __nv_bfloat16* d_cp_o = nullptr;            // [1024]
    __nv_bfloat16* d_cp_gu = nullptr;           // [6144]
    __nv_bfloat16* d_cp_swi = nullptr;          // [3072]
    __nv_bfloat16* d_cp_down = nullptr;         // [1024]
    __nv_bfloat16* d_cp_logits = nullptr;       // [2048]

    // AudioVAE static scratch buffers
    int32_t*       d_vae_codes = nullptr;       // [kMaxVaeChunk * 16]
    __nv_bfloat16* d_vae_buf0 = nullptr;        // [kMaxVaeSamples * 96] (also fits intermediate stages)
    __nv_bfloat16* d_vae_buf1 = nullptr;
    __nv_bfloat16* d_vae_res = nullptr;
    __nv_bfloat16* d_vae_col = nullptr;         // [kMaxVaeSamples * 672]
    __nv_bfloat16* d_vae_pt_k = nullptr;        // [kMaxVaeChunk * 1024]
    __nv_bfloat16* d_vae_pt_v = nullptr;        // [kMaxVaeChunk * 1024]
    float*         d_vae_pcm = nullptr;         // [kMaxVaeSamples]

    // Pinned host staging buffers
    int32_t* h_pinned_scalars = nullptr;        // [16]
    int32_t* h_pinned_codes = nullptr;          // [kMaxGenFrames * 16]
    float*   h_pinned_pcm = nullptr;            // [kMaxVaeSamples]

    // Captured CUDA Graphs (1 graph replay = 1 complete 16-codebook frame!)
    cudaGraph_t     frame_graph_bf16 = nullptr;
    cudaGraphExec_t frame_graph_bf16_exec = nullptr;
    cudaGraph_t     frame_graph_fp8 = nullptr;
    cudaGraphExec_t frame_graph_fp8_exec = nullptr;

    // 3. Polymorphic FP8 3-Tier KDN (`LMKDN001`)
    std::string kdn_l3_dir;
    uint8_t* d_kdn_l1_arena = nullptr;
    size_t kdn_l1_hbm_bytes = 0;
    size_t kdn_l2_pinned_bytes = 0;
    std::vector<L1HbmSlot> l1_slots;
    std::deque<int> l1_lru;
    std::vector<L2PinnedSlot> l2_slots;
    std::deque<int> l2_lru;
    std::unordered_map<std::string, VoiceKdnMeta> kdn_dir;
    std::mutex mu;

    template <typename T>
    const T* resolve_weight(const std::string& name) const {
        auto it = tensor_dir.find(name);
        if (it == tensor_dir.end()) {
            std::fprintf(stderr, "[qwen_tts_cuda] FATAL: missing weight tensor '%s'\n", name.c_str());
            return nullptr;
        }
        return reinterpret_cast<const T*>(d_weight_arena + it->second.data_offset);
    }
};

namespace {

// ============================================================================
// cuBLAS / cuBLASLt GEMM Helpers (Row-Major Y[M, N] = X[M, K] @ W[N, K]^T)
// ============================================================================

int linear_bf16(
    OminixQwenTtsHandle* h,
    const __nv_bfloat16* W, // [N, K]
    const __nv_bfloat16* X, // [M, K]
    __nv_bfloat16* Y,       // [M, N]
    int M,
    int N,
    int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        h->cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));
    return 0;
}

// SM120 Native cuBLASLt FP8 (E4M3) Tensor-Core Linear for M=1 Decode (padded to M_pad=16)
int linear_fp8_sm120_decode(
    OminixQwenTtsHandle* h,
    const __nv_fp8_storage_t* W_fp8, // [N, K]
    const float* d_w_scale,          // device scalar FP32
    const __nv_bfloat16* X_bf16,     // [1, K]
    __nv_bfloat16* Y_bf16,           // [16, N] (writes row 0; caller uses row 0)
    int N,
    int K,
    const __nv_bfloat16* W_bf16_fallback) {
    quantize_row_bf16_to_fp8_pad16_kernel<<<1, 256, 0, h->stream>>>(
        X_bf16, h->d_fp8_act, h->d_fp8_act_scale, K);

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    constexpr int M_pad = 16;

    if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return linear_bf16(h, W_bf16_fallback, X_bf16, Y_bf16, 1, N, K);
    }
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &h->d_fp8_act_scale, sizeof(h->d_fp8_act_scale));

    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M_pad, K);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M_pad, N);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws_sz = kCublasWsSize;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        h->cublas_lt, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t mst = CUBLAS_STATUS_NOT_SUPPORTED;
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
        mst = cublasLtMatmul(
            h->cublas_lt, op_desc, &alpha,
            W_fp8, a_desc,
            h->d_fp8_act, b_desc,
            &beta,
            Y_bf16, c_desc,
            Y_bf16, c_desc,
            &heur.algo, h->d_cublas_ws, ws_sz, h->stream);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op_desc);

    if (mst != CUBLAS_STATUS_SUCCESS) {
        return linear_bf16(h, W_bf16_fallback, X_bf16, Y_bf16, 1, N, K);
    }
    return 0;
}

// ============================================================================
// Talker Prefill (seq_len >= 1) & Single-Frame Device Execution (CUDA Graph Body)
// ============================================================================

int run_talker_prefill(OminixQwenTtsHandle* h, const __nv_bfloat16* d_x_in, int start_pos, int seq_len) {
    if (seq_len <= 0 || start_pos + seq_len > kMaxTalkerSeq || seq_len > kMaxPrefill) return -1;
    if (d_x_in != h->d_prefill_x) {
        CUDA_CHECK(cudaMemcpyAsync(
            h->d_prefill_x, d_x_in,
            static_cast<size_t>(seq_len) * kTalkerHidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, h->stream));
    }

    for (int l = 0; l < kTalkerLayers; ++l) {
        const auto& lw = h->talker_L[l];
        __nv_bfloat16* lk = h->d_talker_k_cache + static_cast<size_t>(l) * kMaxTalkerSeq * kTalkerKVDim;
        __nv_bfloat16* lv = h->d_talker_v_cache + static_cast<size_t>(l) * kMaxTalkerSeq * kTalkerKVDim;

        rmsnorm_bf16_kernel<<<seq_len, 256, 0, h->stream>>>(
            h->d_prefill_x, lw.in_norm, h->d_norm, kTalkerHidden, kTalkerEps);

        if (linear_bf16(h, lw.qkv_w, h->d_norm, h->d_qkv, seq_len, kTalkerQKVDim, kTalkerHidden) != 0) return -2;

        dim3 qk_grid(seq_len, kTalkerQHeads + kTalkerKVHeads);
        qknorm_rope_kvwrite_kernel<<<qk_grid, kTalkerHeadDim, 0, h->stream>>>(
            h->d_qkv, lw.q_norm, lw.k_norm, lk, lv, start_pos, nullptr,
            kTalkerQHeads, kTalkerKVHeads, kTalkerHeadDim, kTalkerEps, kTalkerTheta);

        dim3 attn_grid(seq_len, kTalkerQHeads);
        prefill_causal_attn_kernel<<<attn_grid, 128, 0, h->stream>>>(
            h->d_qkv, lk, lv, h->d_attn_out, start_pos, seq_len,
            kTalkerQHeads, kTalkerKVHeads, kTalkerHeadDim, 0);

        if (linear_bf16(h, lw.o_w, h->d_attn_out, h->d_o_out, seq_len, kTalkerHidden, kTalkerQDim) != 0) return -2;

        int n_res = seq_len * kTalkerHidden;
        add_residual_bf16_kernel<<<(n_res + 255) / 256, 256, 0, h->stream>>>(h->d_prefill_x, h->d_o_out, n_res);

        rmsnorm_bf16_kernel<<<seq_len, 256, 0, h->stream>>>(
            h->d_prefill_x, lw.post_norm, h->d_norm, kTalkerHidden, kTalkerEps);

        if (linear_bf16(h, lw.gate_up_w, h->d_norm, h->d_gate_up, seq_len, kTalkerGateUpDim, kTalkerHidden) != 0) return -2;

        int n_swi = seq_len * kTalkerInter;
        swiglu_fused_bf16_kernel<<<(n_swi + 255) / 256, 256, 0, h->stream>>>(
            h->d_gate_up, h->d_swi, seq_len, kTalkerInter);

        if (linear_bf16(h, lw.down_w, h->d_swi, h->d_mlp_out, seq_len, kTalkerHidden, kTalkerInter) != 0) return -2;

        add_residual_bf16_kernel<<<(n_res + 255) / 256, 256, 0, h->stream>>>(h->d_prefill_x, h->d_mlp_out, n_res);
    }

    // Final RMSNorm on last token -> d_last_hidden
    const __nv_bfloat16* last_tok = h->d_prefill_x + static_cast<size_t>(seq_len - 1) * kTalkerHidden;
    rmsnorm_bf16_kernel<<<1, 256, 0, h->stream>>>(
        last_tok, h->w_talker_norm, h->d_last_hidden, kTalkerHidden, kTalkerEps);
    return 0;
}

int run_cp_one_pos(OminixQwenTtsHandle* h, const __nv_bfloat16* d_in_2048, int fixed_cp_pos) {
    if (linear_bf16(h, h->w_cp_proj_w, d_in_2048, h->d_cp_x, 1, kCpHidden, kTalkerHidden) != 0) return -2;
    add_bias_bf16_kernel<<<(kCpHidden + 255) / 256, 256, 0, h->stream>>>(h->d_cp_x, h->w_cp_proj_b, 1, kCpHidden);

    for (int l = 0; l < kCpLayers; ++l) {
        const auto& lw = h->cp_L[l];
        __nv_bfloat16* lk = h->d_cp_k_cache + static_cast<size_t>(l) * kCpMaxSeq * kCpKVDim;
        __nv_bfloat16* lv = h->d_cp_v_cache + static_cast<size_t>(l) * kCpMaxSeq * kCpKVDim;

        rmsnorm_bf16_kernel<<<1, 256, 0, h->stream>>>(h->d_cp_x, lw.in_norm, h->d_cp_norm, kCpHidden, kTalkerEps);
        if (linear_bf16(h, lw.qkv_w, h->d_cp_norm, h->d_cp_qkv, 1, kCpQKVDim, kCpHidden) != 0) return -2;

        dim3 qk_grid(1, kCpQHeads + kCpKVHeads);
        qknorm_rope_kvwrite_kernel<<<qk_grid, kCpHeadDim, 0, h->stream>>>(
            h->d_cp_qkv, lw.q_norm, lw.k_norm, lk, lv, fixed_cp_pos, nullptr,
            kCpQHeads, kCpKVHeads, kCpHeadDim, kTalkerEps, kTalkerTheta);

        gqa_decode_attn_kernel<<<kCpQHeads, 128, 0, h->stream>>>(
            h->d_cp_qkv, lk, lv, h->d_cp_attn, fixed_cp_pos, nullptr,
            kCpQHeads, kCpKVHeads, kCpHeadDim);

        if (linear_bf16(h, lw.o_w, h->d_cp_attn, h->d_cp_o, 1, kCpHidden, kCpQDim) != 0) return -2;
        add_residual_bf16_kernel<<<(kCpHidden + 255) / 256, 256, 0, h->stream>>>(h->d_cp_x, h->d_cp_o, kCpHidden);

        rmsnorm_bf16_kernel<<<1, 256, 0, h->stream>>>(h->d_cp_x, lw.post_norm, h->d_cp_norm, kCpHidden, kTalkerEps);
        if (linear_bf16(h, lw.gate_up_w, h->d_cp_norm, h->d_cp_gu, 1, kCpGateUpDim, kCpHidden) != 0) return -2;
        swiglu_fused_bf16_kernel<<<(kCpInter + 255) / 256, 256, 0, h->stream>>>(h->d_cp_gu, h->d_cp_swi, 1, kCpInter);
        if (linear_bf16(h, lw.down_w, h->d_cp_swi, h->d_cp_down, 1, kCpHidden, kCpInter) != 0) return -2;
        add_residual_bf16_kernel<<<(kCpHidden + 255) / 256, 256, 0, h->stream>>>(h->d_cp_x, h->d_cp_down, kCpHidden);
    }

    rmsnorm_bf16_kernel<<<1, 256, 0, h->stream>>>(h->d_cp_x, h->w_cp_norm, h->d_cp_norm, kCpHidden, kTalkerEps);
    return 0;
}

// One Complete 16-Codebook Frame Step (100% Static Pointers & Device-Driven Dynamic Pos — CUDA Graph Capturable!)
int record_one_frame_step(OminixQwenTtsHandle* h, bool use_fp8_talker) {
    // 1. Talker codec_head on current d_last_hidden -> d_logits -> sample group 0 (*d_code0)
    if (linear_bf16(h, h->w_codec_head, h->d_last_hidden, h->d_logits, 1, kTalkerVocab, kTalkerHidden) != 0) return -2;
    talker_sample_g0_kernel<<<1, 256, 0, h->stream>>>(
        h->d_logits, h->d_is_eos, h->d_code0, h->d_hist_g0, h->d_gen_step,
        h->d_min_new_frames, h->d_sample_params, h->d_topk_params, h->d_rng_state);

    // 2. CodePredictor 15-step autoregressive sub-loop (static CP positions 0..15)
    // Pos 0: talker d_last_hidden
    if (run_cp_one_pos(h, h->d_last_hidden, 0) != 0) return -2;
    // Pos 1: talker_codec_emb[*d_code0]
    lookup_embedding_by_ptr_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, h->stream>>>(
        h->w_codec_emb, h->d_code0, 0, kTalkerVocab, kTalkerHidden, h->d_cp_in_2048);
    if (run_cp_one_pos(h, h->d_cp_in_2048, 1) != 0) return -2;

    for (int g = 0; g < kCpGroups; ++g) {
        if (linear_bf16(h, h->w_cp_lm_head[g], h->d_cp_norm, h->d_cp_logits, 1, kCpVocab, kCpHidden) != 0) return -2;
        cp_sample_group_kernel<<<1, 256, 0, h->stream>>>(
            h->d_cp_logits, h->d_cp_codes, g, h->d_sample_params, h->d_topk_params, h->d_rng_state);
        if (g < kCpGroups - 1) {
            lookup_embedding_by_ptr_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, h->stream>>>(
                h->w_cp_codec_emb, h->d_cp_codes + g, g, kCpVocab, kTalkerHidden, h->d_cp_in_2048);
            if (run_cp_one_pos(h, h->d_cp_in_2048, g + 2) != 0) return -2;
        }
    }

    // 3. Commit 16 codes & accumulate 16-codebook embeddings + trailing text -> d_talker_x
    commit_frame_and_fuse_next_emb_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, h->stream>>>(
        h->d_is_eos, h->d_code0, h->d_cp_codes, h->d_gen_step, h->d_all_codes,
        h->w_codec_emb, h->w_cp_codec_emb, h->d_trailing_text, h->d_trailing_len,
        h->w_tts_pad_proj, h->d_talker_x);

    // 4. 28-Layer Talker Decode Step at dynamic *d_talker_pos -> updates d_last_hidden
    for (int l = 0; l < kTalkerLayers; ++l) {
        const auto& lw = h->talker_L[l];
        __nv_bfloat16* lk = h->d_talker_k_cache + static_cast<size_t>(l) * kMaxTalkerSeq * kTalkerKVDim;
        __nv_bfloat16* lv = h->d_talker_v_cache + static_cast<size_t>(l) * kMaxTalkerSeq * kTalkerKVDim;
        const float* sc_base = h->w_talker_fp8_scales ? (h->w_talker_fp8_scales + l * 4) : nullptr;

        rmsnorm_bf16_kernel<<<1, 256, 0, h->stream>>>(
            h->d_talker_x, lw.in_norm, h->d_norm, kTalkerHidden, kTalkerEps);

        if (use_fp8_talker && h->has_fp8_talker && sc_base) {
            if (linear_fp8_sm120_decode(h, lw.qkv_fp8, sc_base + 0, h->d_norm, h->d_qkv, kTalkerQKVDim, kTalkerHidden, lw.qkv_w) != 0) return -2;
        } else {
            if (linear_bf16(h, lw.qkv_w, h->d_norm, h->d_qkv, 1, kTalkerQKVDim, kTalkerHidden) != 0) return -2;
        }

        dim3 qk_grid(1, kTalkerQHeads + kTalkerKVHeads);
        qknorm_rope_kvwrite_kernel<<<qk_grid, kTalkerHeadDim, 0, h->stream>>>(
            h->d_qkv, lw.q_norm, lw.k_norm, lk, lv, 0, h->d_talker_pos,
            kTalkerQHeads, kTalkerKVHeads, kTalkerHeadDim, kTalkerEps, kTalkerTheta);

        gqa_decode_attn_kernel<<<kTalkerQHeads, 128, 0, h->stream>>>(
            h->d_qkv, lk, lv, h->d_attn_out, 0, h->d_talker_pos,
            kTalkerQHeads, kTalkerKVHeads, kTalkerHeadDim);

        if (use_fp8_talker && h->has_fp8_talker && sc_base) {
            if (linear_fp8_sm120_decode(h, lw.o_fp8, sc_base + 1, h->d_attn_out, h->d_o_out, kTalkerHidden, kTalkerQDim, lw.o_w) != 0) return -2;
        } else {
            if (linear_bf16(h, lw.o_w, h->d_attn_out, h->d_o_out, 1, kTalkerHidden, kTalkerQDim) != 0) return -2;
        }

        add_residual_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, h->stream>>>(
            h->d_talker_x, h->d_o_out, kTalkerHidden);

        rmsnorm_bf16_kernel<<<1, 256, 0, h->stream>>>(
            h->d_talker_x, lw.post_norm, h->d_norm, kTalkerHidden, kTalkerEps);

        if (use_fp8_talker && h->has_fp8_talker && sc_base) {
            if (linear_fp8_sm120_decode(h, lw.gate_up_fp8, sc_base + 2, h->d_norm, h->d_gate_up, kTalkerGateUpDim, kTalkerHidden, lw.gate_up_w) != 0) return -2;
        } else {
            if (linear_bf16(h, lw.gate_up_w, h->d_norm, h->d_gate_up, 1, kTalkerGateUpDim, kTalkerHidden) != 0) return -2;
        }

        swiglu_fused_bf16_kernel<<<(kTalkerInter + 255) / 256, 256, 0, h->stream>>>(
            h->d_gate_up, h->d_swi, 1, kTalkerInter);

        if (use_fp8_talker && h->has_fp8_talker && sc_base) {
            if (linear_fp8_sm120_decode(h, lw.down_fp8, sc_base + 3, h->d_swi, h->d_mlp_out, kTalkerHidden, kTalkerInter, lw.down_w) != 0) return -2;
        } else {
            if (linear_bf16(h, lw.down_w, h->d_swi, h->d_mlp_out, 1, kTalkerHidden, kTalkerInter) != 0) return -2;
        }

        add_residual_bf16_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, h->stream>>>(
            h->d_talker_x, h->d_mlp_out, kTalkerHidden);
    }

    rmsnorm_bf16_kernel<<<1, 256, 0, h->stream>>>(
        h->d_talker_x, h->w_talker_norm, h->d_last_hidden, kTalkerHidden, kTalkerEps);

    // 5. Advance *d_gen_step and *d_talker_pos on GPU if !*d_is_eos
    advance_step_counters_kernel<<<1, 1, 0, h->stream>>>(h->d_is_eos, h->d_gen_step, h->d_talker_pos);
    return 0;
}

// ============================================================================
// 12Hz AudioVAE Time-Major Tensor-Core GPU Window Decoder (T <= kMaxVaeChunk)
// ============================================================================

int decode_vae_window_gpu(OminixQwenTtsHandle* h, const int32_t* d_codes_t16, int T) {
    if (T <= 0 || T > kMaxVaeChunk) return -1;

    // 1. Pre-folded 16-table RVQ decode -> d_vae_buf0 [T, 512]
    vae_rvq_prefolded_sum_kernel<<<(T * 512 + 255) / 256, 256, 0, h->stream>>>(
        d_codes_t16, h->w_vae_rvq_table, h->d_vae_buf0, T);

    // 2. PreConv Causal Conv1d(512 -> 1024, K=3) -> d_vae_buf1 [T, 1024]
    {
        int64_t col_n = static_cast<int64_t>(T) * 3 * 512;
        vae_snake_im2col_kernel<<<static_cast<unsigned>((col_n + 255) / 256), 256, 0, h->stream>>>(
            h->d_vae_buf0, nullptr, nullptr, h->d_vae_col, T, 512, 3, 1);
        if (linear_bf16(h, h->w_vae_pre_conv_w, h->d_vae_col, h->d_vae_buf1, T, 1024, 3 * 512) != 0) return -2;
        add_bias_bf16_kernel<<<(T * 1024 + 255) / 256, 256, 0, h->stream>>>(
            h->d_vae_buf1, h->w_vae_pre_conv_b, T, 1024);
    }

    // 3. 8-Layer PreTransformer (sliding window = 72, hidden = 512)
    if (linear_bf16(h, h->w_vae_pt_in_w, h->d_vae_buf1, h->d_vae_buf0, T, 512, 1024) != 0) return -2;
    add_bias_bf16_kernel<<<(T * 512 + 255) / 256, 256, 0, h->stream>>>(h->d_vae_buf0, h->w_vae_pt_in_b, T, 512);

    for (int l = 0; l < kVaePtLayers; ++l) {
        const auto& lw = h->vae_pt_L[l];
        rmsnorm_bf16_kernel<<<T, 256, 0, h->stream>>>(h->d_vae_buf0, lw.in_norm, h->d_vae_buf1, 512, 1e-5f);
        if (linear_bf16(h, lw.qkv_w, h->d_vae_buf1, h->d_vae_col, T, kVaePtQKVDim, 512) != 0) return -2;

        dim3 qk_grid(T, kVaePtHeads + kVaePtHeads);
        qknorm_rope_kvwrite_kernel<<<qk_grid, kVaePtHeadDim, 0, h->stream>>>(
            h->d_vae_col, nullptr, nullptr, h->d_vae_pt_k, h->d_vae_pt_v, 0, nullptr,
            kVaePtHeads, kVaePtHeads, kVaePtHeadDim, 1e-5f, 10000.0f);

        dim3 attn_grid(T, kVaePtHeads);
        prefill_causal_attn_kernel<<<attn_grid, 128, 0, h->stream>>>(
            h->d_vae_col, h->d_vae_pt_k, h->d_vae_pt_v, h->d_vae_res, 0, T,
            kVaePtHeads, kVaePtHeads, kVaePtHeadDim, kVaeWindow);

        if (linear_bf16(h, lw.o_w, h->d_vae_res, h->d_vae_buf1, T, 512, kVaePtQDim) != 0) return -2;
        add_scaled_residual_bf16_kernel<<<(T * 512 + 255) / 256, 256, 0, h->stream>>>(
            h->d_vae_buf0, h->d_vae_buf1, lw.attn_scale, T, 512);

        rmsnorm_bf16_kernel<<<T, 256, 0, h->stream>>>(h->d_vae_buf0, lw.post_norm, h->d_vae_buf1, 512, 1e-5f);
        if (linear_bf16(h, lw.gate_up_w, h->d_vae_buf1, h->d_vae_col, T, kVaePtGateUpDim, 512) != 0) return -2;
        swiglu_fused_bf16_kernel<<<(T * kVaePtInter + 255) / 256, 256, 0, h->stream>>>(
            h->d_vae_col, h->d_vae_res, T, kVaePtInter);
        if (linear_bf16(h, lw.down_w, h->d_vae_res, h->d_vae_buf1, T, 512, kVaePtInter) != 0) return -2;
        add_scaled_residual_bf16_kernel<<<(T * 512 + 255) / 256, 256, 0, h->stream>>>(
            h->d_vae_buf0, h->d_vae_buf1, lw.mlp_scale, T, 512);
    }

    rmsnorm_bf16_kernel<<<T, 256, 0, h->stream>>>(h->d_vae_buf0, h->w_vae_pt_norm, h->d_vae_buf1, 512, 1e-5f);
    if (linear_bf16(h, h->w_vae_pt_out_w, h->d_vae_buf1, h->d_vae_buf0, T, 1024, 512) != 0) return -2;
    add_bias_bf16_kernel<<<(T * 1024 + 255) / 256, 256, 0, h->stream>>>(h->d_vae_buf0, h->w_vae_pt_out_b, T, 1024);

    // 4. Upsample 2x2 (4x total) + ConvNeXt(1024)
    int t_cur = T;
    for (int u = 0; u < 2; ++u) {
        const auto& up = h->vae_up[u];
        // TransConv1d(1024 -> 1024, K=2, stride=2): GEMM [t_cur, 1024] @ [2048, 1024]^T -> Z[t_cur, 2, 1024]
        if (linear_bf16(h, up.trans_w, h->d_vae_buf0, h->d_vae_col, t_cur, 2 * 1024, 1024) != 0) return -2;
        int64_t out_n = static_cast<int64_t>(t_cur) * 2 * 1024;
        vae_transposed_overlap_add_kernel<<<static_cast<unsigned>((out_n + 255) / 256), 256, 0, h->stream>>>(
            h->d_vae_col, up.trans_b, h->d_vae_buf0, t_cur, 2, 2, 1024);
        t_cur *= 2;

        // ConvNeXt: DWConv(k=7) + LayerNorm -> d_vae_buf1; pw1 + GELU -> d_vae_col; pw2 + gamma + res -> d_vae_buf0
        vae_convnext_dw_layernorm_kernel<<<t_cur, 256, 0, h->stream>>>(
            h->d_vae_buf0, up.dw_w, up.dw_b, up.ln_w, up.ln_b, h->d_vae_buf1, t_cur);
        if (linear_bf16(h, up.pw1_w, h->d_vae_buf1, h->d_vae_col, t_cur, 4096, 1024) != 0) return -2;
        vae_bias_gelu_bf16_kernel<<<(t_cur * 4096 + 255) / 256, 256, 0, h->stream>>>(
            h->d_vae_col, up.pw1_b, t_cur, 4096);
        if (linear_bf16(h, up.pw2_w, h->d_vae_col, h->d_vae_buf1, t_cur, 1024, 4096) != 0) return -2;
        vae_bias_gamma_res_bf16_kernel<<<(t_cur * 1024 + 255) / 256, 256, 0, h->stream>>>(
            h->d_vae_buf1, up.pw2_b, up.gamma, h->d_vae_buf0, t_cur, 1024);
    }

    // 5. Vocoder init CausalConv1d(1024 -> 1536, K=7)
    {
        int64_t col_n = static_cast<int64_t>(t_cur) * 7 * 1024;
        vae_snake_im2col_kernel<<<static_cast<unsigned>((col_n + 255) / 256), 256, 0, h->stream>>>(
            h->d_vae_buf0, nullptr, nullptr, h->d_vae_col, t_cur, 1024, 7, 1);
        if (linear_bf16(h, h->w_vae_voc_init_w, h->d_vae_col, h->d_vae_buf0, t_cur, 1536, 7 * 1024) != 0) return -2;
        add_bias_bf16_kernel<<<(t_cur * 1536 + 255) / 256, 256, 0, h->stream>>>(
            h->d_vae_buf0, h->w_vae_voc_init_b, t_cur, 1536);
    }

    // 6. 4 Vocoder Upsample + SnakeBeta Residual Blocks (rates 8, 5, 4, 3; C: 1536->768->384->192->96)
    const int rates[4] = {8, 5, 4, 3};
    const int c_ins[4] = {1536, 768, 384, 192};
    const int c_outs[4] = {768, 384, 192, 96};
    const int dilations[3] = {1, 3, 9};

    for (int b = 0; b < 4; ++b) {
        const auto& vb = h->vae_voc_B[b];
        int rate = rates[b];
        int cin = c_ins[b];
        int cout = c_outs[b];
        int k_tr = 2 * rate;

        // SnakeBeta(cin) -> d_vae_buf1
        int64_t in_n = static_cast<int64_t>(t_cur) * cin;
        vae_snake_im2col_kernel<<<static_cast<unsigned>((in_n + 255) / 256), 256, 0, h->stream>>>(
            h->d_vae_buf0, vb.snake_ea, vb.snake_ib, h->d_vae_buf1, t_cur, cin, 1, 1);

        // TransConv1d GEMM -> d_vae_col [t_cur, 2*rate, cout] -> overlap-add -> d_vae_buf0 [t_cur*rate, cout]
        if (linear_bf16(h, vb.trans_w, h->d_vae_buf1, h->d_vae_col, t_cur, k_tr * cout, cin) != 0) return -2;
        int64_t tr_out_n = static_cast<int64_t>(t_cur) * rate * cout;
        vae_transposed_overlap_add_kernel<<<static_cast<unsigned>((tr_out_n + 255) / 256), 256, 0, h->stream>>>(
            h->d_vae_col, vb.trans_b, h->d_vae_buf0, t_cur, rate, k_tr, cout);
        t_cur *= rate;

        for (int r = 0; r < 3; ++r) {
            const auto& ru = vb.ru[r];
            int64_t col1_n = static_cast<int64_t>(t_cur) * 7 * cout;
            vae_snake_im2col_kernel<<<static_cast<unsigned>((col1_n + 255) / 256), 256, 0, h->stream>>>(
                h->d_vae_buf0, ru.act1_ea, ru.act1_ib, h->d_vae_col, t_cur, cout, 7, dilations[r]);
            if (linear_bf16(h, ru.c1_w, h->d_vae_col, h->d_vae_buf1, t_cur, cout, 7 * cout) != 0) return -2;
            add_bias_bf16_kernel<<<static_cast<unsigned>((static_cast<int64_t>(t_cur) * cout + 255) / 256), 256, 0, h->stream>>>(
                h->d_vae_buf1, ru.c1_b, t_cur, cout);

            int64_t act2_n = static_cast<int64_t>(t_cur) * cout;
            vae_snake_im2col_kernel<<<static_cast<unsigned>((act2_n + 255) / 256), 256, 0, h->stream>>>(
                h->d_vae_buf1, ru.act2_ea, ru.act2_ib, h->d_vae_res, t_cur, cout, 1, 1);
            if (linear_bf16(h, ru.c2_w, h->d_vae_res, h->d_vae_buf1, t_cur, cout, cout) != 0) return -2;
            vae_bias_res_bf16_kernel<<<static_cast<unsigned>((act2_n + 255) / 256), 256, 0, h->stream>>>(
                h->d_vae_buf1, ru.c2_b, h->d_vae_buf0, act2_n, cout);
        }
    }

    // 7. Fused Zero-Im2col Final SnakeBeta(96) + CausalConv1d(96->1, K=7) + Clamp(-1, 1) -> d_vae_pcm [T * 1920]
    vae_final_snake_conv_clamp_kernel<<<(t_cur + 255) / 256, 256, 0, h->stream>>>(
        h->d_vae_buf0, h->w_vae_final_ea, h->w_vae_final_ib,
        h->w_vae_final_w_tap, h->w_vae_final_b, h->d_vae_pcm, t_cur);
    return 0;
}

// ============================================================================
// Text Projection Helper on GPU: token_ids [n] -> d_out [n, 2048]
// ============================================================================

int project_text_tokens_gpu(OminixQwenTtsHandle* h, const int32_t* h_ids, int n_tok, __nv_bfloat16* d_out) {
    if (n_tok <= 0) return 0;
    if (n_tok > kMaxPrefill) return -1;
    CUDA_CHECK(cudaMemcpyAsync(h->d_tok_ids, h_ids, n_tok * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream));
    int n_el = n_tok * kTalkerHidden;
    gather_text_emb_kernel<<<(n_el + 255) / 256, 256, 0, h->stream>>>(h->w_text_emb, h->d_tok_ids, h->d_norm, n_tok);
    if (linear_bf16(h, h->w_tp_fc1_w, h->d_norm, h->d_o_out, n_tok, kTalkerHidden, kTalkerHidden) != 0) return -2;
    add_bias_bf16_kernel<<<(n_el + 255) / 256, 256, 0, h->stream>>>(h->d_o_out, h->w_tp_fc1_b, n_tok, kTalkerHidden);
    silu_inplace_bf16_kernel<<<(n_el + 255) / 256, 256, 0, h->stream>>>(h->d_o_out, n_el);
    if (linear_bf16(h, h->w_tp_fc2_w, h->d_o_out, d_out, n_tok, kTalkerHidden, kTalkerHidden) != 0) return -2;
    add_bias_bf16_kernel<<<(n_el + 255) / 256, 256, 0, h->stream>>>(d_out, h->w_tp_fc2_b, n_tok, kTalkerHidden);
    return 0;
}

// ============================================================================
// Prefill Embedding Builders on GPU
// ============================================================================

__global__ void build_customvoice_rows_kernel(
    const __nv_bfloat16* __restrict__ role_proj,    // [3, 2048]
    const __nv_bfloat16* __restrict__ tts_pad_proj, // [2048]
    const __nv_bfloat16* __restrict__ tts_bos_proj, // [2048]
    const __nv_bfloat16* __restrict__ tts_eos_proj, // [2048]
    const __nv_bfloat16* __restrict__ codec_emb,    // [3072, 2048]
    const __nv_bfloat16* __restrict__ text_proj,    // [n_text, 2048]
    int n_text,
    int lang_id,
    int spk_id,
    __nv_bfloat16* __restrict__ out_prefill) {      // [11 + n_text, 2048]
    int total_rows = 11 + n_text;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_rows * kTalkerHidden) return;
    int r = idx / kTalkerHidden;
    int d = idx % kTalkerHidden;

    if (r < 3) {
        out_prefill[idx] = role_proj[idx];
        return;
    }
    if (r < 9) {
        int i = r - 3;
        int ctags[6] = {kCodecThinkId, kCodecThinkBosId, lang_id, kCodecThinkEosId, spk_id, kCodecPadId};
        float t_part = (i < 5) ? __bfloat162float(tts_pad_proj[d]) : __bfloat162float(tts_bos_proj[d]);
        float c_part = __bfloat162float(codec_emb[static_cast<size_t>(ctags[i]) * kTalkerHidden + d]);
        out_prefill[idx] = __float2bfloat16(t_part + c_part);
        return;
    }
    float pad_c = __bfloat162float(codec_emb[static_cast<size_t>(kCodecPadId) * kTalkerHidden + d]);
    if (r < 9 + n_text) {
        int ti = r - 9;
        float tv = __bfloat162float(text_proj[static_cast<size_t>(ti) * kTalkerHidden + d]);
        out_prefill[idx] = __float2bfloat16(tv + pad_c);
        return;
    }
    if (r == 9 + n_text) {
        out_prefill[idx] = __float2bfloat16(__bfloat162float(tts_eos_proj[d]) + pad_c);
        return;
    }
    float bos_c = __bfloat162float(codec_emb[static_cast<size_t>(kCodecBosId) * kTalkerHidden + d]);
    out_prefill[idx] = __float2bfloat16(__bfloat162float(tts_pad_proj[d]) + bos_c);
}

// Build streaming ICL prefill (or suffix starting at `start_icl_idx`) + trailing_text
__global__ void build_icl_rows_kernel(
    const __nv_bfloat16* __restrict__ role_proj,       // [3, 2048]
    const __nv_bfloat16* __restrict__ tts_pad_proj,    // [2048]
    const __nv_bfloat16* __restrict__ tts_bos_proj,    // [2048]
    const __nv_bfloat16* __restrict__ tts_eos_proj,    // [2048]
    const __nv_bfloat16* __restrict__ codec_emb,       // [3072, 2048]
    const __nv_bfloat16* __restrict__ spk_emb,         // [2048] or nullptr
    const __nv_bfloat16* __restrict__ all_text_proj,   // [n_all_text, 2048]
    int n_all_text,
    const __nv_bfloat16* __restrict__ codec_embed_sum, // [codec_lens, 2048] (1 + n_ref_frames)
    int codec_lens,
    int lang_id,
    int include_header,                                // 1 = full from pos 0, 0 = suffix from start_icl_idx
    int start_icl_idx,                                 // for OASP incremental prefill: n_ref_text
    int icl_end_idx,                                   // total icl positions to emit up to
    __nv_bfloat16* __restrict__ out_prefill) {
    int hdr_rows = include_header ? (3 + (spk_emb ? 6 : 5)) : 0;
    int icl_rows = icl_end_idx - start_icl_idx;
    int total_rows = hdr_rows + icl_rows;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_rows * kTalkerHidden) return;
    int r = idx / kTalkerHidden;
    int d = idx % kTalkerHidden;

    if (include_header) {
        if (r < 3) {
            out_prefill[idx] = role_proj[idx];
            return;
        }
        int m_len = spk_emb ? 6 : 5;
        if (r < 3 + m_len) {
            int i = r - 3;
            float t_part = (i < m_len - 1) ? __bfloat162float(tts_pad_proj[d]) : __bfloat162float(tts_bos_proj[d]);
            float c_part = 0.0f;
            if (spk_emb && i == 4) {
                c_part = __bfloat162float(spk_emb[d]);
            } else {
                int ctags_spk[6] = {kCodecThinkId, kCodecThinkBosId, lang_id, kCodecThinkEosId, -1, kCodecPadId};
                int ctags_nospk[5] = {kCodecThinkId, kCodecThinkBosId, lang_id, kCodecThinkEosId, kCodecPadId};
                int cid = spk_emb ? ctags_spk[i] : ctags_nospk[i];
                c_part = __bfloat162float(codec_emb[static_cast<size_t>(cid) * kTalkerHidden + d]);
            }
            out_prefill[idx] = __float2bfloat16(t_part + c_part);
            return;
        }
    }

    int icl_i = start_icl_idx + (r - hdr_rows);
    int text_lens = n_all_text + 1; // +1 for tts_eos
    float tv = 0.0f;
    if (icl_i < n_all_text) {
        tv = __bfloat162float(all_text_proj[static_cast<size_t>(icl_i) * kTalkerHidden + d]);
    } else if (icl_i == n_all_text) {
        tv = __bfloat162float(tts_eos_proj[d]);
    } else {
        tv = __bfloat162float(tts_pad_proj[d]);
    }
    (void)text_lens;

    float cv = (icl_i < codec_lens)
                   ? __bfloat162float(codec_embed_sum[static_cast<size_t>(icl_i) * kTalkerHidden + d])
                   : __bfloat162float(codec_emb[static_cast<size_t>(kCodecPadId) * kTalkerHidden + d]);
    out_prefill[idx] = __float2bfloat16(tv + cv);
}

__global__ void build_trailing_text_kernel(
    const __nv_bfloat16* __restrict__ all_text_proj,
    int n_all_text,
    const __nv_bfloat16* __restrict__ tts_eos_proj,
    int codec_lens,
    int trailing_len,
    __nv_bfloat16* __restrict__ out_trailing) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= trailing_len * kTalkerHidden) return;
    int r = idx / kTalkerHidden;
    int d = idx % kTalkerHidden;
    int src_i = codec_lens + r;
    if (src_i < n_all_text) {
        out_trailing[idx] = all_text_proj[static_cast<size_t>(src_i) * kTalkerHidden + d];
    } else {
        out_trailing[idx] = tts_eos_proj[d];
    }
}

// ============================================================================
// Shared Autoregressive CUDA Graph Loop + Streaming Low-TTFA AudioVAE Execution
// ============================================================================

int execute_decode_and_stream_vae(
    OminixQwenTtsHandle* h,
    int initial_talker_pos,
    int trailing_len,
    const int32_t* ref_tail_codes_t16, // optional [n_ref_tail * 16] for ICL seam context
    int n_ref_tail,
    const QwenTtsSamplingCfg* cfg,
    QwenTtsStreamCallback cb,
    void* user_data,
    int32_t* codes_out_t16,
    float* pcm_out,
    int32_t max_pcm_samples,
    std::chrono::high_resolution_clock::time_point t_req_start,
    double prefill_ms,
    double kdn_restore_ms,
    int32_t kdn_hit_tier,
    QwenTtsSynthMetrics* metrics_out) {
    QwenTtsSamplingCfg scfg{};
    if (cfg) {
        scfg = *cfg;
    } else {
        scfg.max_new_frames = 128;
        scfg.min_new_frames = 2;
        scfg.greedy = 1;
        scfg.temperature = 0.9f;
        scfg.top_k = 50;
        scfg.repetition_penalty = 1.05f;
        scfg.cp_temperature = 0.9f;
        scfg.cp_top_k = 50;
        scfg.seed = 42;
        scfg.first_chunk_frames = 4;
        scfg.stream_chunk_frames = 24;
        scfg.use_cuda_graph = 1;
        scfg.use_fp8_gemm = 0;
    }

    int max_frames = std::min(std::max(scfg.max_new_frames, 1), kMaxGenFrames);
    if (initial_talker_pos + max_frames >= kMaxTalkerSeq) {
        max_frames = std::max(1, kMaxTalkerSeq - initial_talker_pos - 1);
    }
    int first_chunk = std::max(1, std::min(scfg.first_chunk_frames > 0 ? scfg.first_chunk_frames : 4, max_frames));
    int stream_chunk = std::max(4, scfg.stream_chunk_frames > 0 ? scfg.stream_chunk_frames : 24);

    // Upload initial scalars in one small async H2D burst
    h->h_pinned_scalars[0] = initial_talker_pos;
    h->h_pinned_scalars[1] = 0; // gen_step
    h->h_pinned_scalars[2] = std::max(0, scfg.min_new_frames);
    h->h_pinned_scalars[3] = trailing_len;
    h->h_pinned_scalars[4] = 0; // is_eos
    h->h_pinned_scalars[5] = std::max(1, scfg.top_k);
    h->h_pinned_scalars[6] = std::max(1, scfg.cp_top_k);
    CUDA_CHECK(cudaMemcpyAsync(h->d_talker_pos, h->h_pinned_scalars + 0, 5 * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream));
    CUDA_CHECK(cudaMemcpyAsync(h->d_topk_params, h->h_pinned_scalars + 5, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream));

    float sparams[4] = {
        scfg.temperature > 0.0f ? scfg.temperature : 0.9f,
        scfg.repetition_penalty > 0.0f ? scfg.repetition_penalty : 1.0f,
        scfg.cp_temperature > 0.0f ? scfg.cp_temperature : 0.9f,
        scfg.greedy ? 1.0f : 0.0f,
    };
    CUDA_CHECK(cudaMemcpyAsync(h->d_sample_params, sparams, sizeof(sparams), cudaMemcpyHostToDevice, h->stream));
    uint64_t seed = scfg.seed ? scfg.seed : 0x9E3779B97F4A7C15ULL;
    CUDA_CHECK(cudaMemcpyAsync(h->d_rng_state, &seed, sizeof(uint64_t), cudaMemcpyHostToDevice, h->stream));

    cudaGraphExec_t active_graph = (scfg.use_fp8_gemm && h->frame_graph_fp8_exec)
                                       ? h->frame_graph_fp8_exec
                                       : h->frame_graph_bf16_exec;

    double decode_loop_ms = 0.0;
    double vocoder_ms = 0.0;
    double ttfa_ms = -1.0;
    int emitted_frames = 0;
    int chunk_idx = 0;
    int total_pcm_written = 0;
    bool cancelled = false;

    auto emit_audio_up_to = [&](int gen_end) -> int {
        if (gen_end <= emitted_frames) return 0;
        auto tv0 = std::chrono::high_resolution_clock::now();

        // Build sliding-window context [left_ctx + new_frames] <= kVaeChunkSize (96)
        int new_f = gen_end - emitted_frames;
        int max_ctx = kVaeChunkSize - new_f;
        int gen_ctx_start = std::max(0, emitted_frames - std::min(kVaeOverlap, std::max(0, max_ctx)));
        int used_gen_ctx = emitted_frames - gen_ctx_start;
        int avail_ref_ctx = std::max(0, std::min(n_ref_tail, max_ctx - used_gen_ctx));
        int win_frames = avail_ref_ctx + (gen_end - gen_ctx_start);

        if (avail_ref_ctx > 0 && ref_tail_codes_t16 != nullptr) {
            const int32_t* ref_src = ref_tail_codes_t16 + (n_ref_tail - avail_ref_ctx) * 16;
            CUDA_CHECK(cudaMemcpyAsync(
                h->d_vae_codes, ref_src,
                static_cast<size_t>(avail_ref_ctx) * 16 * sizeof(int32_t),
                cudaMemcpyHostToDevice, h->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(
            h->d_vae_codes + avail_ref_ctx * 16,
            h->d_all_codes + gen_ctx_start * 16,
            static_cast<size_t>(gen_end - gen_ctx_start) * 16 * sizeof(int32_t),
            cudaMemcpyDeviceToDevice, h->stream));

        if (decode_vae_window_gpu(h, h->d_vae_codes, win_frames) != 0) return -2;

        int skip_samples = (avail_ref_ctx + used_gen_ctx) * kVaeUpsampleRate;
        int keep_samples = new_f * kVaeUpsampleRate;
        CUDA_CHECK(cudaMemcpyAsync(
            h->h_pinned_pcm,
            h->d_vae_pcm + skip_samples,
            static_cast<size_t>(keep_samples) * sizeof(float),
            cudaMemcpyDeviceToHost, h->stream));
        CUDA_CHECK(cudaStreamSynchronize(h->stream));

        auto tv1 = std::chrono::high_resolution_clock::now();
        vocoder_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        double elapsed_ms = std::chrono::duration<double, std::milli>(tv1 - t_req_start).count();
        if (chunk_idx == 0) ttfa_ms = elapsed_ms;

        if (pcm_out && total_pcm_written < max_pcm_samples) {
            int to_copy = std::min(keep_samples, max_pcm_samples - total_pcm_written);
            std::memcpy(pcm_out + total_pcm_written, h->h_pinned_pcm, static_cast<size_t>(to_copy) * sizeof(float));
        }
        total_pcm_written += keep_samples;
        emitted_frames = gen_end;

        if (cb) {
            int keep_going = cb(h->h_pinned_pcm, keep_samples, chunk_idx, elapsed_ms, user_data);
            if (!keep_going) cancelled = true;
        }
        chunk_idx++;
        return 0;
    };

    int launched_steps = 0;
    int valid_frames = 0;
    while (launched_steps < max_frames && !cancelled) {
        if (h->external_yield_flag && *(h->external_yield_flag) != 0) {
            while (*(h->external_yield_flag) != 0) {
                usleep(50);
            }
        }

        // Launch micro-batch of frames without CPU-GPU sync (first chunk = first_chunk frames for ultra-low TTFA!)
        int target_next = (emitted_frames == 0)
                              ? first_chunk
                              : std::min(max_frames, emitted_frames + std::min(stream_chunk, 8));
        int batch_steps = std::max(1, target_next - launched_steps);

        auto td0 = std::chrono::high_resolution_clock::now();
        for (int b = 0; b < batch_steps; ++b) {
            if (scfg.use_cuda_graph && active_graph) {
                CUDA_CHECK(cudaGraphLaunch(active_graph, h->stream));
            } else {
                if (record_one_frame_step(h, scfg.use_fp8_gemm != 0) != 0) return -2;
            }
        }
        // Read back 2 scalars: [gen_step, is_eos]
        CUDA_CHECK(cudaMemcpyAsync(h->h_pinned_scalars + 8, h->d_gen_step, sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream));
        CUDA_CHECK(cudaMemcpyAsync(h->h_pinned_scalars + 9, h->d_is_eos, sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream));
        CUDA_CHECK(cudaStreamSynchronize(h->stream));
        auto td1 = std::chrono::high_resolution_clock::now();
        decode_loop_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        launched_steps += batch_steps;
        valid_frames = h->h_pinned_scalars[8];
        bool hit_eos = (h->h_pinned_scalars[9] != 0);

        if ((emitted_frames == 0 && valid_frames >= first_chunk) ||
            (emitted_frames > 0 && valid_frames - emitted_frames >= stream_chunk) ||
            (hit_eos && valid_frames > emitted_frames) ||
            (launched_steps >= max_frames && valid_frames > emitted_frames)) {
            while (emitted_frames < valid_frames && !cancelled) {
                int step_end = std::min(valid_frames, emitted_frames + (kVaeChunkSize - kVaeOverlap));
                if (emitted_frames == 0) step_end = std::min(valid_frames, std::max(first_chunk, kVaeChunkSize - kVaeOverlap));
                if (emit_audio_up_to(step_end) != 0) return -2;
                if (emitted_frames == first_chunk && !hit_eos && launched_steps < max_frames) break;
            }
        }
        if (hit_eos) break;
    }

    while (!cancelled && emitted_frames < valid_frames) {
        int step_end = std::min(valid_frames, emitted_frames + (kVaeChunkSize - kVaeOverlap));
        if (emit_audio_up_to(step_end) != 0) return -2;
    }

    if (codes_out_t16 && valid_frames > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            h->h_pinned_codes, h->d_all_codes,
            static_cast<size_t>(valid_frames) * 16 * sizeof(int32_t),
            cudaMemcpyDeviceToHost, h->stream));
        CUDA_CHECK(cudaStreamSynchronize(h->stream));
        std::memcpy(codes_out_t16, h->h_pinned_codes, static_cast<size_t>(valid_frames) * 16 * sizeof(int32_t));
    }

    auto t_req_end = std::chrono::high_resolution_clock::now();
    double e2e_ms = std::chrono::duration<double, std::milli>(t_req_end - t_req_start).count();
    if (ttfa_ms < 0.0) ttfa_ms = e2e_ms;

    if (metrics_out) {
        metrics_out->ttfa_ms = ttfa_ms;
        metrics_out->prefill_ms = prefill_ms;
        metrics_out->decode_loop_ms = decode_loop_ms;
        metrics_out->vocoder_ms = vocoder_ms;
        metrics_out->e2e_ms = e2e_ms;
        metrics_out->kdn_restore_ms = kdn_restore_ms;
        metrics_out->kdn_hit_tier = kdn_hit_tier;
        metrics_out->n_frames = valid_frames;
        metrics_out->n_samples = total_pcm_written;
        metrics_out->runtime_malloc_cnt = 0;
    }
    return 0;
}

// ============================================================================
// Polymorphic FP8 3-Tier KDN (`LMKDN001`) Serialization & O_DIRECT NVMe Helpers
// ============================================================================

std::string kdn_l3_file_path(const std::string& dir, const std::string& key) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "tts_%016llx.kdn", static_cast<unsigned long long>(fnv1a_hash64(key.c_str())));
    return dir + "/" + buf;
}

// Binary payload layout inside LMKDN001 frame:
//   [32B sub-header: int32 prefix_kv_len, n_ref_text, n_ref_frames, lang_id, has_spk, rsv0, rsv1, rsv2]
//   [kv_fp8: 2 * 28 * prefix_kv_len * 1024] (64-aligned)
//   [kv_scales: (kv_elems / 64) * 4]
//   [ce_fp8: (1 + n_ref_frames) * 2048]
//   [ce_scales: (ce_elems / 64) * 4]
//   [ref_codes: n_ref_frames * 16 * 4]
//   [spk_bf16: 2048 * 2]
size_t compute_kdn_payload_bytes(int prefix_kv_len, int n_ref_frames) {
    size_t kv_elems = static_cast<size_t>(2) * kTalkerLayers * prefix_kv_len * kTalkerKVDim;
    size_t kv_groups = (kv_elems + kFp8BlockSize - 1) / kFp8BlockSize;
    size_t ce_elems = static_cast<size_t>(1 + n_ref_frames) * kTalkerHidden;
    size_t ce_groups = (ce_elems + kFp8BlockSize - 1) / kFp8BlockSize;
    return 32ULL + kv_elems + kv_groups * 4ULL + ce_elems + ce_groups * 4ULL +
           static_cast<size_t>(n_ref_frames) * 16ULL * 4ULL + kTalkerHidden * 2ULL;
}

std::string build_lmkdn_json_header(const VoiceKdnMeta& m, size_t payload_bytes) {
    size_t kv_elems = static_cast<size_t>(2) * kTalkerLayers * m.prefix_kv_len * kTalkerKVDim;
    size_t kv_sc_bytes = ((kv_elems + 63) / 64) * 4;
    size_t ce_elems = static_cast<size_t>(1 + m.n_ref_frames) * kTalkerHidden;
    size_t ce_sc_bytes = ((ce_elems + 63) / 64) * 4;
    size_t off_kv = 32;
    size_t off_kv_sc = off_kv + kv_elems;
    size_t off_ce = off_kv_sc + kv_sc_bytes;
    size_t off_ce_sc = off_ce + ce_elems;
    size_t off_rc = off_ce_sc + ce_sc_bytes;
    size_t off_spk = off_rc + static_cast<size_t>(m.n_ref_frames) * 16 * 4;
    (void)payload_bytes;

    char json[1536];
    std::snprintf(
        json, sizeof(json),
        "{\"schema_version\":1,\"key\":\"%s\",\"ctx_id\":\"ctx_%s\",\"parent_ctx_id\":null,"
        "\"model_id\":\"Qwen/Qwen3-TTS-12Hz-1.7B\",\"artifact_kind\":\"causal_paged_kv\","
        "\"wire_dtype\":\"fp8_e4m3\",\"token_or_frame_count\":%d,"
        "\"semantic_tier\":\"icl_voice_clone_prefix_and_cond_bundle\",\"created_unix_ms\":1798444800000,"
        "\"tensors\":["
        "{\"name\":\"talker_28l_kv_fp8\",\"shape\":[2,28,%d,1024],\"dtype\":\"fp8_e4m3\","
        "\"data_offset\":%zu,\"data_bytes\":%zu,\"scale_offset\":%zu,\"scale_bytes\":%zu},"
        "{\"name\":\"ref_codec_sum_fp8\",\"shape\":[%d,2048],\"dtype\":\"fp8_e4m3\","
        "\"data_offset\":%zu,\"data_bytes\":%zu,\"scale_offset\":%zu,\"scale_bytes\":%zu},"
        "{\"name\":\"ref_codes_bundle\",\"shape\":[%d,16],\"dtype\":\"bf16\","
        "\"data_offset\":%zu,\"data_bytes\":%zu,\"scale_offset\":null,\"scale_bytes\":null},"
        "{\"name\":\"speaker_emb_bf16\",\"shape\":[2048],\"dtype\":\"bf16\","
        "\"data_offset\":%zu,\"data_bytes\":%d,\"scale_offset\":null,\"scale_bytes\":null}"
        "]}",
        m.key.c_str(), m.key.c_str(), m.prefix_kv_len,
        m.prefix_kv_len, off_kv, kv_elems, off_kv_sc, kv_sc_bytes,
        1 + m.n_ref_frames, off_ce, ce_elems, off_ce_sc, ce_sc_bytes,
        m.n_ref_frames, off_rc, static_cast<size_t>(m.n_ref_frames) * 64,
        off_spk, kTalkerHidden * 2);
    return std::string(json);
}

int write_l3_odirect_atomic(const std::string& l3_dir, const std::string& key, const uint8_t* frame, size_t len, bool* used_odirect) {
    mkdir(l3_dir.c_str(), 0775);
    std::string final_p = kdn_l3_file_path(l3_dir, key);
    std::string tmp_p = final_p + ".tmp";

    size_t aligned_len = align4096(len);
    void* aligned_buf = nullptr;
    if (posix_memalign(&aligned_buf, 4096, aligned_len) != 0 || !aligned_buf) return -1;
    std::memset(aligned_buf, 0, aligned_len);
    std::memcpy(aligned_buf, frame, len);

    bool od = false;
#ifdef __linux__
    int fd = open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd >= 0) {
        od = true;
    } else {
        fd = open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    }
#else
    int fd = open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
    if (fd < 0) {
        std::free(aligned_buf);
        return -1;
    }
    size_t written = 0;
    while (written < aligned_len) {
        ssize_t w = write(fd, static_cast<const uint8_t*>(aligned_buf) + written, aligned_len - written);
        if (w <= 0) { close(fd); std::free(aligned_buf); return -1; }
        written += static_cast<size_t>(w);
    }
    fsync(fd);
    close(fd);
    std::free(aligned_buf);
    if (rename(tmp_p.c_str(), final_p.c_str()) != 0) return -1;
    if (used_odirect) *used_odirect = od;
    return 0;
}

int read_l3_odirect_frame(const std::string& l3_dir, const std::string& key, std::vector<uint8_t>& out_frame) {
    std::string p = kdn_l3_file_path(l3_dir, key);
    struct stat st{};
    if (stat(p.c_str(), &st) != 0 || st.st_size < 24) return -1;
    size_t aligned_len = align4096(static_cast<size_t>(st.st_size));
    void* aligned_buf = nullptr;
    if (posix_memalign(&aligned_buf, 4096, aligned_len) != 0 || !aligned_buf) return -1;

#ifdef __linux__
    int fd = open(p.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) fd = open(p.c_str(), O_RDONLY);
#else
    int fd = open(p.c_str(), O_RDONLY);
#endif
    if (fd < 0) { std::free(aligned_buf); return -1; }

    size_t rd = 0;
    while (rd < static_cast<size_t>(st.st_size)) {
        ssize_t r = read(fd, static_cast<uint8_t*>(aligned_buf) + rd, aligned_len - rd);
        if (r <= 0) break;
        rd += static_cast<size_t>(r);
    }
    close(fd);
    if (rd < 24) { std::free(aligned_buf); return -1; }

    const uint8_t* raw = static_cast<const uint8_t*>(aligned_buf);
    if (std::memcmp(raw, "LMKDN001", 8) != 0) { std::free(aligned_buf); return -1; }
    uint32_t hdr_len = 0;
    uint64_t pay_len = 0;
    uint32_t exp_crc = 0;
    std::memcpy(&hdr_len, raw + 8, 4);
    std::memcpy(&pay_len, raw + 12, 8);
    std::memcpy(&exp_crc, raw + 20, 4);
    size_t exact = 24ULL + hdr_len + static_cast<size_t>(pay_len);
    if (rd < exact) { std::free(aligned_buf); return -1; }

    uint32_t crc = crc32_ieee_update(0, raw + 24, hdr_len + static_cast<size_t>(pay_len));
    if (crc != exp_crc) {
        std::fprintf(stderr, "[qwen_tts_cuda] LMKDN001 L3 CRC32 mismatch!\n");
        std::free(aligned_buf);
        return -1;
    }
    out_frame.assign(raw, raw + exact);
    std::free(aligned_buf);
    return 0;
}

int allocate_l2_slot(OminixQwenTtsHandle* h, const std::string& key) {
    // Reuse existing if already present
    auto it = h->kdn_dir.find(key);
    if (it != h->kdn_dir.end() && it->second.l2_slot >= 0) {
        int sl = it->second.l2_slot;
        h->l2_lru.erase(std::remove(h->l2_lru.begin(), h->l2_lru.end(), sl), h->l2_lru.end());
        h->l2_lru.push_back(sl);
        return sl;
    }
    for (size_t i = 0; i < h->l2_slots.size(); ++i) {
        if (!h->l2_slots[i].occupied) {
            h->l2_slots[i].occupied = true;
            h->l2_slots[i].key = key;
            h->l2_lru.push_back(static_cast<int>(i));
            return static_cast<int>(i);
        }
    }
    if (h->l2_lru.empty()) return -1;
    int victim = h->l2_lru.front();
    h->l2_lru.pop_front();
    std::string vkey = h->l2_slots[victim].key;
    auto vit = h->kdn_dir.find(vkey);
    if (vit != h->kdn_dir.end()) {
        if (!vit->second.on_l3_nvme && h->l2_slots[victim].frame_len > 0) {
            bool od = false;
            if (write_l3_odirect_atomic(h->kdn_l3_dir, vkey, h->l2_slots[victim].h_pinned_frame,
                                        h->l2_slots[victim].frame_len, &od) == 0) {
                vit->second.on_l3_nvme = true;
                vit->second.l3_used_o_direct = od;
            }
        }
        vit->second.l2_slot = -1;
    }
    h->l2_slots[victim].occupied = true;
    h->l2_slots[victim].key = key;
    h->l2_lru.push_back(victim);
    return victim;
}

int serialize_l1_slot_to_l2(OminixQwenTtsHandle* h, VoiceKdnMeta& m, int l1_idx, int l2_idx) {
    const auto& s1 = h->l1_slots[l1_idx];
    auto& s2 = h->l2_slots[l2_idx];
    size_t pay_len = compute_kdn_payload_bytes(m.prefix_kv_len, m.n_ref_frames);
    std::string hdr = build_lmkdn_json_header(m, pay_len);
    uint32_t hdr_len = static_cast<uint32_t>(hdr.size());
    uint64_t pay_len_u64 = static_cast<uint64_t>(pay_len);
    size_t total_frame = 24ULL + hdr_len + pay_len;
    if (total_frame > s2.capacity) return -1;

    uint8_t* dst = s2.h_pinned_frame;
    std::memcpy(dst, "LMKDN001", 8);
    std::memcpy(dst + 8, &hdr_len, 4);
    std::memcpy(dst + 12, &pay_len_u64, 8);
    std::memcpy(dst + 24, hdr.data(), hdr_len);

    uint8_t* pay = dst + 24 + hdr_len;
    int32_t sub[8] = {m.prefix_kv_len, m.n_ref_text, m.n_ref_frames, m.language_codec_id, m.has_spk ? 1 : 0, 0, 0, 0};
    std::memcpy(pay, sub, 32);

    size_t kv_elems = static_cast<size_t>(2) * kTalkerLayers * m.prefix_kv_len * kTalkerKVDim;
    size_t kv_sc_bytes = ((kv_elems + 63) / 64) * 4;
    size_t ce_elems = static_cast<size_t>(1 + m.n_ref_frames) * kTalkerHidden;
    size_t ce_sc_bytes = ((ce_elems + 63) / 64) * 4;

    size_t off = 32;
    CUDA_CHECK(cudaMemcpyAsync(pay + off, s1.d_kv_fp8, kv_elems, cudaMemcpyDeviceToHost, h->stream));
    off += kv_elems;
    CUDA_CHECK(cudaMemcpyAsync(pay + off, s1.d_kv_scales, kv_sc_bytes, cudaMemcpyDeviceToHost, h->stream));
    off += kv_sc_bytes;
    CUDA_CHECK(cudaMemcpyAsync(pay + off, s1.d_ce_fp8, ce_elems, cudaMemcpyDeviceToHost, h->stream));
    off += ce_elems;
    CUDA_CHECK(cudaMemcpyAsync(pay + off, s1.d_ce_scales, ce_sc_bytes, cudaMemcpyDeviceToHost, h->stream));
    off += ce_sc_bytes;
    if (m.n_ref_frames > 0) {
        size_t rc_bytes = static_cast<size_t>(m.n_ref_frames) * 16 * sizeof(int32_t);
        CUDA_CHECK(cudaMemcpyAsync(pay + off, s1.d_ref_codes, rc_bytes, cudaMemcpyDeviceToHost, h->stream));
        off += rc_bytes;
    }
    CUDA_CHECK(cudaMemcpyAsync(pay + off, s1.d_spk_bf16, kTalkerHidden * 2, cudaMemcpyDeviceToHost, h->stream));
    CUDA_CHECK(cudaStreamSynchronize(h->stream));

    uint32_t crc = crc32_ieee_update(0, dst + 24, hdr_len + pay_len);
    std::memcpy(dst + 20, &crc, 4);
    s2.frame_len = total_frame;
    m.l2_slot = l2_idx;
    m.frame_bytes = total_frame;
    return 0;
}

int allocate_l1_slot(OminixQwenTtsHandle* h, const std::string& key) {
    auto it = h->kdn_dir.find(key);
    if (it != h->kdn_dir.end() && it->second.l1_slot >= 0) {
        int sl = it->second.l1_slot;
        h->l1_lru.erase(std::remove(h->l1_lru.begin(), h->l1_lru.end(), sl), h->l1_lru.end());
        h->l1_lru.push_back(sl);
        return sl;
    }
    for (size_t i = 0; i < h->l1_slots.size(); ++i) {
        if (!h->l1_slots[i].occupied) {
            h->l1_slots[i].occupied = true;
            h->l1_slots[i].key = key;
            h->l1_lru.push_back(static_cast<int>(i));
            return static_cast<int>(i);
        }
    }
    // Evict oldest UNPINNED L1 slot -> spill to L2 Pinned RAM (which auto-spills to L3 O_DIRECT NVMe!)
    int victim = -1;
    for (auto lit = h->l1_lru.begin(); lit != h->l1_lru.end(); ++lit) {
        const std::string& vkey = h->l1_slots[*lit].key;
        auto vit = h->kdn_dir.find(vkey);
        if (vit == h->kdn_dir.end() || !vit->second.pinned_l1) {
            victim = *lit;
            h->l1_lru.erase(lit);
            break;
        }
    }
    if (victim < 0) return -1;

    std::string vkey = h->l1_slots[victim].key;
    auto vit = h->kdn_dir.find(vkey);
    if (vit != h->kdn_dir.end()) {
        if (vit->second.l2_slot < 0 && !vit->second.on_l3_nvme) {
            int l2s = allocate_l2_slot(h, vkey);
            if (l2s >= 0) serialize_l1_slot_to_l2(h, vit->second, victim, l2s);
        }
        vit->second.l1_slot = -1;
    }
    h->l1_slots[victim].occupied = true;
    h->l1_slots[victim].key = key;
    h->l1_lru.push_back(victim);
    return victim;
}

int stage_l2_frame_to_l1(OminixQwenTtsHandle* h, VoiceKdnMeta& m, int l2_idx, int l1_idx) {
    const auto& s2 = h->l2_slots[l2_idx];
    auto& s1 = h->l1_slots[l1_idx];
    uint32_t hdr_len = 0;
    std::memcpy(&hdr_len, s2.h_pinned_frame + 8, 4);
    const uint8_t* pay = s2.h_pinned_frame + 24 + hdr_len;

    size_t kv_elems = static_cast<size_t>(2) * kTalkerLayers * m.prefix_kv_len * kTalkerKVDim;
    size_t kv_sc_bytes = ((kv_elems + 63) / 64) * 4;
    size_t ce_elems = static_cast<size_t>(1 + m.n_ref_frames) * kTalkerHidden;
    size_t ce_sc_bytes = ((ce_elems + 63) / 64) * 4;

    size_t off = 32;
    CUDA_CHECK(cudaMemcpyAsync(s1.d_kv_fp8, pay + off, kv_elems, cudaMemcpyHostToDevice, h->stream));
    off += kv_elems;
    CUDA_CHECK(cudaMemcpyAsync(s1.d_kv_scales, pay + off, kv_sc_bytes, cudaMemcpyHostToDevice, h->stream));
    off += kv_sc_bytes;
    CUDA_CHECK(cudaMemcpyAsync(s1.d_ce_fp8, pay + off, ce_elems, cudaMemcpyHostToDevice, h->stream));
    off += ce_elems;
    CUDA_CHECK(cudaMemcpyAsync(s1.d_ce_scales, pay + off, ce_sc_bytes, cudaMemcpyHostToDevice, h->stream));
    off += ce_sc_bytes;
    if (m.n_ref_frames > 0) {
        size_t rc_bytes = static_cast<size_t>(m.n_ref_frames) * 16 * sizeof(int32_t);
        CUDA_CHECK(cudaMemcpyAsync(s1.d_ref_codes, pay + off, rc_bytes, cudaMemcpyHostToDevice, h->stream));
        off += rc_bytes;
    }
    CUDA_CHECK(cudaMemcpyAsync(s1.d_spk_bf16, pay + off, kTalkerHidden * 2, cudaMemcpyHostToDevice, h->stream));
    m.l1_slot = l1_idx;
    return 0;
}

} // namespace

// ============================================================================
// Public C ABI Implementation
// ============================================================================

extern "C" {

OminixQwenTtsHandle* ominix_qwen_tts_init(
    const char* core_bin_path,
    const char* kdn_l3_dir,
    int32_t     l1_max_slots,
    int32_t     l2_max_slots,
    int32_t     device_id) {
    if (!core_bin_path) return nullptr;
    CUDA_CHECK_PTR(cudaSetDevice(device_id));

    FILE* fp = std::fopen(core_bin_path, "rb");
    if (!fp) {
        std::fprintf(stderr, "[qwen_tts_cuda] Cannot open core file: %s\n", core_bin_path);
        return nullptr;
    }

    QwenTtsCoreFilePrefix pfx{};
    if (std::fread(&pfx, sizeof(pfx), 1, fp) != 1 || std::memcmp(pfx.magic, QWEN_TTS_CORE_MAGIC, 8) != 0) {
        std::fprintf(stderr, "[qwen_tts_cuda] Invalid QWENTTS1 header in %s\n", core_bin_path);
        std::fclose(fp);
        return nullptr;
    }

    auto* h = new OminixQwenTtsHandle();
    h->device_id = device_id;
    h->has_fp8_talker = (pfx.has_fp8_talker != 0);
    h->kdn_l3_dir = kdn_l3_dir ? kdn_l3_dir : "/mnt/arena/nvme/gaac-multimodal/kdn-l3/tts";

    std::vector<QwenTtsCoreTensorEntry> entries(pfx.num_tensors);
    if (std::fread(entries.data(), sizeof(QwenTtsCoreTensorEntry), pfx.num_tensors, fp) != pfx.num_tensors) {
        std::fclose(fp);
        delete h;
        return nullptr;
    }
    for (const auto& e : entries) {
        h->tensor_dir[std::string(e.name)] = e;
    }

    CUDA_CHECK_PTR(cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking));
    if (cublasCreate(&h->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasLtCreate(&h->cublas_lt) != CUBLAS_STATUS_SUCCESS) {
        std::fclose(fp);
        delete h;
        return nullptr;
    }
    cublasSetStream(h->cublas, h->stream);

    // 1. Single static HBM allocation for all model weights
    h->weight_hbm_bytes = pfx.total_data_bytes;
    CUDA_CHECK_PTR(cudaMalloc(reinterpret_cast<void**>(&h->d_weight_arena), h->weight_hbm_bytes));

    if (std::fseek(fp, static_cast<long>(pfx.data_slab_offset), SEEK_SET) != 0) {
        std::fclose(fp);
        ominix_qwen_tts_destroy(h);
        return nullptr;
    }
    constexpr size_t kChunk = 32ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> stage(kChunk);
    size_t uploaded = 0;
    while (uploaded < pfx.total_data_bytes) {
        size_t n = std::min(kChunk, static_cast<size_t>(pfx.total_data_bytes) - uploaded);
        size_t got = std::fread(stage.data(), 1, n, fp);
        if (got != n) {
            std::fprintf(stderr, "[qwen_tts_cuda] Short read uploading weight slab (%zu / %zu)\n", got, n);
            std::fclose(fp);
            ominix_qwen_tts_destroy(h);
            return nullptr;
        }
        CUDA_CHECK_PTR(cudaMemcpy(h->d_weight_arena + uploaded, stage.data(), n, cudaMemcpyHostToDevice));
        uploaded += n;
    }
    std::fclose(fp);

    // Resolve all tensor pointers
    h->w_text_emb     = h->resolve_weight<__nv_bfloat16>("talker.text_emb");
    h->w_tp_fc1_w     = h->resolve_weight<__nv_bfloat16>("talker.tp_fc1_w");
    h->w_tp_fc1_b     = h->resolve_weight<float>("talker.tp_fc1_b");
    h->w_tp_fc2_w     = h->resolve_weight<__nv_bfloat16>("talker.tp_fc2_w");
    h->w_tp_fc2_b     = h->resolve_weight<float>("talker.tp_fc2_b");
    h->w_codec_emb    = h->resolve_weight<__nv_bfloat16>("talker.codec_emb");
    h->w_talker_norm  = h->resolve_weight<float>("talker.final_norm_w");
    h->w_codec_head   = h->resolve_weight<__nv_bfloat16>("talker.codec_head_w");
    h->w_tts_bos_proj = h->resolve_weight<__nv_bfloat16>("talker.tts_bos_proj");
    h->w_tts_eos_proj = h->resolve_weight<__nv_bfloat16>("talker.tts_eos_proj");
    h->w_tts_pad_proj = h->resolve_weight<__nv_bfloat16>("talker.tts_pad_proj");
    h->w_role_proj    = h->resolve_weight<__nv_bfloat16>("talker.role_proj");
    if (h->has_fp8_talker) {
        h->w_talker_fp8_scales = h->resolve_weight<float>("talker.fp8_scales");
    }

    char key_buf[96];
    for (int l = 0; l < kTalkerLayers; ++l) {
        auto& lw = h->talker_L[l];
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.in_norm_w", l); lw.in_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.qkv_w", l);     lw.qkv_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.q_norm_w", l);  lw.q_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.k_norm_w", l);  lw.k_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.o_w", l);       lw.o_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.post_norm_w", l); lw.post_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.gate_up_w", l); lw.gate_up_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.down_w", l);    lw.down_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        if (h->has_fp8_talker) {
            std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.qkv_fp8", l);     lw.qkv_fp8 = h->resolve_weight<__nv_fp8_storage_t>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.o_fp8", l);       lw.o_fp8 = h->resolve_weight<__nv_fp8_storage_t>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.gate_up_fp8", l); lw.gate_up_fp8 = h->resolve_weight<__nv_fp8_storage_t>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "talker.L%d.down_fp8", l);    lw.down_fp8 = h->resolve_weight<__nv_fp8_storage_t>(key_buf);
        }
    }

    h->w_cp_proj_w    = h->resolve_weight<__nv_bfloat16>("cp.proj_w");
    h->w_cp_proj_b    = h->resolve_weight<float>("cp.proj_b");
    h->w_cp_norm      = h->resolve_weight<float>("cp.final_norm_w");
    h->w_cp_codec_emb = h->resolve_weight<__nv_bfloat16>("cp.codec_emb");
    for (int g = 0; g < kCpGroups; ++g) {
        std::snprintf(key_buf, sizeof(key_buf), "cp.lm_head.%d", g);
        h->w_cp_lm_head[g] = h->resolve_weight<__nv_bfloat16>(key_buf);
    }
    for (int l = 0; l < kCpLayers; ++l) {
        auto& lw = h->cp_L[l];
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.in_norm_w", l);   lw.in_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.qkv_w", l);       lw.qkv_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.q_norm_w", l);    lw.q_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.k_norm_w", l);    lw.k_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.o_w", l);         lw.o_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.post_norm_w", l); lw.post_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.gate_up_w", l);   lw.gate_up_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "cp.L%d.down_w", l);      lw.down_w = h->resolve_weight<__nv_bfloat16>(key_buf);
    }

    h->w_vae_rvq_table  = h->resolve_weight<__nv_bfloat16>("vae.rvq_proj_table");
    h->w_vae_pre_conv_w = h->resolve_weight<__nv_bfloat16>("vae.pre_conv_w");
    h->w_vae_pre_conv_b = h->resolve_weight<float>("vae.pre_conv_b");
    h->w_vae_pt_in_w    = h->resolve_weight<__nv_bfloat16>("vae.pt.in_proj_w");
    h->w_vae_pt_in_b    = h->resolve_weight<float>("vae.pt.in_proj_b");
    h->w_vae_pt_norm    = h->resolve_weight<float>("vae.pt.final_norm_w");
    h->w_vae_pt_out_w   = h->resolve_weight<__nv_bfloat16>("vae.pt.out_proj_w");
    h->w_vae_pt_out_b   = h->resolve_weight<float>("vae.pt.out_proj_b");
    for (int l = 0; l < kVaePtLayers; ++l) {
        auto& lw = h->vae_pt_L[l];
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.in_norm_w", l);   lw.in_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.qkv_w", l);       lw.qkv_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.o_w", l);         lw.o_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.attn_scale", l);  lw.attn_scale = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.post_norm_w", l); lw.post_norm = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.gate_up_w", l);   lw.gate_up_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.down_w", l);      lw.down_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.pt.L%d.mlp_scale", l);   lw.mlp_scale = h->resolve_weight<float>(key_buf);
    }
    for (int u = 0; u < 2; ++u) {
        auto& up = h->vae_up[u];
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.trans_w", u); up.trans_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.trans_b", u); up.trans_b = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.dw_w", u);    up.dw_w = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.dw_b", u);    up.dw_b = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.ln_w", u);    up.ln_w = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.ln_b", u);    up.ln_b = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.pw1_w", u);   up.pw1_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.pw1_b", u);   up.pw1_b = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.pw2_w", u);   up.pw2_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.pw2_b", u);   up.pw2_b = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.up.%d.gamma", u);   up.gamma = h->resolve_weight<float>(key_buf);
    }
    h->w_vae_voc_init_w = h->resolve_weight<__nv_bfloat16>("vae.voc.init_w");
    h->w_vae_voc_init_b = h->resolve_weight<float>("vae.voc.init_b");
    for (int b = 0; b < 4; ++b) {
        auto& vb = h->vae_voc_B[b];
        std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.snake_ea", b); vb.snake_ea = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.snake_ib", b); vb.snake_ib = h->resolve_weight<float>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.trans_w", b);  vb.trans_w = h->resolve_weight<__nv_bfloat16>(key_buf);
        std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.trans_b", b);  vb.trans_b = h->resolve_weight<float>(key_buf);
        for (int r = 0; r < 3; ++r) {
            auto& ru = vb.ru[r];
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.act1_ea", b, r); ru.act1_ea = h->resolve_weight<float>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.act1_ib", b, r); ru.act1_ib = h->resolve_weight<float>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.c1_w", b, r);    ru.c1_w = h->resolve_weight<__nv_bfloat16>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.c1_b", b, r);    ru.c1_b = h->resolve_weight<float>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.act2_ea", b, r); ru.act2_ea = h->resolve_weight<float>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.act2_ib", b, r); ru.act2_ib = h->resolve_weight<float>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.c2_w", b, r);    ru.c2_w = h->resolve_weight<__nv_bfloat16>(key_buf);
            std::snprintf(key_buf, sizeof(key_buf), "vae.voc.B%d.R%d.c2_b", b, r);    ru.c2_b = h->resolve_weight<float>(key_buf);
        }
    }
    h->w_vae_final_ea    = h->resolve_weight<float>("vae.voc.final_ea");
    h->w_vae_final_ib    = h->resolve_weight<float>("vae.voc.final_ib");
    h->w_vae_final_w_tap = h->resolve_weight<float>("vae.voc.final_w_tap");
    h->w_vae_final_b     = h->resolve_weight<float>("vae.voc.final_b");

    // 2. Compute & allocate AOT Static Scratch Arena (0 runtime cudaMalloc!)
    size_t cur = 0;
    auto bump = [&](size_t bytes) -> size_t {
        size_t off = align256(cur);
        cur = off + align256(bytes);
        return off;
    };

    size_t off_ws       = bump(kCublasWsSize);
    size_t off_tk       = bump(static_cast<size_t>(kTalkerLayers) * kMaxTalkerSeq * kTalkerKVDim * 2);
    size_t off_tv       = bump(static_cast<size_t>(kTalkerLayers) * kMaxTalkerSeq * kTalkerKVDim * 2);
    size_t off_px       = bump(static_cast<size_t>(kMaxPrefill) * kTalkerHidden * 2);
    size_t off_tx       = bump(16ULL * kTalkerHidden * 2);
    size_t off_norm     = bump(static_cast<size_t>(kMaxPrefill) * kTalkerHidden * 2);
    size_t off_qkv      = bump(static_cast<size_t>(kMaxPrefill) * kTalkerQKVDim * 2);
    size_t off_aout     = bump(static_cast<size_t>(kMaxPrefill) * kTalkerHidden * 2);
    size_t off_oout     = bump(static_cast<size_t>(kMaxPrefill) * kTalkerHidden * 2);
    size_t off_gu       = bump(static_cast<size_t>(kMaxPrefill) * kTalkerGateUpDim * 2);
    size_t off_swi      = bump(static_cast<size_t>(kMaxPrefill) * kTalkerInter * 2);
    size_t off_mlp      = bump(static_cast<size_t>(kMaxPrefill) * kTalkerHidden * 2);
    size_t off_lhid     = bump(kTalkerHidden * 2);
    size_t off_log      = bump(16ULL * kTalkerVocab * 2);
    size_t off_trail    = bump(static_cast<size_t>(kMaxPrefill) * kTalkerHidden * 2);
    size_t off_refsum   = bump(static_cast<size_t>(1 + kMaxKdnRefFrames) * kTalkerHidden * 2);
    size_t off_kdn_stg  = bump(static_cast<size_t>(2) * kTalkerLayers * kMaxKdnPrefix * kTalkerKVDim * 2);
    size_t off_tok      = bump(kMaxPrefill * sizeof(int32_t));
    size_t off_rctmp    = bump(kMaxKdnRefFrames * 16 * sizeof(int32_t));
    size_t off_fp8a     = bump(16ULL * kTalkerGateUpDim);
    size_t off_fp8s     = bump(16 * sizeof(float));

    size_t off_scalars  = bump(64 * sizeof(int32_t));
    size_t off_cpcodes  = bump(32 * sizeof(int32_t));
    size_t off_allcodes = bump(kMaxGenFrames * 16 * sizeof(int32_t));
    size_t off_histg0   = bump(kMaxGenFrames * sizeof(int32_t));
    size_t off_sparam   = bump(16 * sizeof(float));
    size_t off_topk     = bump(16 * sizeof(int32_t));
    size_t off_rng      = bump(8 * sizeof(uint64_t));

    size_t off_cpk      = bump(kCpLayers * kCpMaxSeq * kCpKVDim * 2);
    size_t off_cpv      = bump(kCpLayers * kCpMaxSeq * kCpKVDim * 2);
    size_t off_cpin     = bump(kTalkerHidden * 2);
    size_t off_cpx      = bump(kCpHidden * 2);
    size_t off_cpn      = bump(kCpHidden * 2);
    size_t off_cpqkv    = bump(kCpQKVDim * 2);
    size_t off_cpa      = bump(kCpQDim * 2);
    size_t off_cpo      = bump(kCpHidden * 2);
    size_t off_cpgu     = bump(kCpGateUpDim * 2);
    size_t off_cpswi    = bump(kCpInter * 2);
    size_t off_cpdn     = bump(kCpHidden * 2);
    size_t off_cplog    = bump(kCpVocab * 2);

    // AudioVAE buffers: max single activation buffer is max(215040 * 96, 71680 * 192, 17920 * 384, 3584 * 768) = 20.6M BF16
    constexpr size_t kVaeBufElems = static_cast<size_t>(kMaxVaeSamples) * 96ULL;
    constexpr size_t kVaeColElems = static_cast<size_t>(kMaxVaeSamples) * 672ULL;
    size_t off_vcodes   = bump(kMaxVaeChunk * 16 * sizeof(int32_t));
    size_t off_vb0      = bump(kVaeBufElems * 2);
    size_t off_vb1      = bump(kVaeBufElems * 2);
    size_t off_vres     = bump(kVaeBufElems * 2);
    size_t off_vcol     = bump(kVaeColElems * 2);
    size_t off_vptk     = bump(kMaxVaeChunk * kVaePtQDim * 2);
    size_t off_vptv     = bump(kMaxVaeChunk * kVaePtQDim * 2);
    size_t off_vpcm     = bump(kMaxVaeSamples * sizeof(float));

    h->scratch_hbm_bytes = cur;
    CUDA_CHECK_PTR(cudaMalloc(reinterpret_cast<void**>(&h->d_scratch_arena), h->scratch_hbm_bytes));
    CUDA_CHECK_PTR(cudaMemset(h->d_scratch_arena, 0, h->scratch_hbm_bytes));

    uint8_t* sb = h->d_scratch_arena;
    h->d_cublas_ws      = sb + off_ws;
    h->d_talker_k_cache = reinterpret_cast<__nv_bfloat16*>(sb + off_tk);
    h->d_talker_v_cache = reinterpret_cast<__nv_bfloat16*>(sb + off_tv);
    h->d_prefill_x      = reinterpret_cast<__nv_bfloat16*>(sb + off_px);
    h->d_talker_x       = reinterpret_cast<__nv_bfloat16*>(sb + off_tx);
    h->d_norm           = reinterpret_cast<__nv_bfloat16*>(sb + off_norm);
    h->d_qkv            = reinterpret_cast<__nv_bfloat16*>(sb + off_qkv);
    h->d_attn_out       = reinterpret_cast<__nv_bfloat16*>(sb + off_aout);
    h->d_o_out          = reinterpret_cast<__nv_bfloat16*>(sb + off_oout);
    h->d_gate_up        = reinterpret_cast<__nv_bfloat16*>(sb + off_gu);
    h->d_swi            = reinterpret_cast<__nv_bfloat16*>(sb + off_swi);
    h->d_mlp_out        = reinterpret_cast<__nv_bfloat16*>(sb + off_mlp);
    h->d_last_hidden    = reinterpret_cast<__nv_bfloat16*>(sb + off_lhid);
    h->d_logits         = reinterpret_cast<__nv_bfloat16*>(sb + off_log);
    h->d_trailing_text  = reinterpret_cast<__nv_bfloat16*>(sb + off_trail);
    h->d_ref_codec_sum  = reinterpret_cast<__nv_bfloat16*>(sb + off_refsum);
    h->d_kdn_kv_staging = reinterpret_cast<__nv_bfloat16*>(sb + off_kdn_stg);
    h->d_tok_ids        = reinterpret_cast<int32_t*>(sb + off_tok);
    h->d_ref_codes_tmp  = reinterpret_cast<int32_t*>(sb + off_rctmp);
    h->d_fp8_act        = reinterpret_cast<__nv_fp8_storage_t*>(sb + off_fp8a);
    h->d_fp8_act_scale  = reinterpret_cast<float*>(sb + off_fp8s);

    int32_t* sc_ptr     = reinterpret_cast<int32_t*>(sb + off_scalars);
    h->d_talker_pos     = sc_ptr + 0;
    h->d_gen_step       = sc_ptr + 1;
    h->d_min_new_frames = sc_ptr + 2;
    h->d_trailing_len   = sc_ptr + 3;
    h->d_is_eos         = sc_ptr + 4;
    h->d_code0          = sc_ptr + 5;
    h->d_cp_codes       = reinterpret_cast<int32_t*>(sb + off_cpcodes);
    h->d_all_codes      = reinterpret_cast<int32_t*>(sb + off_allcodes);
    h->d_hist_g0        = reinterpret_cast<int32_t*>(sb + off_histg0);
    h->d_sample_params  = reinterpret_cast<float*>(sb + off_sparam);
    h->d_topk_params    = reinterpret_cast<int32_t*>(sb + off_topk);
    h->d_rng_state      = reinterpret_cast<uint64_t*>(sb + off_rng);

    h->d_cp_k_cache     = reinterpret_cast<__nv_bfloat16*>(sb + off_cpk);
    h->d_cp_v_cache     = reinterpret_cast<__nv_bfloat16*>(sb + off_cpv);
    h->d_cp_in_2048     = reinterpret_cast<__nv_bfloat16*>(sb + off_cpin);
    h->d_cp_x           = reinterpret_cast<__nv_bfloat16*>(sb + off_cpx);
    h->d_cp_norm        = reinterpret_cast<__nv_bfloat16*>(sb + off_cpn);
    h->d_cp_qkv         = reinterpret_cast<__nv_bfloat16*>(sb + off_cpqkv);
    h->d_cp_attn        = reinterpret_cast<__nv_bfloat16*>(sb + off_cpa);
    h->d_cp_o           = reinterpret_cast<__nv_bfloat16*>(sb + off_cpo);
    h->d_cp_gu          = reinterpret_cast<__nv_bfloat16*>(sb + off_cpgu);
    h->d_cp_swi         = reinterpret_cast<__nv_bfloat16*>(sb + off_cpswi);
    h->d_cp_down        = reinterpret_cast<__nv_bfloat16*>(sb + off_cpdn);
    h->d_cp_logits      = reinterpret_cast<__nv_bfloat16*>(sb + off_cplog);

    h->d_vae_codes      = reinterpret_cast<int32_t*>(sb + off_vcodes);
    h->d_vae_buf0       = reinterpret_cast<__nv_bfloat16*>(sb + off_vb0);
    h->d_vae_buf1       = reinterpret_cast<__nv_bfloat16*>(sb + off_vb1);
    h->d_vae_res        = reinterpret_cast<__nv_bfloat16*>(sb + off_vres);
    h->d_vae_col        = reinterpret_cast<__nv_bfloat16*>(sb + off_vcol);
    h->d_vae_pt_k       = reinterpret_cast<__nv_bfloat16*>(sb + off_vptk);
    h->d_vae_pt_v       = reinterpret_cast<__nv_bfloat16*>(sb + off_vptv);
    h->d_vae_pcm        = reinterpret_cast<float*>(sb + off_vpcm);

    cublasSetWorkspace(h->cublas, h->d_cublas_ws, kCublasWsSize);

    CUDA_CHECK_PTR(cudaHostAlloc(reinterpret_cast<void**>(&h->h_pinned_scalars), 16 * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK_PTR(cudaHostAlloc(reinterpret_cast<void**>(&h->h_pinned_codes), kMaxGenFrames * 16 * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK_PTR(cudaHostAlloc(reinterpret_cast<void**>(&h->h_pinned_pcm), kMaxVaeSamples * sizeof(float), cudaHostAllocDefault));

    // 3. Allocate L1 GPU HBM & L2 Pinned RAM 3-Tier FP8 KDN Pools
    int n_l1 = std::max(1, l1_max_slots);
    int n_l2 = std::max(1, l2_max_slots);
    size_t kv_max_el = static_cast<size_t>(2) * kTalkerLayers * kMaxKdnPrefix * kTalkerKVDim;
    size_t kv_max_sc = ((kv_max_el + 63) / 64) * sizeof(float);
    size_t ce_max_el = static_cast<size_t>(1 + kMaxKdnRefFrames) * kTalkerHidden;
    size_t ce_max_sc = ((ce_max_el + 63) / 64) * sizeof(float);
    size_t rc_max_by = static_cast<size_t>(kMaxKdnRefFrames) * 16 * sizeof(int32_t);
    size_t spk_by    = kTalkerHidden * sizeof(__nv_bfloat16);
    size_t per_l1 = align256(kv_max_el) + align256(kv_max_sc) + align256(ce_max_el) +
                    align256(ce_max_sc) + align256(rc_max_by) + align256(spk_by);

    h->kdn_l1_hbm_bytes = static_cast<size_t>(n_l1) * per_l1;
    CUDA_CHECK_PTR(cudaMalloc(reinterpret_cast<void**>(&h->d_kdn_l1_arena), h->kdn_l1_hbm_bytes));
    h->l1_slots.resize(n_l1);
    for (int i = 0; i < n_l1; ++i) {
        uint8_t* p = h->d_kdn_l1_arena + static_cast<size_t>(i) * per_l1;
        h->l1_slots[i].d_kv_fp8    = reinterpret_cast<__nv_fp8_storage_t*>(p); p += align256(kv_max_el);
        h->l1_slots[i].d_kv_scales = reinterpret_cast<float*>(p);              p += align256(kv_max_sc);
        h->l1_slots[i].d_ce_fp8    = reinterpret_cast<__nv_fp8_storage_t*>(p); p += align256(ce_max_el);
        h->l1_slots[i].d_ce_scales = reinterpret_cast<float*>(p);              p += align256(ce_max_sc);
        h->l1_slots[i].d_ref_codes = reinterpret_cast<int32_t*>(p);            p += align256(rc_max_by);
        h->l1_slots[i].d_spk_bf16  = reinterpret_cast<__nv_bfloat16*>(p);
    }

    size_t max_frame_cap = align4096(4096ULL + compute_kdn_payload_bytes(kMaxKdnPrefix, kMaxKdnRefFrames));
    h->kdn_l2_pinned_bytes = static_cast<size_t>(n_l2) * max_frame_cap;
    h->l2_slots.resize(n_l2);
    for (int i = 0; i < n_l2; ++i) {
        CUDA_CHECK_PTR(cudaHostAlloc(reinterpret_cast<void**>(&h->l2_slots[i].h_pinned_frame), max_frame_cap, cudaHostAllocDefault));
        h->l2_slots[i].capacity = max_frame_cap;
    }

    // 4. Warmup & Capture Single-Frame Talker+CodePredictor CUDA Graphs!
    h->h_pinned_scalars[0] = 10; // dummy pos
    h->h_pinned_scalars[1] = 0;
    h->h_pinned_scalars[2] = 2;
    h->h_pinned_scalars[3] = 0;
    h->h_pinned_scalars[4] = 0;
    h->h_pinned_scalars[5] = 50;
    h->h_pinned_scalars[6] = 50;
    CUDA_CHECK_PTR(cudaMemcpyAsync(h->d_talker_pos, h->h_pinned_scalars, 5 * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream));
    CUDA_CHECK_PTR(cudaMemcpyAsync(h->d_topk_params, h->h_pinned_scalars + 5, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream));
    float wu_sp[4] = {0.9f, 1.0f, 0.9f, 1.0f};
    CUDA_CHECK_PTR(cudaMemcpyAsync(h->d_sample_params, wu_sp, sizeof(wu_sp), cudaMemcpyHostToDevice, h->stream));

    // Eager warmup pass (initializes cuBLAS kernels before capture)
    record_one_frame_step(h, false);
    decode_vae_window_gpu(h, h->d_vae_codes, 4);
    CUDA_CHECK_PTR(cudaStreamSynchronize(h->stream));

    // Capture BF16 Frame CUDA Graph
    CUDA_CHECK_PTR(cudaStreamBeginCapture(h->stream, cudaStreamCaptureModeRelaxed));
    record_one_frame_step(h, false);
    CUDA_CHECK_PTR(cudaStreamEndCapture(h->stream, &h->frame_graph_bf16));
    CUDA_CHECK_PTR(cudaGraphInstantiate(&h->frame_graph_bf16_exec, h->frame_graph_bf16, 0));

    // Capture SM120 FP8 Frame CUDA Graph if FP8 Talker weights exist
    if (h->has_fp8_talker) {
        record_one_frame_step(h, true);
        CUDA_CHECK_PTR(cudaStreamSynchronize(h->stream));
        CUDA_CHECK_PTR(cudaStreamBeginCapture(h->stream, cudaStreamCaptureModeRelaxed));
        record_one_frame_step(h, true);
        CUDA_CHECK_PTR(cudaStreamEndCapture(h->stream, &h->frame_graph_fp8));
        CUDA_CHECK_PTR(cudaGraphInstantiate(&h->frame_graph_fp8_exec, h->frame_graph_fp8, 0));
    }

    // Warmup captured graph replay once
    CUDA_CHECK_PTR(cudaGraphLaunch(h->frame_graph_bf16_exec, h->stream));
    CUDA_CHECK_PTR(cudaStreamSynchronize(h->stream));

    std::printf(
        "[qwen_tts_cuda] Initialized SM120 Engine: weights=%.2f GiB, AOT_scratch=%.2f MiB, "
        "KDN_L1=%d slots (%.1f MiB), KDN_L2=%d slots (%.1f MiB), fp8_talker=%d\n",
        static_cast<double>(h->weight_hbm_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(h->scratch_hbm_bytes) / (1024.0 * 1024.0),
        n_l1, static_cast<double>(h->kdn_l1_hbm_bytes) / (1024.0 * 1024.0),
        n_l2, static_cast<double>(h->kdn_l2_pinned_bytes) / (1024.0 * 1024.0),
        h->has_fp8_talker ? 1 : 0);
    return h;
}

void ominix_qwen_tts_destroy(OminixQwenTtsHandle* h) {
    if (!h) return;
    cudaSetDevice(h->device_id);
    if (h->frame_graph_bf16_exec) cudaGraphExecDestroy(h->frame_graph_bf16_exec);
    if (h->frame_graph_bf16) cudaGraphDestroy(h->frame_graph_bf16);
    if (h->frame_graph_fp8_exec) cudaGraphExecDestroy(h->frame_graph_fp8_exec);
    if (h->frame_graph_fp8) cudaGraphDestroy(h->frame_graph_fp8);
    for (auto& s2 : h->l2_slots) {
        if (s2.h_pinned_frame) cudaFreeHost(s2.h_pinned_frame);
    }
    if (h->h_pinned_scalars) cudaFreeHost(h->h_pinned_scalars);
    if (h->h_pinned_codes) cudaFreeHost(h->h_pinned_codes);
    if (h->h_pinned_pcm) cudaFreeHost(h->h_pinned_pcm);
    if (h->d_kdn_l1_arena) cudaFree(h->d_kdn_l1_arena);
    if (h->d_scratch_arena) cudaFree(h->d_scratch_arena);
    if (h->d_weight_arena) cudaFree(h->d_weight_arena);
    if (h->cublas_lt) cublasLtDestroy(h->cublas_lt);
    if (h->cublas) cublasDestroy(h->cublas);
    if (h->stream) cudaStreamDestroy(h->stream);
    delete h;
}

void ominix_qwen_tts_set_yield_flag(OminixQwenTtsHandle* h, volatile int32_t* yield_flag) {
    if (h) h->external_yield_flag = yield_flag;
}

void ominix_qwen_tts_get_memory_stats(
    OminixQwenTtsHandle* h,
    size_t* weight_hbm_bytes,
    size_t* scratch_hbm_bytes,
    size_t* kdn_l1_hbm_bytes,
    size_t* kdn_l2_pinned_bytes) {
    if (!h) return;
    if (weight_hbm_bytes) *weight_hbm_bytes = h->weight_hbm_bytes;
    if (scratch_hbm_bytes) *scratch_hbm_bytes = h->scratch_hbm_bytes;
    if (kdn_l1_hbm_bytes) *kdn_l1_hbm_bytes = h->kdn_l1_hbm_bytes;
    if (kdn_l2_pinned_bytes) *kdn_l2_pinned_bytes = h->kdn_l2_pinned_bytes;
}

int ominix_qwen_tts_synthesize_customvoice(
    OminixQwenTtsHandle*       h,
    const int32_t*             target_text_ids,
    int32_t                    n_target_text,
    int32_t                    speaker_codec_id,
    int32_t                    language_codec_id,
    const QwenTtsSamplingCfg*  cfg,
    QwenTtsStreamCallback      cb,
    void*                      user_data,
    int32_t*                   codes_out_t16,
    float*                     pcm_out,
    int32_t                    max_pcm_samples,
    QwenTtsSynthMetrics*       metrics_out) {
    if (!h || !target_text_ids || n_target_text <= 0 || 11 + n_target_text > kMaxPrefill) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    CUDA_CHECK(cudaSetDevice(h->device_id));
    auto t0 = std::chrono::high_resolution_clock::now();

    if (project_text_tokens_gpu(h, target_text_ids, n_target_text, h->d_trailing_text) != 0) return -2;

    int prefill_len = 11 + n_target_text;
    int total_el = prefill_len * kTalkerHidden;
    build_customvoice_rows_kernel<<<(total_el + 255) / 256, 256, 0, h->stream>>>(
        h->w_role_proj, h->w_tts_pad_proj, h->w_tts_bos_proj, h->w_tts_eos_proj,
        h->w_codec_emb, h->d_trailing_text, n_target_text,
        language_codec_id, speaker_codec_id, h->d_prefill_x);

    if (run_talker_prefill(h, h->d_prefill_x, 0, prefill_len) != 0) return -2;
    CUDA_CHECK(cudaStreamSynchronize(h->stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return execute_decode_and_stream_vae(
        h, prefill_len, /*trailing_len=*/0, nullptr, 0, cfg, cb, user_data,
        codes_out_t16, pcm_out, max_pcm_samples, t0, prefill_ms, 0.0, -1, metrics_out);
}

int ominix_qwen_tts_synthesize_icl_stateless(
    OminixQwenTtsHandle*       h,
    const int32_t*             ref_text_ids,
    int32_t                    n_ref_text,
    const int32_t*             ref_codes_t16,
    int32_t                    n_ref_frames,
    const float*               spk_emb_2048,
    const int32_t*             target_text_ids,
    int32_t                    n_target_text,
    int32_t                    language_codec_id,
    const QwenTtsSamplingCfg*  cfg,
    QwenTtsStreamCallback      cb,
    void*                      user_data,
    int32_t*                   codes_out_t16,
    float*                     pcm_out,
    int32_t                    max_pcm_samples,
    QwenTtsSynthMetrics*       metrics_out) {
    if (!h || !ref_text_ids || !ref_codes_t16 || !target_text_ids) return -1;
    if (n_ref_frames <= 0 || n_ref_frames > kMaxKdnRefFrames) return -1;
    int n_all_text = n_ref_text + n_target_text;
    if (n_all_text <= 0 || n_all_text > kMaxPrefill) return -1;

    std::lock_guard<std::mutex> lk(h->mu);
    CUDA_CHECK(cudaSetDevice(h->device_id));
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<int32_t> all_ids(n_all_text);
    std::memcpy(all_ids.data(), ref_text_ids, n_ref_text * sizeof(int32_t));
    std::memcpy(all_ids.data() + n_ref_text, target_text_ids, n_target_text * sizeof(int32_t));
    if (project_text_tokens_gpu(h, all_ids.data(), n_all_text, h->d_attn_out) != 0) return -2;

    CUDA_CHECK(cudaMemcpyAsync(
        h->d_ref_codes_tmp, ref_codes_t16,
        static_cast<size_t>(n_ref_frames) * 16 * sizeof(int32_t),
        cudaMemcpyHostToDevice, h->stream));

    int codec_lens = 1 + n_ref_frames;
    int ce_el = codec_lens * kTalkerHidden;
    build_ref_codec_embed_sum_kernel<<<(ce_el + 255) / 256, 256, 0, h->stream>>>(
        h->d_ref_codes_tmp, n_ref_frames, h->w_codec_emb, h->w_cp_codec_emb, h->d_ref_codec_sum);

    const __nv_bfloat16* d_spk_ptr = nullptr;
    if (spk_emb_2048) {
        std::vector<__nv_bfloat16> spk_bf(kTalkerHidden);
        for (int i = 0; i < kTalkerHidden; ++i) spk_bf[i] = __float2bfloat16(spk_emb_2048[i]);
        CUDA_CHECK(cudaMemcpyAsync(h->d_cp_in_2048, spk_bf.data(), kTalkerHidden * 2, cudaMemcpyHostToDevice, h->stream));
        d_spk_ptr = h->d_cp_in_2048;
    }

    int text_lens = n_all_text + 1;
    int icl_len = (text_lens > codec_lens) ? codec_lens : codec_lens;
    int trailing_len = (text_lens > codec_lens) ? (text_lens - codec_lens) : 0;
    if (trailing_len > 0) {
        int tr_el = trailing_len * kTalkerHidden;
        build_trailing_text_kernel<<<(tr_el + 255) / 256, 256, 0, h->stream>>>(
            h->d_attn_out, n_all_text, h->w_tts_eos_proj, codec_lens, trailing_len, h->d_trailing_text);
    }

    int hdr_rows = 3 + (d_spk_ptr ? 6 : 5);
    int prefill_len = hdr_rows + icl_len;
    if (prefill_len > kMaxPrefill) return -1;

    int pf_el = prefill_len * kTalkerHidden;
    build_icl_rows_kernel<<<(pf_el + 255) / 256, 256, 0, h->stream>>>(
        h->w_role_proj, h->w_tts_pad_proj, h->w_tts_bos_proj, h->w_tts_eos_proj,
        h->w_codec_emb, d_spk_ptr, h->d_attn_out, n_all_text,
        h->d_ref_codec_sum, codec_lens, language_codec_id, 1, 0, icl_len, h->d_prefill_x);

    if (run_talker_prefill(h, h->d_prefill_x, 0, prefill_len) != 0) return -2;
    CUDA_CHECK(cudaStreamSynchronize(h->stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int ref_tail = std::min(n_ref_frames, kVaeOverlap);
    const int32_t* tail_ptr = ref_codes_t16 + (n_ref_frames - ref_tail) * 16;
    return execute_decode_and_stream_vae(
        h, prefill_len, trailing_len, tail_ptr, ref_tail, cfg, cb, user_data,
        codes_out_t16, pcm_out, max_pcm_samples, t0, prefill_ms, 0.0, -1, metrics_out);
}

int ominix_qwen_tts_register_voice_kdn(
    OminixQwenTtsHandle* h,
    const char*          voice_key,
    const int32_t*       ref_text_ids,
    int32_t              n_ref_text,
    const int32_t*       ref_codes_t16,
    int32_t              n_ref_frames,
    const float*         spk_emb_2048,
    int32_t              language_codec_id,
    int32_t              write_through_l3) {
    if (!h || !voice_key || !ref_text_ids || !ref_codes_t16) return -1;
    if (n_ref_text <= 0 || n_ref_frames <= 0 || n_ref_frames > kMaxKdnRefFrames) return -1;
    int codec_lens = 1 + n_ref_frames;
    int icl_prefix_tokens = std::min(n_ref_text, std::max(1, codec_lens - 1));
    bool has_spk = (spk_emb_2048 != nullptr);
    int hdr_rows = 3 + (has_spk ? 6 : 5);
    int prefix_kv_len = hdr_rows + icl_prefix_tokens;
    if (prefix_kv_len > kMaxKdnPrefix || prefix_kv_len > kMaxPrefill) return -1;

    std::lock_guard<std::mutex> lk(h->mu);
    CUDA_CHECK(cudaSetDevice(h->device_id));

    std::string key(voice_key);
    int l1_idx = allocate_l1_slot(h, key);
    if (l1_idx < 0) return -3;
    auto& s1 = h->l1_slots[l1_idx];

    if (project_text_tokens_gpu(h, ref_text_ids, n_ref_text, h->d_attn_out) != 0) return -2;
    CUDA_CHECK(cudaMemcpyAsync(
        s1.d_ref_codes, ref_codes_t16,
        static_cast<size_t>(n_ref_frames) * 16 * sizeof(int32_t),
        cudaMemcpyHostToDevice, h->stream));

    int ce_el = codec_lens * kTalkerHidden;
    build_ref_codec_embed_sum_kernel<<<(ce_el + 255) / 256, 256, 0, h->stream>>>(
        s1.d_ref_codes, n_ref_frames, h->w_codec_emb, h->w_cp_codec_emb, h->d_ref_codec_sum);

    std::vector<__nv_bfloat16> spk_bf(kTalkerHidden, __float2bfloat16(0.0f));
    if (has_spk) {
        for (int i = 0; i < kTalkerHidden; ++i) spk_bf[i] = __float2bfloat16(spk_emb_2048[i]);
    }
    CUDA_CHECK(cudaMemcpyAsync(s1.d_spk_bf16, spk_bf.data(), kTalkerHidden * 2, cudaMemcpyHostToDevice, h->stream));

    int pf_el = prefix_kv_len * kTalkerHidden;
    build_icl_rows_kernel<<<(pf_el + 255) / 256, 256, 0, h->stream>>>(
        h->w_role_proj, h->w_tts_pad_proj, h->w_tts_bos_proj, h->w_tts_eos_proj,
        h->w_codec_emb, has_spk ? s1.d_spk_bf16 : nullptr,
        h->d_attn_out, n_ref_text, h->d_ref_codec_sum, codec_lens,
        language_codec_id, 1, 0, icl_prefix_tokens, h->d_prefill_x);

    if (run_talker_prefill(h, h->d_prefill_x, 0, prefix_kv_len) != 0) return -2;

    // Pack 28L CausalPagedKv + MultimodalCondBundle (`codec_embed_sum`) into SM120 FP8 E4M3 Block-64!
    int64_t single_kv = static_cast<int64_t>(kTalkerLayers) * prefix_kv_len * kTalkerKVDim;
    gather_kv_prefix_kernel<<<static_cast<unsigned>((single_kv + 255) / 256), 256, 0, h->stream>>>(
        h->d_talker_k_cache, h->d_talker_v_cache, h->d_kdn_kv_staging, prefix_kv_len);

    int64_t total_kv = 2 * single_kv;
    int64_t kv_groups = (total_kv + 63) / 64;
    kdn_pack_bf16_to_fp8_block64_kernel<<<dim3(static_cast<unsigned>((kv_groups + 3) / 4)), dim3(64, 4), 0, h->stream>>>(
        h->d_kdn_kv_staging, s1.d_kv_fp8, s1.d_kv_scales, total_kv);

    int64_t ce_groups = (ce_el + 63) / 64;
    kdn_pack_bf16_to_fp8_block64_kernel<<<dim3(static_cast<unsigned>((ce_groups + 3) / 4)), dim3(64, 4), 0, h->stream>>>(
        h->d_ref_codec_sum, s1.d_ce_fp8, s1.d_ce_scales, ce_el);
    CUDA_CHECK(cudaStreamSynchronize(h->stream));

    VoiceKdnMeta meta;
    meta.key = key;
    meta.prefix_kv_len = prefix_kv_len;
    meta.n_ref_text = icl_prefix_tokens;
    meta.n_ref_frames = n_ref_frames;
    meta.language_codec_id = language_codec_id;
    meta.has_spk = has_spk;
    meta.l1_slot = l1_idx;

    int l2_idx = allocate_l2_slot(h, key);
    if (l2_idx >= 0) {
        serialize_l1_slot_to_l2(h, meta, l1_idx, l2_idx);
        if (write_through_l3) {
            bool od = false;
            if (write_l3_odirect_atomic(h->kdn_l3_dir, key, h->l2_slots[l2_idx].h_pinned_frame,
                                        h->l2_slots[l2_idx].frame_len, &od) == 0) {
                meta.on_l3_nvme = true;
                meta.l3_used_o_direct = od;
            }
        }
    }
    h->kdn_dir[key] = meta;
    return 0;
}

int ominix_qwen_tts_kdn_pin(OminixQwenTtsHandle* h, const char* voice_key, int32_t pinned) {
    if (!h || !voice_key) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    auto it = h->kdn_dir.find(voice_key);
    if (it == h->kdn_dir.end()) return -1;
    it->second.pinned_l1 = (pinned != 0);
    return 0;
}

int ominix_qwen_tts_kdn_hint_prefetch(OminixQwenTtsHandle* h, const char* voice_key) {
    if (!h || !voice_key) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    CUDA_CHECK(cudaSetDevice(h->device_id));
    auto it = h->kdn_dir.find(voice_key);
    if (it == h->kdn_dir.end()) return -1;
    auto& m = it->second;
    if (m.l1_slot >= 0) return 0; // Already hot in L1 HBM!

    if (m.l2_slot < 0) {
        if (!m.on_l3_nvme) return -1;
        std::vector<uint8_t> raw;
        if (read_l3_odirect_frame(h->kdn_l3_dir, m.key, raw) != 0) return -1;
        int l2s = allocate_l2_slot(h, m.key);
        if (l2s < 0 || raw.size() > h->l2_slots[l2s].capacity) return -1;
        std::memcpy(h->l2_slots[l2s].h_pinned_frame, raw.data(), raw.size());
        h->l2_slots[l2s].frame_len = raw.size();
        m.l2_slot = l2s;
    }

    int l1s = allocate_l1_slot(h, m.key);
    if (l1s >= 0) {
        stage_l2_frame_to_l1(h, m, m.l2_slot, l1s);
        CUDA_CHECK(cudaStreamSynchronize(h->stream));
    }
    return 0;
}

int ominix_qwen_tts_kdn_query_tier(OminixQwenTtsHandle* h, const char* voice_key, int32_t* l3_o_direct_out) {
    if (!h || !voice_key) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    auto it = h->kdn_dir.find(voice_key);
    if (it == h->kdn_dir.end()) return -1;
    if (l3_o_direct_out) *l3_o_direct_out = it->second.l3_used_o_direct ? 1 : 0;
    if (it->second.l1_slot >= 0) return 0;
    if (it->second.l2_slot >= 0) return 1;
    if (it->second.on_l3_nvme) return 2;
    return -1;
}

int ominix_qwen_tts_export_lmkdn001(
    OminixQwenTtsHandle* h,
    const char*          voice_key,
    uint8_t*             out_buf,
    size_t               max_bytes,
    size_t*              written_bytes) {
    if (!h || !voice_key || !written_bytes) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    auto it = h->kdn_dir.find(voice_key);
    if (it == h->kdn_dir.end()) return -1;
    auto& m = it->second;

    if (m.l2_slot >= 0) {
        size_t flen = h->l2_slots[m.l2_slot].frame_len;
        *written_bytes = flen;
        if (!out_buf) return 0;
        if (max_bytes < flen) return -2;
        std::memcpy(out_buf, h->l2_slots[m.l2_slot].h_pinned_frame, flen);
        return 0;
    }
    if (m.on_l3_nvme) {
        std::vector<uint8_t> raw;
        if (read_l3_odirect_frame(h->kdn_l3_dir, m.key, raw) != 0) return -1;
        *written_bytes = raw.size();
        if (!out_buf) return 0;
        if (max_bytes < raw.size()) return -2;
        std::memcpy(out_buf, raw.data(), raw.size());
        return 0;
    }
    return -1;
}

int ominix_qwen_tts_import_lmkdn001(
    OminixQwenTtsHandle* h,
    const uint8_t*       raw_frame,
    size_t               frame_bytes,
    int32_t              write_through_l3) {
    if (!h || !raw_frame || frame_bytes < 56 || std::memcmp(raw_frame, "LMKDN001", 8) != 0) return -1;
    uint32_t hdr_len = 0;
    uint64_t pay_len = 0;
    uint32_t exp_crc = 0;
    std::memcpy(&hdr_len, raw_frame + 8, 4);
    std::memcpy(&pay_len, raw_frame + 12, 8);
    std::memcpy(&exp_crc, raw_frame + 20, 4);
    size_t exact = 24ULL + hdr_len + static_cast<size_t>(pay_len);
    if (frame_bytes < exact) return -1;
    if (crc32_ieee_update(0, raw_frame + 24, hdr_len + static_cast<size_t>(pay_len)) != exp_crc) return -1;

    // Extract "key":"..." from JSON header
    std::string hdr_str(reinterpret_cast<const char*>(raw_frame + 24), hdr_len);
    size_t kp = hdr_str.find("\"key\":\"");
    if (kp == std::string::npos) return -1;
    kp += 7;
    size_t ke = hdr_str.find('"', kp);
    if (ke == std::string::npos) return -1;
    std::string key = hdr_str.substr(kp, ke - kp);

    const uint8_t* pay = raw_frame + 24 + hdr_len;
    int32_t sub[8] = {};
    std::memcpy(sub, pay, 32);

    std::lock_guard<std::mutex> lk(h->mu);
    int l2s = allocate_l2_slot(h, key);
    if (l2s < 0 || exact > h->l2_slots[l2s].capacity) return -1;
    std::memcpy(h->l2_slots[l2s].h_pinned_frame, raw_frame, exact);
    h->l2_slots[l2s].frame_len = exact;

    VoiceKdnMeta meta;
    meta.key = key;
    meta.prefix_kv_len = sub[0];
    meta.n_ref_text = sub[1];
    meta.n_ref_frames = sub[2];
    meta.language_codec_id = sub[3];
    meta.has_spk = (sub[4] != 0);
    meta.l2_slot = l2s;
    meta.frame_bytes = exact;
    if (write_through_l3) {
        bool od = false;
        if (write_l3_odirect_atomic(h->kdn_l3_dir, key, raw_frame, exact, &od) == 0) {
            meta.on_l3_nvme = true;
            meta.l3_used_o_direct = od;
        }
    }
    h->kdn_dir[key] = meta;
    return 0;
}

int ominix_qwen_tts_synthesize_icl_oasp(
    OminixQwenTtsHandle*       h,
    const char*                voice_key,
    const int32_t*             target_text_ids,
    int32_t                    n_target_text,
    const QwenTtsSamplingCfg*  cfg,
    QwenTtsStreamCallback      cb,
    void*                      user_data,
    int32_t*                   codes_out_t16,
    float*                     pcm_out,
    int32_t                    max_pcm_samples,
    QwenTtsSynthMetrics*       metrics_out) {
    if (!h || !voice_key || !target_text_ids || n_target_text <= 0) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    CUDA_CHECK(cudaSetDevice(h->device_id));
    auto t0 = std::chrono::high_resolution_clock::now();

    auto it = h->kdn_dir.find(voice_key);
    if (it == h->kdn_dir.end()) return -1;
    auto& m = it->second;

    int32_t hit_tier = -1;
    if (m.l1_slot >= 0) {
        hit_tier = 0; // L1 HBM Hit!
        int sl = m.l1_slot;
        h->l1_lru.erase(std::remove(h->l1_lru.begin(), h->l1_lru.end(), sl), h->l1_lru.end());
        h->l1_lru.push_back(sl);
    } else if (m.l2_slot >= 0) {
        hit_tier = 1; // L2 Pinned RAM Hit -> Async H2D to L1!
        int l1s = allocate_l1_slot(h, m.key);
        if (l1s < 0) return -3;
        stage_l2_frame_to_l1(h, m, m.l2_slot, l1s);
    } else if (m.on_l3_nvme) {
        hit_tier = 2; // L3 4K O_DIRECT NVMe Hit -> L2 -> L1!
        std::vector<uint8_t> raw;
        if (read_l3_odirect_frame(h->kdn_l3_dir, m.key, raw) != 0) return -1;
        int l2s = allocate_l2_slot(h, m.key);
        if (l2s < 0 || raw.size() > h->l2_slots[l2s].capacity) return -1;
        std::memcpy(h->l2_slots[l2s].h_pinned_frame, raw.data(), raw.size());
        h->l2_slots[l2s].frame_len = raw.size();
        m.l2_slot = l2s;
        int l1s = allocate_l1_slot(h, m.key);
        if (l1s < 0) return -3;
        stage_l2_frame_to_l1(h, m, l2s, l1s);
    } else {
        return -1;
    }

    const auto& s1 = h->l1_slots[m.l1_slot];

    // Unpack SM120 FP8 E4M3 Block-64 CausalPagedKv -> Talker 28L KV Cache & ref_codec_sum!
    int64_t single_kv = static_cast<int64_t>(kTalkerLayers) * m.prefix_kv_len * kTalkerKVDim;
    int64_t total_kv = 2 * single_kv;
    kdn_unpack_fp8_block64_to_bf16_kernel<<<static_cast<unsigned>((total_kv + 255) / 256), 256, 0, h->stream>>>(
        s1.d_kv_fp8, s1.d_kv_scales, h->d_kdn_kv_staging, total_kv);
    scatter_kv_prefix_kernel<<<static_cast<unsigned>((single_kv + 255) / 256), 256, 0, h->stream>>>(
        h->d_kdn_kv_staging, h->d_talker_k_cache, h->d_talker_v_cache, m.prefix_kv_len);

    int codec_lens = 1 + m.n_ref_frames;
    int64_t ce_el = static_cast<int64_t>(codec_lens) * kTalkerHidden;
    kdn_unpack_fp8_block64_to_bf16_kernel<<<static_cast<unsigned>((ce_el + 255) / 256), 256, 0, h->stream>>>(
        s1.d_ce_fp8, s1.d_ce_scales, h->d_ref_codec_sum, ce_el);

    CUDA_CHECK(cudaStreamSynchronize(h->stream));
    auto t_kdn = std::chrono::high_resolution_clock::now();
    double kdn_restore_ms = std::chrono::duration<double, std::milli>(t_kdn - t0).count();

    // Project ONLY target_text_ids (not ref_text_ids!) into d_attn_out + offset n_ref_text!
    if (m.n_ref_text + n_target_text > kMaxPrefill) return -1;
    if (project_text_tokens_gpu(
            h, target_text_ids, n_target_text,
            h->d_attn_out + static_cast<size_t>(m.n_ref_text) * kTalkerHidden) != 0) {
        return -2;
    }

    int n_all_text = m.n_ref_text + n_target_text;
    int text_lens = n_all_text + 1;
    int icl_len = codec_lens;
    int trailing_len = (text_lens > codec_lens) ? (text_lens - codec_lens) : 0;
    if (trailing_len > 0) {
        int tr_el = trailing_len * kTalkerHidden;
        build_trailing_text_kernel<<<(tr_el + 255) / 256, 256, 0, h->stream>>>(
            h->d_attn_out, n_all_text, h->w_tts_eos_proj, codec_lens, trailing_len, h->d_trailing_text);
    }

    int suffix_rows = icl_len - m.n_ref_text;
    int total_prefill_len = m.prefix_kv_len + std::max(0, suffix_rows);
    if (suffix_rows > 0) {
        int sf_el = suffix_rows * kTalkerHidden;
        build_icl_rows_kernel<<<(sf_el + 255) / 256, 256, 0, h->stream>>>(
            h->w_role_proj, h->w_tts_pad_proj, h->w_tts_bos_proj, h->w_tts_eos_proj,
            h->w_codec_emb, m.has_spk ? s1.d_spk_bf16 : nullptr,
            h->d_attn_out, n_all_text, h->d_ref_codec_sum, codec_lens,
            m.language_codec_id, /*include_header=*/0, m.n_ref_text, icl_len, h->d_prefill_x);

        if (run_talker_prefill(h, h->d_prefill_x, m.prefix_kv_len, suffix_rows) != 0) return -2;
    } else {
        // Re-run last prefix position to materialize d_last_hidden when suffix_rows == 0
        int last_icl = std::max(0, m.n_ref_text - 1);
        build_icl_rows_kernel<<<(kTalkerHidden + 255) / 256, 256, 0, h->stream>>>(
            h->w_role_proj, h->w_tts_pad_proj, h->w_tts_bos_proj, h->w_tts_eos_proj,
            h->w_codec_emb, m.has_spk ? s1.d_spk_bf16 : nullptr,
            h->d_attn_out, n_all_text, h->d_ref_codec_sum, codec_lens,
            m.language_codec_id, /*include_header=*/0, last_icl, last_icl + 1, h->d_prefill_x);
        if (run_talker_prefill(h, h->d_prefill_x, m.prefix_kv_len - 1, 1) != 0) return -2;
    }

    // Copy tail reference codes for seamless AudioVAE overlap context
    int ref_tail = std::min(m.n_ref_frames, kVaeOverlap);
    std::vector<int32_t> h_tail(static_cast<size_t>(ref_tail) * 16);
    if (ref_tail > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            h_tail.data(),
            s1.d_ref_codes + (m.n_ref_frames - ref_tail) * 16,
            static_cast<size_t>(ref_tail) * 16 * sizeof(int32_t),
            cudaMemcpyDeviceToHost, h->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(h->stream));
    auto t_pf = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pf - t_kdn).count();

    return execute_decode_and_stream_vae(
        h, total_prefill_len, trailing_len, ref_tail > 0 ? h_tail.data() : nullptr, ref_tail,
        cfg, cb, user_data, codes_out_t16, pcm_out, max_pcm_samples,
        t0, prefill_ms, kdn_restore_ms, hit_tier, metrics_out);
}

int ominix_qwen_tts_decode_codes_to_pcm(
    OminixQwenTtsHandle* h,
    const int32_t*       codes_t16,
    int32_t              n_frames,
    float*               pcm_out,
    int32_t              max_pcm_samples,
    int32_t*             n_samples_out,
    double*              vocoder_ms_out) {
    if (!h || !codes_t16 || n_frames <= 0 || !pcm_out) return -1;
    std::lock_guard<std::mutex> lk(h->mu);
    CUDA_CHECK(cudaSetDevice(h->device_id));
    auto t0 = std::chrono::high_resolution_clock::now();

    int emitted = 0;
    int total_written = 0;
    while (emitted < n_frames) {
        int step = (emitted == 0) ? kVaeChunkSize : (kVaeChunkSize - kVaeOverlap);
        int end = std::min(n_frames, emitted + step);
        int start = (emitted == 0) ? 0 : std::max(0, emitted - kVaeOverlap);
        int win = end - start;

        CUDA_CHECK(cudaMemcpyAsync(
            h->d_vae_codes, codes_t16 + start * 16,
            static_cast<size_t>(win) * 16 * sizeof(int32_t),
            cudaMemcpyHostToDevice, h->stream));
        if (decode_vae_window_gpu(h, h->d_vae_codes, win) != 0) return -2;

        int skip_s = (emitted - start) * kVaeUpsampleRate;
        int keep_s = (end - emitted) * kVaeUpsampleRate;
        CUDA_CHECK(cudaMemcpyAsync(
            h->h_pinned_pcm, h->d_vae_pcm + skip_s,
            static_cast<size_t>(keep_s) * sizeof(float),
            cudaMemcpyDeviceToHost, h->stream));
        CUDA_CHECK(cudaStreamSynchronize(h->stream));

        if (total_written < max_pcm_samples) {
            int cp = std::min(keep_s, max_pcm_samples - total_written);
            std::memcpy(pcm_out + total_written, h->h_pinned_pcm, static_cast<size_t>(cp) * sizeof(float));
        }
        total_written += keep_s;
        emitted = end;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    if (n_samples_out) *n_samples_out = total_written;
    if (vocoder_ms_out) *vocoder_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

} // extern "C"
