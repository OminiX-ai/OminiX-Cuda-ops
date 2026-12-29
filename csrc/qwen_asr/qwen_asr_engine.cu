// Hyperflare Native SM120 Engine & Polymorphic FP8 3-Tier KDN (`LMKDN001`) for Qwen3-ASR-1.7B
// Implements the pure C ABI in `qwen_asr_cuda.h` (`libqwen_asr_cuda.so`).
// Target: NVIDIA RTX PRO 6000 Blackwell (`-arch=sm_120a -O3 -std=c++17 -lcublasLt -lcublas`)

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qwen_asr_cuda.h"
#include "qwen_asr_kernels.cuh"
#include "qwen_asr_tokenizer.hpp"

#include <dirent.h>
#include <fcntl.h>
#ifndef O_DIRECT
#define O_DIRECT 040000
#endif
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ominix::qwen_asr {
namespace {

constexpr int kAudioDModel = 1024;
constexpr int kAudioLayers = 24;
constexpr int kAudioFfnDim = 4096;
constexpr int kDecHidden = 2048;
constexpr int kDecLayers = 28;
constexpr int kDecKvDim = 1024; // 8 KV heads * 128 head_dim
constexpr int kDecQkvDim = 4096;
constexpr int kDecInter = 6144;
constexpr int kDecGuDim = 12288;
constexpr int kVocabSize = 151936;

constexpr int kImStartId = 151644;
constexpr int kImEndId = 151645;
constexpr int kEndOfTextId = 151643;
constexpr int kAudioStartId = 151669;
constexpr int kAudioEndId = 151670;

constexpr int kMaxAudioSamples = 960000; // up to 60s @ 16kHz in AOT Static Arena
constexpr int kMaxMelFrames = 6000;
constexpr int kMaxAudioTokens = 60 * 13; // 780 post-CNN tokens per clip
constexpr int kMaxKdnTokens = 2048;      // up to 2048 hotword prefix / VAD window tokens per KDN slot
constexpr size_t kLtWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr size_t kODirectAlign = 4096;
constexpr size_t kKdnBlockElems = 64;
constexpr size_t kLmkdnPrefixBytes = 24; // 8B magic + 4B hdr_len + 8B payload_len + 4B crc32

#pragma pack(push, 1)
struct HycoreHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint32_t audio_d_model;
    uint32_t audio_layers;
    uint32_t audio_heads;
    uint32_t audio_ffn_dim;
    uint32_t dec_hidden_size;
    uint32_t dec_layers;
    uint32_t dec_q_heads;
    uint32_t dec_kv_heads;
    uint32_t dec_head_dim;
    uint32_t dec_inter_size;
    uint32_t vocab_size;
    uint32_t n_window_infer;
};
static_assert(sizeof(HycoreHeader) == 64, "HycoreHeader size mismatch");

struct HycoreTocEntry {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    int64_t  shape[4];
    uint64_t offset;
    uint32_t nbytes_lo;
    uint32_t nbytes_hi;
    uint64_t reserved;
};
static_assert(sizeof(HycoreTocEntry) == 128, "HycoreTocEntry size mismatch");
#pragma pack(pop)

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline int post_cnn_len_single(int L) {
    if (L <= 0) return 0;
    for (int i = 0; i < 3; ++i) {
        L = (L - 1) / 2 + 1;
    }
    return L;
}

inline uint32_t crc32_ieee_two(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen) {
    uint32_t crc = 0xFFFFFFFFu;
    auto feed = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            crc ^= static_cast<uint32_t>(p[i]);
            for (int bit = 0; bit < 8; ++bit) {
                uint32_t mask = -(crc & 1u);
                crc = (crc >> 1) ^ (0xEDB88320u & mask);
            }
        }
    };
    feed(a, alen);
    feed(b, blen);
    return ~crc;
}

inline std::string hash_kdn_filename(const std::string& key) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL ^ 0x9E3779B97F4A7C15ULL;
    for (unsigned char c : key) {
        h1 ^= c;
        h1 *= 1099511628211ULL;
        h2 ^= (c + 0x55u);
        h2 *= 14695981039346656037ULL;
    }
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx.kdn",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf);
}

inline void mkdir_p(const std::string& dir) {
    if (dir.empty()) return;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur += dir[i];
        if (dir[i] == '/' || i + 1 == dir.size()) {
            if (!cur.empty()) ::mkdir(cur.c_str(), 0775);
        }
    }
}

__global__ void add_bias_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ d_x,
    const float* __restrict__ d_bias,
    int rows,
    int cols) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % cols);
    d_x[idx] = __float2bfloat16(__bfloat162float(d_x[idx]) + d_bias[c]);
}

__global__ void cosine_accum_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    int64_t n,
    double* __restrict__ out_dot_na_nb) { // [3]: dot, norm_a2, norm_b2
    __shared__ double s_dot[8];
    __shared__ double s_na[8];
    __shared__ double s_nb[8];

    const int tid = threadIdx.x;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int64_t i = gid; i < n; i += stride) {
        double va = static_cast<double>(__bfloat162float(a[i]));
        double vb = static_cast<double>(__bfloat162float(b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }

    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, off);
        na += __shfl_down_sync(0xffffffffu, na, off);
        nb += __shfl_down_sync(0xffffffffu, nb, off);
    }
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) {
        s_dot[wid] = dot;
        s_na[wid] = na;
        s_nb[wid] = nb;
    }
    __syncthreads();
    if (wid == 0) {
        double bdot = (lane < 8) ? s_dot[lane] : 0.0;
        double bna = (lane < 8) ? s_na[lane] : 0.0;
        double bnb = (lane < 8) ? s_nb[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) {
            bdot += __shfl_down_sync(0xffffffffu, bdot, off);
            bna += __shfl_down_sync(0xffffffffu, bna, off);
            bnb += __shfl_down_sync(0xffffffffu, bnb, off);
        }
        if (lane == 0) {
            atomicAdd(&out_dot_na_nb[0], bdot);
            atomicAdd(&out_dot_na_nb[1], bna);
            atomicAdd(&out_dot_na_nb[2], bnb);
        }
    }
}

struct AudioLayerWeights {
    const float*         ln1_w = nullptr;
    const float*         ln1_b = nullptr;
    const __nv_bfloat16* qkv_w = nullptr;
    const float*         qkv_b = nullptr;
    const __nv_bfloat16* out_w = nullptr;
    const float*         out_b = nullptr;
    const float*         ln2_w = nullptr;
    const float*         ln2_b = nullptr;
    const __nv_bfloat16* fc1_w = nullptr;
    const float*         fc1_b = nullptr;
    const __nv_bfloat16* fc2_w = nullptr;
    const float*         fc2_b = nullptr;
};

struct DecLayerWeights {
    const __nv_bfloat16*     in_norm_w = nullptr;
    const __nv_bfloat16*     post_norm_w = nullptr;
    const __nv_bfloat16*     q_norm_w = nullptr;
    const __nv_bfloat16*     k_norm_w = nullptr;

    const __nv_bfloat16*     qkv_bf16 = nullptr;
    const __nv_fp8_storage_t* qkv_fp8 = nullptr;
    const float*             qkv_scale_row = nullptr;

    const __nv_bfloat16*     o_bf16 = nullptr;
    const __nv_fp8_storage_t* o_fp8 = nullptr;
    const float*             o_scale_row = nullptr;

    const __nv_bfloat16*     gu_bf16 = nullptr;
    const __nv_fp8_storage_t* gu_fp8 = nullptr;
    const float*             gu_scale_row = nullptr;

    const __nv_bfloat16*     down_bf16 = nullptr;
    const __nv_fp8_storage_t* down_fp8 = nullptr;
    const float*             down_scale_row = nullptr;
};

struct KdnL1Slot {
    __nv_fp8_storage_t* d_fp8 = nullptr;
    float*              d_scales = nullptr;
    bool                in_use = false;
    std::string         key;
};

struct KdnL2Slot {
    uint8_t*    h_pinned_fp8 = nullptr;
    float*      h_pinned_scales = nullptr;
    bool        in_use = false;
    std::string key;
};

struct KdnEntryMeta {
    std::string         key;
    std::string         ctx_id;
    qwen_asr_kdn_kind_t kind = QWEN_ASR_KDN_CAUSAL_PAGED_KV;
    int                 num_tokens = 0;
    size_t              fp8_bytes = 0;
    size_t              scale_bytes = 0;
    int                 l1_slot = -1;
    int                 l2_slot = -1;
    bool                on_l3 = false;
    std::string         l3_path;
    bool                pinned = false;
    uint64_t            last_access_tick = 0;
    double              verified_cosine = 0.0;
};

struct GraphBucket {
    int             batch_size = 0;
    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

} // namespace
} // namespace ominix::qwen_asr

struct qwen_asr_cuda_ctx {
    qwen_asr_cuda_params_t params{};
    std::string            hycore_path_s;
    std::string            vocab_path_s;
    std::string            merges_path_s;
    std::string            kdn_l3_dir_s;

    std::mutex             mtx;
    volatile int32_t       step_yield = 0;

    // mmap handle for HYASR120 bundle
    int                    hycore_fd = -1;
    void*                  hycore_mmap = nullptr;
    size_t                 hycore_bytes = 0;

    ominix::qwen_asr::QwenBpeTokenizer tokenizer;

    cudaStream_t           stream = nullptr;
    cublasLtHandle_t       lt_handle = nullptr;

    // Single contiguous HBM Weight Pool + Single contiguous AOT Static Scratch Arena
    uint8_t*               d_weight_pool = nullptr;
    size_t                 weight_vram_bytes = 0;

    uint8_t*               d_arena = nullptr;
    size_t                 arena_vram_bytes = 0;

    uint8_t*               d_kdn_l1_pool = nullptr;
    size_t                 kdn_l1_vram_bytes = 0;
    size_t                 peak_vram_bytes = 0;

    // Pinned host buffers (allocated once at load, 0 runtime allocations)
    uint8_t*               h_kdn_l2_pool = nullptr;
    size_t                 kdn_l2_host_bytes = 0;
    uint8_t*               h_kdn_io_stage = nullptr; // 4K-aligned stage for L3 O_DIRECT build/parse
    size_t                 kdn_slot_fp8_cap = 0;
    size_t                 kdn_slot_scale_cap = 0;
    size_t                 kdn_slot_stride = 0;

    int32_t*               h_pinned_next_tok = nullptr;    // [16]
    int32_t*               h_pinned_pos = nullptr;         // [16]
    int32_t*               h_pinned_valid_s = nullptr;     // [16]
    int32_t*               h_pinned_token_ids = nullptr;   // [16 * max_seq_len]
    int32_t*               h_pinned_audio_idx = nullptr;   // [4 * 16 * kMaxAudioTokens]
    double*                h_pinned_cos_stats = nullptr;   // [3]

    // Device weights
    const float*           w_mel_filters = nullptr;
    const float*           w_hann = nullptr;
    const __nv_bfloat16*   w_audio_pos_emb = nullptr;
    const __nv_bfloat16*   w_conv1_w = nullptr;
    const float*           w_conv1_b = nullptr;
    const __nv_bfloat16*   w_conv2_w = nullptr;
    const float*           w_conv2_b = nullptr;
    const __nv_bfloat16*   w_conv3_w = nullptr;
    const float*           w_conv3_b = nullptr;
    const __nv_bfloat16*   w_conv_out_w = nullptr;
    ominix::qwen_asr::AudioLayerWeights w_audio_layers[ominix::qwen_asr::kAudioLayers];
    const float*           w_audio_ln_post_w = nullptr;
    const float*           w_audio_ln_post_b = nullptr;
    const __nv_bfloat16*   w_proj1_w = nullptr;
    const float*           w_proj1_b = nullptr;
    const __nv_bfloat16*   w_proj2_w = nullptr;
    const float*           w_proj2_b = nullptr;

    const __nv_bfloat16*       w_embed_tokens = nullptr;
    const __nv_fp8_storage_t*  w_lm_head_fp8 = nullptr;
    const float*               w_lm_head_scale_row = nullptr;
    const __nv_bfloat16*       w_dec_norm = nullptr;
    ominix::qwen_asr::DecLayerWeights w_dec_layers[ominix::qwen_asr::kDecLayers];

    // Device AOT Static Scratch Arena pointers
    float*                 d_dft_cos = nullptr;       // [201 * 400]
    float*                 d_dft_sin = nullptr;       // [201 * 400]
    void*                  d_lt_ws = nullptr;         // 32 MiB
    __nv_bfloat16*         d_w_unpack = nullptr;      // [12288 * 2048] BF16 (48 MiB)

    // KV Cache [alloc_batch, max_seq_len, 8, 128] * 2 * 28
    int                    alloc_batch = 8;
    __nv_bfloat16*         d_k_cache[ominix::qwen_asr::kDecLayers]{};
    __nv_bfloat16*         d_v_cache[ominix::qwen_asr::kDecLayers]{};
    __nv_bfloat16**        d_k_ptrs_dev = nullptr;    // [28]
    __nv_bfloat16**        d_v_ptrs_dev = nullptr;    // [28]

    // Audio & Prefill & Decode Scratch inside d_arena
    float*                 d_pcm = nullptr;           // [kMaxAudioSamples]
    float*                 d_mel_raw = nullptr;       // [128 * kMaxMelFrames]
    uint32_t*              d_max_sortable = nullptr;  // [4]
    __nv_bfloat16*         d_chunks = nullptr;        // [alloc_batch * kMaxAudioChunks * 128 * 100]
    int32_t*               d_src_chunk = nullptr;     // [alloc_batch * kMaxAudioTokens]
    int32_t*               d_src_fpos = nullptr;      // [alloc_batch * kMaxAudioTokens]
    int32_t*               d_cu_seqlens = nullptr;    // [alloc_batch * 16 + 4]

    // Large transient scratch region (aliased cleanly between Audio CNN, Audio Encoder, Decoder Prefill, and KDN BF16 pack/unpack!)
    uint8_t*               d_stage_big = nullptr;
    size_t                 stage_big_bytes = 0;

    // Persistent Decode State (bound to 6-bucket CUDA Graphs!)
    __nv_bfloat16*         d_dec_h = nullptr;         // [16, 2048]
    __nv_bfloat16*         d_dec_norm = nullptr;      // [16, 2048]
    __nv_bfloat16*         d_dec_qkv = nullptr;       // [16, 4096]
    __nv_bfloat16*         d_dec_q = nullptr;         // [16, 2048]
    __nv_bfloat16*         d_dec_attn = nullptr;      // [16, 2048]
    __nv_bfloat16*         d_dec_gu = nullptr;        // [16, 12288]
    __nv_bfloat16*         d_dec_ffn = nullptr;       // [16, 6144]
    __nv_bfloat16*         d_logits = nullptr;        // [16, 151936]
    int32_t*               d_next_tokens = nullptr;   // [16]
    int32_t*               d_base_pos = nullptr;      // [16]
    int32_t*               d_decode_pos = nullptr;    // [16]
    int32_t*               d_valid_s = nullptr;       // [16]
    int32_t*               d_token_ids = nullptr;     // [16 * max_seq_len]
    float*                 d_argmax_vals = nullptr;   // [16 * 128]
    int32_t*               d_argmax_idxs = nullptr;   // [16 * 128]
    double*                d_cos_stats = nullptr;     // [3]

    std::vector<ominix::qwen_asr::GraphBucket> graphs;

    // 3-Tier FP8 KDN state
    uint64_t                                                      kdn_tick = 0;
    std::vector<ominix::qwen_asr::KdnL1Slot>                      l1_slots;
    std::vector<ominix::qwen_asr::KdnL2Slot>                      l2_slots;
    std::unordered_map<std::string, ominix::qwen_asr::KdnEntryMeta> kdn_index;
    qwen_asr_kdn_stats_t                                          kdn_stats{};
    qwen_asr_cuda_timing_t                                        last_timing{};
};

namespace ominix::qwen_asr {
namespace {

void refresh_kdn_resident_counts(qwen_asr_cuda_ctx_t* ctx) {
    uint32_t c1 = 0, c2 = 0, c3 = 0;
    for (const auto& kv : ctx->kdn_index) {
        if (kv.second.l1_slot >= 0) ++c1;
        if (kv.second.l2_slot >= 0) ++c2;
        if (kv.second.on_l3) ++c3;
    }
    ctx->kdn_stats.l1_resident_count = c1;
    ctx->kdn_stats.l2_resident_count = c2;
    ctx->kdn_stats.l3_resident_count = c3;
}

void run_decoder_linear(
    qwen_asr_cuda_ctx_t* ctx,
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w_bf16,
    const __nv_fp8_storage_t* d_w_fp8,
    const float* d_scale_row,
    __nv_bfloat16* d_y,
    int M,
    int N,
    int K,
    bool add_residual_to_y) {
    if (ctx->params.use_fp8_gemm) {
        if (M <= 16) {
            launch_sm120_fp8_gemv_bf16(
                d_x, d_w_fp8, d_scale_row,
                add_residual_to_y ? d_y : nullptr,
                d_y, M, N, K, ctx->stream);
        } else {
            launch_unpack_fp8_rowscale_to_bf16(
                d_w_fp8, d_scale_row, ctx->d_w_unpack, N, K, ctx->stream);
            cublaslt_gemm_bf16(
                ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                d_x, ctx->d_w_unpack, d_y,
                M, N, K, 1.0f, add_residual_to_y ? 1.0f : 0.0f, ctx->stream);
        }
    } else {
        cublaslt_gemm_bf16(
            ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
            d_x, d_w_bf16, d_y,
            M, N, K, 1.0f, add_residual_to_y ? 1.0f : 0.0f, ctx->stream);
    }
}

// Single decode step for batch size B (captured into CUDA Graph!)
void enqueue_decode_step(qwen_asr_cuda_ctx_t* ctx, int B) {
    for (int l = 0; l < kDecLayers; ++l) {
        const auto& lw = ctx->w_dec_layers[l];
        launch_rmsnorm_bf16(ctx->d_dec_h, lw.in_norm_w, ctx->d_dec_norm, B, kDecHidden, 1e-6f, ctx->stream);
        run_decoder_linear(ctx, ctx->d_dec_norm, lw.qkv_bf16, lw.qkv_fp8, lw.qkv_scale_row,
                           ctx->d_dec_qkv, B, kDecQkvDim, kDecHidden, false);
        launch_qknorm_rope_kvcache_bf16(
            ctx->d_dec_qkv, lw.q_norm_w, lw.k_norm_w, ctx->d_decode_pos,
            ctx->d_dec_q, ctx->d_k_cache[l], ctx->d_v_cache[l],
            B, 1, ctx->params.max_seq_len, 1e-6f, 1000000.0f, ctx->stream);
        launch_gqa_decode_attn_bf16(
            ctx->d_dec_q, ctx->d_k_cache[l], ctx->d_v_cache[l], ctx->d_decode_pos,
            ctx->d_dec_attn, B, ctx->params.max_seq_len, ctx->stream);
        run_decoder_linear(ctx, ctx->d_dec_attn, lw.o_bf16, lw.o_fp8, lw.o_scale_row,
                           ctx->d_dec_h, B, kDecHidden, kDecHidden, true);

        launch_rmsnorm_bf16(ctx->d_dec_h, lw.post_norm_w, ctx->d_dec_norm, B, kDecHidden, 1e-6f, ctx->stream);
        run_decoder_linear(ctx, ctx->d_dec_norm, lw.gu_bf16, lw.gu_fp8, lw.gu_scale_row,
                           ctx->d_dec_gu, B, kDecGuDim, kDecHidden, false);
        launch_swiglu_bf16(ctx->d_dec_gu, ctx->d_dec_ffn, B, kDecInter, ctx->stream);
        run_decoder_linear(ctx, ctx->d_dec_ffn, lw.down_bf16, lw.down_fp8, lw.down_scale_row,
                           ctx->d_dec_h, B, kDecHidden, kDecInter, true);
    }
    launch_rmsnorm_bf16(ctx->d_dec_h, ctx->w_dec_norm, ctx->d_dec_norm, B, kDecHidden, 1e-6f, ctx->stream);
    launch_sm120_fp8_gemv_bf16(
        ctx->d_dec_norm, ctx->w_lm_head_fp8, ctx->w_lm_head_scale_row,
        nullptr, ctx->d_logits, B, kVocabSize, kDecHidden, ctx->stream);
    launch_argmax_embed_advance_pos(
        ctx->d_logits, ctx->w_embed_tokens, ctx->d_next_tokens, ctx->d_dec_h, ctx->d_decode_pos,
        ctx->d_argmax_vals, ctx->d_argmax_idxs, B, kVocabSize, kDecHidden, /*advance_pos=*/1, ctx->stream);
}

// Decoder prefill on d_prefill_h [B, S, 2048]
void run_decoder_prefill(
    qwen_asr_cuda_ctx_t* ctx,
    __nv_bfloat16* d_prefill_h,
    int B,
    int S,
    const int32_t* h_base_pos,
    const int32_t* h_valid_s,
    bool emit_first_token) {
    const int M = B * S;
    std::memcpy(ctx->h_pinned_pos, h_base_pos, B * sizeof(int32_t));
    cudaMemcpyAsync(ctx->d_base_pos, ctx->h_pinned_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);

    const int32_t* d_val_ptr = nullptr;
    if (h_valid_s) {
        std::memcpy(ctx->h_pinned_valid_s, h_valid_s, B * sizeof(int32_t));
        cudaMemcpyAsync(ctx->d_valid_s, ctx->h_pinned_valid_s, B * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
        d_val_ptr = ctx->d_valid_s;
    }

    // Sub-allocate prefill activation buffers inside d_stage_big after d_prefill_h [M, 2048]
    uint8_t* ptr = reinterpret_cast<uint8_t*>(d_prefill_h) + align_up(static_cast<size_t>(M) * kDecHidden * 2, 256);
    __nv_bfloat16* d_norm = reinterpret_cast<__nv_bfloat16*>(ptr);
    ptr += align_up(static_cast<size_t>(M) * kDecHidden * 2, 256);
    __nv_bfloat16* d_qkv = reinterpret_cast<__nv_bfloat16*>(ptr);
    ptr += align_up(static_cast<size_t>(M) * kDecQkvDim * 2, 256);
    __nv_bfloat16* d_q = reinterpret_cast<__nv_bfloat16*>(ptr);
    ptr += align_up(static_cast<size_t>(M) * kDecHidden * 2, 256);
    __nv_bfloat16* d_attn = d_q; // reuse after attention output or use separate buffer!
    // Wait: d_q is input to gqa_prefill_causal_attn_bf16 and d_attn is output -> MUST NOT alias!
    d_attn = reinterpret_cast<__nv_bfloat16*>(ptr);
    ptr += align_up(static_cast<size_t>(M) * kDecHidden * 2, 256);
    __nv_bfloat16* d_gu = reinterpret_cast<__nv_bfloat16*>(ptr);
    ptr += align_up(static_cast<size_t>(M) * kDecGuDim * 2, 256);
    __nv_bfloat16* d_ffn = reinterpret_cast<__nv_bfloat16*>(ptr);

    for (int l = 0; l < kDecLayers; ++l) {
        const auto& lw = ctx->w_dec_layers[l];
        launch_rmsnorm_bf16(d_prefill_h, lw.in_norm_w, d_norm, M, kDecHidden, 1e-6f, ctx->stream);
        run_decoder_linear(ctx, d_norm, lw.qkv_bf16, lw.qkv_fp8, lw.qkv_scale_row,
                           d_qkv, M, kDecQkvDim, kDecHidden, false);
        launch_qknorm_rope_kvcache_bf16(
            d_qkv, lw.q_norm_w, lw.k_norm_w, ctx->d_base_pos,
            d_q, ctx->d_k_cache[l], ctx->d_v_cache[l],
            B, S, ctx->params.max_seq_len, 1e-6f, 1000000.0f, ctx->stream);
        launch_gqa_prefill_causal_attn_bf16(
            d_q, ctx->d_k_cache[l], ctx->d_v_cache[l], ctx->d_base_pos, d_val_ptr,
            d_attn, B, S, ctx->params.max_seq_len, ctx->stream);
        run_decoder_linear(ctx, d_attn, lw.o_bf16, lw.o_fp8, lw.o_scale_row,
                           d_prefill_h, M, kDecHidden, kDecHidden, true);

        launch_rmsnorm_bf16(d_prefill_h, lw.post_norm_w, d_norm, M, kDecHidden, 1e-6f, ctx->stream);
        run_decoder_linear(ctx, d_norm, lw.gu_bf16, lw.gu_fp8, lw.gu_scale_row,
                           d_gu, M, kDecGuDim, kDecHidden, false);
        launch_swiglu_bf16(d_gu, d_ffn, M, kDecInter, ctx->stream);
        run_decoder_linear(ctx, d_ffn, lw.down_bf16, lw.down_fp8, lw.down_scale_row,
                           d_prefill_h, M, kDecHidden, kDecInter, true);
    }

    if (emit_first_token) {
        for (int b = 0; b < B; ++b) {
            int vs = h_valid_s ? h_valid_s[b] : S;
            ctx->h_pinned_pos[b] = h_base_pos[b] + vs;
        }
        cudaMemcpyAsync(ctx->d_decode_pos, ctx->h_pinned_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);

        launch_gather_last_hidden_bf16(d_prefill_h, d_val_ptr, ctx->d_dec_h, B, S, kDecHidden, ctx->stream);
        launch_rmsnorm_bf16(ctx->d_dec_h, ctx->w_dec_norm, ctx->d_dec_norm, B, kDecHidden, 1e-6f, ctx->stream);
        launch_sm120_fp8_gemv_bf16(
            ctx->d_dec_norm, ctx->w_lm_head_fp8, ctx->w_lm_head_scale_row,
            nullptr, ctx->d_logits, B, kVocabSize, kDecHidden, ctx->stream);
        launch_argmax_embed_advance_pos(
            ctx->d_logits, ctx->w_embed_tokens, ctx->d_next_tokens, ctx->d_dec_h, ctx->d_decode_pos,
            ctx->d_argmax_vals, ctx->d_argmax_idxs, B, kVocabSize, kDecHidden, /*advance_pos=*/0, ctx->stream);
    }
}

// Run Audio Frontend + 24L AudioEncoder + Projector on 1 or more clips!
// Writes projected [total_audio_tokens, 2048] BF16 at the start of d_audio_embeds_out.
void run_audio_encoder_batch(
    qwen_asr_cuda_ctx_t* ctx,
    const float* const* samples_list,
    const size_t* num_samples_list,
    int batch_size,
    __nv_bfloat16* d_audio_embeds_out,
    std::vector<int>& mel_frames_out,
    std::vector<int>& audio_tokens_out,
    double* mel_ms_out,
    double* enc_ms_out) {
    mel_frames_out.resize(batch_size);
    audio_tokens_out.resize(batch_size);

    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventCreate(&ev2);
    cudaEventRecord(ev0, ctx->stream);

    int total_chunks = 0;
    int total_valid_frames = 0;
    std::vector<int32_t> h_src_chunk;
    std::vector<int32_t> h_src_fpos;
    std::vector<int32_t> h_cu_seqlens;
    h_cu_seqlens.push_back(0);

    for (int b = 0; b < batch_size; ++b) {
        int raw_ns = static_cast<int>(std::min<size_t>(num_samples_list[b], kMaxAudioSamples));
        int ns = std::max(160, raw_ns);
        int mel_T = std::min(kMaxMelFrames, std::max(1, ns / 160));
        int num_c = (mel_T + 99) / 100;
        mel_frames_out[b] = mel_T;

        if (raw_ns < ns) {
            cudaMemsetAsync(ctx->d_pcm, 0, ns * sizeof(float), ctx->stream);
        }
        if (raw_ns > 0) {
            cudaMemcpyAsync(ctx->d_pcm, samples_list[b], raw_ns * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
        }
        cudaMemsetAsync(ctx->d_max_sortable, 0, sizeof(uint32_t), ctx->stream);
        __nv_bfloat16* d_dst_chunks = ctx->d_chunks + static_cast<size_t>(total_chunks) * 128 * 100;
        launch_stft_mel_chunk_bf16(
            ctx->d_pcm, ns, mel_T, num_c,
            ctx->w_hann, ctx->d_dft_cos, ctx->d_dft_sin, ctx->w_mel_filters,
            ctx->d_mel_raw, ctx->d_max_sortable, d_dst_chunks, ctx->stream);

        int clip_cnn_frames = 0;
        for (int c = 0; c < num_c; ++c) {
            int L_c = std::min(100, std::max(0, mel_T - c * 100));
            int vf = post_cnn_len_single(L_c);
            for (int f = 0; f < vf; ++f) {
                h_src_chunk.push_back(total_chunks + c);
                h_src_fpos.push_back(f);
            }
            clip_cnn_frames += vf;
        }
        audio_tokens_out[b] = clip_cnn_frames;
        total_chunks += num_c;
        total_valid_frames += clip_cnn_frames;

        // Windowing matches Qwen3ASREncoder get_audio_cu_seqlens (n_window=50, n_window_infer=800 -> 104 frames/window)
        int rem = clip_cnn_frames;
        while (rem > 0) {
            int wlen = std::min(104, rem);
            h_cu_seqlens.push_back(h_cu_seqlens.back() + wlen);
            rem -= wlen;
        }
    }

    cudaEventRecord(ev1, ctx->stream);

    const int num_windows = static_cast<int>(h_cu_seqlens.size()) - 1;
    std::memcpy(ctx->h_pinned_audio_idx, h_src_chunk.data(), total_valid_frames * sizeof(int32_t));
    std::memcpy(ctx->h_pinned_audio_idx + total_valid_frames, h_src_fpos.data(), total_valid_frames * sizeof(int32_t));
    std::memcpy(ctx->h_pinned_audio_idx + 2 * total_valid_frames, h_cu_seqlens.data(), h_cu_seqlens.size() * sizeof(int32_t));

    cudaMemcpyAsync(ctx->d_src_chunk, ctx->h_pinned_audio_idx, total_valid_frames * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_src_fpos, ctx->h_pinned_audio_idx + total_valid_frames, total_valid_frames * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_cu_seqlens, ctx->h_pinned_audio_idx + 2 * total_valid_frames, h_cu_seqlens.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);

    // Sub-allocate CNN + Encoder buffers inside d_stage_big (after d_audio_embeds_out)
    uint8_t* p = reinterpret_cast<uint8_t*>(d_audio_embeds_out) +
                 align_up(static_cast<size_t>(total_valid_frames) * kDecHidden * 2, 256);

    // Stage 1: Conv1 -> Conv2 -> Conv3 -> conv_out -> pack
    size_t conv1_bytes = align_up(static_cast<size_t>(total_chunks) * 480 * 64 * 50 * 2, 256);
    size_t im2col_bytes = align_up(static_cast<size_t>(total_chunks) * 32 * 25 * 4320 * 2, 256);
    size_t gemm_bytes = align_up(static_cast<size_t>(total_chunks) * 32 * 25 * 480 * 2, 256);

    __nv_bfloat16* d_c1 = reinterpret_cast<__nv_bfloat16*>(p);
    __nv_bfloat16* d_col = reinterpret_cast<__nv_bfloat16*>(p + conv1_bytes);
    __nv_bfloat16* d_cg = reinterpret_cast<__nv_bfloat16*>(p + conv1_bytes + im2col_bytes);
    (void)gemm_bytes;

    // Conv1: [N_c, 1, 128, 100] -> [N_c, 480, 64, 50]
    launch_conv2d1_gelu_bf16(ctx->d_chunks, ctx->w_conv1_w, ctx->w_conv1_b, d_c1, total_chunks, ctx->stream);

    // Conv2: im2col -> GEMM -> bias+gelu NCHW [N_c, 480, 32, 25] (written back into d_c1!)
    launch_im2col_3x3_s2_p1_bf16(d_c1, d_col, total_chunks, 480, 64, 50, 32, 25, ctx->stream);
    cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                       d_col, ctx->w_conv2_w, d_cg, total_chunks * 800, 480, 4320, 1.0f, 0.0f, ctx->stream);
    launch_conv_bias_gelu_to_nchw_bf16(d_cg, ctx->w_conv2_b, d_c1, total_chunks, 480, 32, 25, ctx->stream);

    // Conv3: im2col -> GEMM -> bias+gelu permute [N_c * 13, 7680] into d_col
    launch_im2col_3x3_s2_p1_bf16(d_c1, d_col, total_chunks, 480, 32, 25, 16, 13, ctx->stream);
    cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                       d_col, ctx->w_conv3_w, d_cg, total_chunks * 208, 480, 4320, 1.0f, 0.0f, ctx->stream);
    launch_conv3_bias_gelu_permute_bf16(d_cg, ctx->w_conv3_b, d_col, total_chunks, ctx->stream);

    // conv_out: [N_c * 13, 7680] @ [1024, 7680]^T -> d_cg [N_c * 13, 1024]
    cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                       d_col, ctx->w_conv_out_w, d_cg, total_chunks * 13, kAudioDModel, 7680, 1.0f, 0.0f, ctx->stream);

    // Stage 2: 24L AudioEncoder on packed valid frames [T_aud, 1024]
    __nv_bfloat16* d_enc_h = d_c1; // [T_aud, 1024]
    __nv_bfloat16* d_enc_norm = d_enc_h + align_up(static_cast<size_t>(total_valid_frames) * kAudioDModel, 128);
    __nv_bfloat16* d_enc_qkv = d_enc_norm + align_up(static_cast<size_t>(total_valid_frames) * kAudioDModel, 128);
    __nv_bfloat16* d_enc_attn = d_enc_qkv + align_up(static_cast<size_t>(total_valid_frames) * 3072, 128);
    __nv_bfloat16* d_enc_ffn = d_enc_attn + align_up(static_cast<size_t>(total_valid_frames) * kAudioDModel, 128);
    __nv_bfloat16* d_enc_tmp = d_enc_ffn + align_up(static_cast<size_t>(total_valid_frames) * kAudioFfnDim, 128);

    launch_pack_audio_frames_pos_emb_bf16(
        d_cg, ctx->w_audio_pos_emb, ctx->d_src_chunk, ctx->d_src_fpos,
        d_enc_h, total_valid_frames, kAudioDModel, ctx->stream);

    for (int l = 0; l < kAudioLayers; ++l) {
        const auto& al = ctx->w_audio_layers[l];
        launch_layernorm_bf16(d_enc_h, al.ln1_w, al.ln1_b, d_enc_norm, total_valid_frames, kAudioDModel, 1e-5f, ctx->stream);
        cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                           d_enc_norm, al.qkv_w, d_enc_qkv, total_valid_frames, 3072, kAudioDModel, 1.0f, 0.0f, ctx->stream);
        launch_audio_window_mha_bf16(d_enc_qkv, al.qkv_b, ctx->d_cu_seqlens, d_enc_attn, num_windows, ctx->stream);
        cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                           d_enc_attn, al.out_w, d_enc_tmp, total_valid_frames, kAudioDModel, kAudioDModel, 1.0f, 0.0f, ctx->stream);
        launch_bias_residual_add_bf16(d_enc_tmp, d_enc_h, al.out_b, d_enc_h, total_valid_frames, kAudioDModel, ctx->stream);

        launch_layernorm_bf16(d_enc_h, al.ln2_w, al.ln2_b, d_enc_norm, total_valid_frames, kAudioDModel, 1e-5f, ctx->stream);
        cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                           d_enc_norm, al.fc1_w, d_enc_ffn, total_valid_frames, kAudioFfnDim, kAudioDModel, 1.0f, 0.0f, ctx->stream);
        launch_bias_gelu_erf_bf16(d_enc_ffn, al.fc1_b, d_enc_ffn, total_valid_frames, kAudioFfnDim, ctx->stream);
        cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                           d_enc_ffn, al.fc2_w, d_enc_tmp, total_valid_frames, kAudioDModel, kAudioFfnDim, 1.0f, 0.0f, ctx->stream);
        launch_bias_residual_add_bf16(d_enc_tmp, d_enc_h, al.fc2_b, d_enc_h, total_valid_frames, kAudioDModel, ctx->stream);
    }

    // Post-LN + MultiModal Projector: proj1 (1024->1024) + GELU + proj2 (1024->2048)
    launch_layernorm_bf16(d_enc_h, ctx->w_audio_ln_post_w, ctx->w_audio_ln_post_b,
                          d_enc_norm, total_valid_frames, kAudioDModel, 1e-5f, ctx->stream);
    cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                       d_enc_norm, ctx->w_proj1_w, d_enc_tmp, total_valid_frames, kAudioDModel, kAudioDModel, 1.0f, 0.0f, ctx->stream);
    launch_bias_gelu_erf_bf16(d_enc_tmp, ctx->w_proj1_b, d_enc_tmp, total_valid_frames, kAudioDModel, ctx->stream);
    cublaslt_gemm_bf16(ctx->lt_handle, ctx->d_lt_ws, kLtWorkspaceBytes,
                       d_enc_tmp, ctx->w_proj2_w, d_audio_embeds_out, total_valid_frames, kDecHidden, kAudioDModel, 1.0f, 0.0f, ctx->stream);
    int64_t proj_elems = static_cast<int64_t>(total_valid_frames) * kDecHidden;
    add_bias_inplace_bf16_kernel<<<static_cast<unsigned int>((proj_elems + 255) / 256), 256, 0, ctx->stream>>>(
        d_audio_embeds_out, ctx->w_proj2_b, total_valid_frames, kDecHidden);

    cudaEventRecord(ev2, ctx->stream);
    cudaEventSynchronize(ev2);
    float m_ms = 0.0f, e_ms = 0.0f;
    cudaEventElapsedTime(&m_ms, ev0, ev1);
    cudaEventElapsedTime(&e_ms, ev1, ev2);
    if (mel_ms_out) *mel_ms_out = static_cast<double>(m_ms);
    if (enc_ms_out) *enc_ms_out = static_cast<double>(e_ms);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev2);
}

std::vector<int32_t> build_system_prefix_tokens(qwen_asr_cuda_ctx_t* ctx, const char* system_prompt) {
    // Matches Qwen3-ASR chat_template:
    // <|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|>
    std::vector<int32_t> ids = {kImStartId, 8948, 198};
    if (system_prompt && system_prompt[0] != '\0') {
        auto body = ctx->tokenizer.encode(std::string(system_prompt));
        const int max_body = std::max(16, std::min(kMaxKdnTokens - 16, ctx->params.max_seq_len - 512));
        if (static_cast<int>(body.size()) > max_body) body.resize(max_body);
        for (int id : body) ids.push_back(static_cast<int32_t>(id));
    }
    const int32_t tail[6] = {kImEndId, 198, kImStartId, 872, 198, kAudioStartId};
    for (int i = 0; i < 6; ++i) ids.push_back(tail[i]);
    return ids;
}

// Write LMKDN001 binary frame to L3 NVMe via 4096-byte O_DIRECT
bool write_l3_odirect_frame(
    qwen_asr_cuda_ctx_t* ctx,
    KdnEntryMeta& meta,
    const uint8_t* h_fp8,
    const float* h_scales) {
    if (ctx->kdn_l3_dir_s.empty()) return false;
    mkdir_p(ctx->kdn_l3_dir_s);

    const char* kind_str = (meta.kind == QWEN_ASR_KDN_STREAMING_WINDOW)
                               ? "StreamingWindowState"
                               : "CausalPagedKv";
    char hdr_buf[512];
    int hdr_len = std::snprintf(
        hdr_buf, sizeof(hdr_buf),
        "{\"format\":\"LMKDN001\",\"artifact_kind\":\"%s\",\"model\":\"Qwen3-ASR-1.7B\","
        "\"quant\":\"fp8_e4m3_block64\",\"num_layers\":28,\"kv_dim\":1024,"
        "\"num_tokens\":%d,\"fp8_bytes\":%zu,\"scale_bytes\":%zu}",
        kind_str, meta.num_tokens, meta.fp8_bytes, meta.scale_bytes);
    if (hdr_len <= 0 || hdr_len >= static_cast<int>(sizeof(hdr_buf))) return false;

    const uint64_t payload_len = meta.fp8_bytes + meta.scale_bytes;
    const size_t raw_len = kLmkdnPrefixBytes + static_cast<size_t>(hdr_len) + payload_len;
    const size_t aligned_len = align_up(raw_len, kODirectAlign);

    uint8_t* stage = ctx->h_kdn_io_stage;
    std::memcpy(stage, "LMKDN001", 8);
    uint32_t hl_le = static_cast<uint32_t>(hdr_len);
    std::memcpy(stage + 8, &hl_le, 4);
    std::memcpy(stage + 12, &payload_len, 8);
    std::memcpy(stage + kLmkdnPrefixBytes, hdr_buf, hdr_len);

    uint8_t* payload_dst = stage + kLmkdnPrefixBytes + hdr_len;
    std::memcpy(payload_dst, h_fp8, meta.fp8_bytes);
    std::memcpy(payload_dst + meta.fp8_bytes, h_scales, meta.scale_bytes);
    if (aligned_len > raw_len) {
        std::memset(stage + raw_len, 0, aligned_len - raw_len);
    }

    uint32_t crc = crc32_ieee_two(
        reinterpret_cast<const uint8_t*>(hdr_buf), static_cast<size_t>(hdr_len),
        payload_dst, payload_len);
    std::memcpy(stage + 20, &crc, 4);

    std::string path = ctx->kdn_l3_dir_s + "/" + hash_kdn_filename(meta.key);
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0664);
    bool used_odirect = (fd >= 0);
    if (fd < 0) {
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
    }
    if (fd < 0) return false;

    size_t done = 0;
    while (done < aligned_len) {
        ssize_t w = ::write(fd, stage + done, aligned_len - done);
        if (w <= 0) {
            ::close(fd);
            return false;
        }
        done += static_cast<size_t>(w);
    }
    ::close(fd);

    meta.on_l3 = true;
    meta.l3_path = path;
    if (used_odirect) ctx->kdn_stats.o_direct_writes++;
    ctx->kdn_stats.bytes_written_l3 += aligned_len;
    return true;
}

// Read LMKDN001 binary frame from L3 NVMe via 4096-byte O_DIRECT + IEEE-CRC32 check
bool read_l3_odirect_frame(
    qwen_asr_cuda_ctx_t* ctx,
    const KdnEntryMeta& meta,
    uint8_t* dst_fp8,
    float* dst_scales) {
    if (!meta.on_l3 || meta.l3_path.empty()) return false;
    struct stat st{};
    if (::stat(meta.l3_path.c_str(), &st) != 0 || st.st_size < static_cast<off_t>(kODirectAlign)) return false;
    const size_t aligned_len = align_up(static_cast<size_t>(st.st_size), kODirectAlign);

    int fd = ::open(meta.l3_path.c_str(), O_RDONLY | O_DIRECT);
    bool used_odirect = (fd >= 0);
    if (fd < 0) {
        fd = ::open(meta.l3_path.c_str(), O_RDONLY);
    }
    if (fd < 0) return false;

    uint8_t* stage = ctx->h_kdn_io_stage;
    size_t done = 0;
    while (done < aligned_len) {
        ssize_t r = ::read(fd, stage + done, aligned_len - done);
        if (r < 0) { ::close(fd); return false; }
        if (r == 0) break;
        done += static_cast<size_t>(r);
    }
    ::close(fd);

    if (done < kLmkdnPrefixBytes || std::memcmp(stage, "LMKDN001", 8) != 0) return false;
    uint32_t hdr_len = 0;
    uint64_t payload_len = 0;
    uint32_t stored_crc = 0;
    std::memcpy(&hdr_len, stage + 8, 4);
    std::memcpy(&payload_len, stage + 12, 8);
    std::memcpy(&stored_crc, stage + 20, 4);

    if (kLmkdnPrefixBytes + hdr_len + payload_len > done) return false;
    if (payload_len != meta.fp8_bytes + meta.scale_bytes) return false;

    const uint8_t* hdr_ptr = stage + kLmkdnPrefixBytes;
    const uint8_t* pay_ptr = hdr_ptr + hdr_len;
    uint32_t calc_crc = crc32_ieee_two(hdr_ptr, hdr_len, pay_ptr, payload_len);
    if (calc_crc != stored_crc) {
        std::fprintf(stderr, "[qwen_asr_cuda] LMKDN001 CRC32 mismatch on %s\n", meta.l3_path.c_str());
        return false;
    }

    std::memcpy(dst_fp8, pay_ptr, meta.fp8_bytes);
    std::memcpy(dst_scales, pay_ptr + meta.fp8_bytes, meta.scale_bytes);
    if (used_odirect) ctx->kdn_stats.o_direct_reads++;
    ctx->kdn_stats.bytes_read_l3 += done;
    return true;
}

int acquire_l2_slot(qwen_asr_cuda_ctx_t* ctx) {
    for (int i = 0; i < static_cast<int>(ctx->l2_slots.size()); ++i) {
        if (!ctx->l2_slots[i].in_use) return i;
    }
    // Evict LRU L2 slot -> spill to L3 if eligible!
    int victim = -1;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 0; i < static_cast<int>(ctx->l2_slots.size()); ++i) {
        auto it = ctx->kdn_index.find(ctx->l2_slots[i].key);
        uint64_t t = (it != ctx->kdn_index.end()) ? it->second.last_access_tick : 0;
        if (t < best_tick) {
            best_tick = t;
            victim = i;
        }
    }
    if (victim < 0) return -1;

    auto it = ctx->kdn_index.find(ctx->l2_slots[victim].key);
    if (it != ctx->kdn_index.end()) {
        auto& vmeta = it->second;
        bool eligible_l3 = (!vmeta.ctx_id.empty()) && (vmeta.num_tokens >= ctx->params.kdn_min_tokens_l3);
        if (!vmeta.on_l3 && eligible_l3) {
            if (write_l3_odirect_frame(ctx, vmeta, ctx->l2_slots[victim].h_pinned_fp8, ctx->l2_slots[victim].h_pinned_scales)) {
                ctx->kdn_stats.l2_spills_to_l3++;
            }
        }
        vmeta.l2_slot = -1;
    }
    ctx->l2_slots[victim].in_use = false;
    ctx->l2_slots[victim].key.clear();
    return victim;
}

int acquire_l1_slot(qwen_asr_cuda_ctx_t* ctx) {
    for (int i = 0; i < static_cast<int>(ctx->l1_slots.size()); ++i) {
        if (!ctx->l1_slots[i].in_use) return i;
    }
    // Find LRU unpinned slot first; fallback to LRU any slot only if all slots are pinned
    int victim = -1;
    uint64_t best_tick = UINT64_MAX;
    for (int pass = 0; pass < 2 && victim < 0; ++pass) {
        for (int i = 0; i < static_cast<int>(ctx->l1_slots.size()); ++i) {
            auto it = ctx->kdn_index.find(ctx->l1_slots[i].key);
            bool pinned = (it != ctx->kdn_index.end()) ? it->second.pinned : false;
            if (pass == 0 && pinned) continue;
            uint64_t t = (it != ctx->kdn_index.end()) ? it->second.last_access_tick : 0;
            if (t < best_tick) {
                best_tick = t;
                victim = i;
            }
        }
    }
    if (victim < 0) return -1;

    // Evict L1 victim -> L2 Pinned RAM
    auto it = ctx->kdn_index.find(ctx->l1_slots[victim].key);
    if (it != ctx->kdn_index.end()) {
        auto& vmeta = it->second;
        if (vmeta.l2_slot < 0 && !ctx->l2_slots.empty()) {
            int l2s = acquire_l2_slot(ctx);
            if (l2s >= 0) {
                cudaMemcpyAsync(ctx->l2_slots[l2s].h_pinned_fp8, ctx->l1_slots[victim].d_fp8,
                                vmeta.fp8_bytes, cudaMemcpyDeviceToHost, ctx->stream);
                cudaMemcpyAsync(ctx->l2_slots[l2s].h_pinned_scales, ctx->l1_slots[victim].d_scales,
                                vmeta.scale_bytes, cudaMemcpyDeviceToHost, ctx->stream);
                cudaStreamSynchronize(ctx->stream);
                ctx->l2_slots[l2s].in_use = true;
                ctx->l2_slots[l2s].key = vmeta.key;
                vmeta.l2_slot = l2s;
                ctx->kdn_stats.l1_evictions_to_l2++;
            }
        } else if (vmeta.l2_slot >= 0) {
            ctx->kdn_stats.l1_evictions_to_l2++;
        }
        vmeta.l1_slot = -1;
    }
    ctx->l1_slots[victim].in_use = false;
    ctx->l1_slots[victim].key.clear();
    return victim;
}

// Snapshot tokens [0 .. num_tokens - 1] from batch_slot=0 KV cache into 3-tier FP8 KDN
bool snapshot_kv_to_kdn(
    qwen_asr_cuda_ctx_t* ctx,
    const std::string& key,
    const std::string& ctx_id,
    qwen_asr_kdn_kind_t kind,
    int num_tokens,
    bool pin_in_l1,
    bool persist_l3) {
    if (num_tokens <= 0 || num_tokens > kMaxKdnTokens) return false;

    const int64_t total_elems = 28LL * 2LL * num_tokens * kDecKvDim;
    const size_t fp8_bytes = static_cast<size_t>(total_elems);
    const size_t scale_cnt = static_cast<size_t>((total_elems + kKdnBlockElems - 1) / kKdnBlockElems);
    const size_t scale_bytes = scale_cnt * sizeof(float);

    // Use d_stage_big for contiguous BF16 gather + cosine verification
    __nv_bfloat16* d_bf16_orig = reinterpret_cast<__nv_bfloat16*>(ctx->d_stage_big);
    __nv_bfloat16* d_bf16_unpacked = d_bf16_orig + align_up(static_cast<size_t>(total_elems), 256);

    launch_gather_kv_prefix_bf16(
        const_cast<const __nv_bfloat16* const*>(ctx->d_k_ptrs_dev),
        const_cast<const __nv_bfloat16* const*>(ctx->d_v_ptrs_dev),
        /*batch_slot=*/0, /*start_pos=*/0,
        num_tokens, ctx->params.max_seq_len, d_bf16_orig, ctx->stream);

    // If key already existed, clean old L1/L2 slots
    auto old_it = ctx->kdn_index.find(key);
    if (old_it != ctx->kdn_index.end()) {
        if (old_it->second.l1_slot >= 0) {
            ctx->l1_slots[old_it->second.l1_slot].in_use = false;
            ctx->l1_slots[old_it->second.l1_slot].key.clear();
        }
        if (old_it->second.l2_slot >= 0) {
            ctx->l2_slots[old_it->second.l2_slot].in_use = false;
            ctx->l2_slots[old_it->second.l2_slot].key.clear();
        }
    }

    int l1s = acquire_l1_slot(ctx);
    if (l1s < 0) return false;

    launch_kdn_pack_bf16_to_fp8_block64(
        d_bf16_orig, ctx->l1_slots[l1s].d_fp8, ctx->l1_slots[l1s].d_scales, total_elems, ctx->stream);

    // Compute exact FP8 Block-64 roundtrip cosine similarity on GPU
    launch_kdn_unpack_fp8_block64_to_bf16(
        ctx->l1_slots[l1s].d_fp8, ctx->l1_slots[l1s].d_scales, d_bf16_unpacked, total_elems, ctx->stream);
    cudaMemsetAsync(ctx->d_cos_stats, 0, 3 * sizeof(double), ctx->stream);
    cosine_accum_bf16_kernel<<<256, 256, 0, ctx->stream>>>(d_bf16_orig, d_bf16_unpacked, total_elems, ctx->d_cos_stats);
    cudaMemcpyAsync(ctx->h_pinned_cos_stats, ctx->d_cos_stats, 3 * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream);
    cudaStreamSynchronize(ctx->stream);

    double denom = std::sqrt(ctx->h_pinned_cos_stats[1]) * std::sqrt(ctx->h_pinned_cos_stats[2]);
    double cos_sim = (denom > 1e-12) ? (ctx->h_pinned_cos_stats[0] / denom) : 1.0;

    ctx->l1_slots[l1s].in_use = true;
    ctx->l1_slots[l1s].key = key;

    KdnEntryMeta meta;
    meta.key = key;
    meta.ctx_id = ctx_id;
    meta.kind = kind;
    meta.num_tokens = num_tokens;
    meta.fp8_bytes = fp8_bytes;
    meta.scale_bytes = scale_bytes;
    meta.l1_slot = l1s;
    meta.l2_slot = -1;
    meta.pinned = pin_in_l1;
    meta.last_access_tick = ++ctx->kdn_tick;
    meta.verified_cosine = cos_sim;

    bool eligible_l3 = (!ctx_id.empty()) && (num_tokens >= ctx->params.kdn_min_tokens_l3);
    if (persist_l3) {
        if (!eligible_l3) {
            ctx->kdn_stats.l3_bypasses++;
        } else {
            // Stage via L2 slot (or temporary pinned buffer) to write LMKDN001 to L3 O_DIRECT NVMe
            int l2s = acquire_l2_slot(ctx);
            if (l2s >= 0) {
                cudaMemcpyAsync(ctx->l2_slots[l2s].h_pinned_fp8, ctx->l1_slots[l1s].d_fp8,
                                fp8_bytes, cudaMemcpyDeviceToHost, ctx->stream);
                cudaMemcpyAsync(ctx->l2_slots[l2s].h_pinned_scales, ctx->l1_slots[l1s].d_scales,
                                scale_bytes, cudaMemcpyDeviceToHost, ctx->stream);
                cudaStreamSynchronize(ctx->stream);
                ctx->l2_slots[l2s].in_use = true;
                ctx->l2_slots[l2s].key = key;
                meta.l2_slot = l2s;
                write_l3_odirect_frame(ctx, meta, ctx->l2_slots[l2s].h_pinned_fp8, ctx->l2_slots[l2s].h_pinned_scales);
            }
        }
    } else if (!eligible_l3) {
        ctx->kdn_stats.l3_bypasses++;
    }

    ctx->kdn_index[key] = meta;
    ctx->kdn_stats.puts++;
    refresh_kdn_resident_counts(ctx);
    return true;
}

// Ensure KDN entry is promoted into L1 HBM; returns hit tier BEFORE promotion (1=L1, 2=L2, 3=L3, 0=miss)
int promote_kdn_to_l1(qwen_asr_cuda_ctx_t* ctx, const std::string& key, bool record_hit_stats, KdnEntryMeta** out_meta) {
    auto it = ctx->kdn_index.find(key);
    if (it == ctx->kdn_index.end()) {
        if (record_hit_stats) ctx->kdn_stats.misses++;
        return QWEN_ASR_TIER_NONE;
    }
    auto& meta = it->second;
    meta.last_access_tick = ++ctx->kdn_tick;

    if (meta.l1_slot >= 0) {
        if (record_hit_stats) ctx->kdn_stats.l1_hits++;
        if (out_meta) *out_meta = &meta;
        return QWEN_ASR_TIER_L1_HBM;
    }

    if (meta.l2_slot >= 0) {
        int l1s = acquire_l1_slot(ctx);
        if (l1s < 0) return QWEN_ASR_TIER_NONE;
        cudaMemcpyAsync(ctx->l1_slots[l1s].d_fp8, ctx->l2_slots[meta.l2_slot].h_pinned_fp8,
                        meta.fp8_bytes, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->l1_slots[l1s].d_scales, ctx->l2_slots[meta.l2_slot].h_pinned_scales,
                        meta.scale_bytes, cudaMemcpyHostToDevice, ctx->stream);
        ctx->l1_slots[l1s].in_use = true;
        ctx->l1_slots[l1s].key = key;
        meta.l1_slot = l1s;
        if (record_hit_stats) ctx->kdn_stats.l2_hits++;
        refresh_kdn_resident_counts(ctx);
        if (out_meta) *out_meta = &meta;
        return QWEN_ASR_TIER_L2_PINNED_RAM;
    }

    if (meta.on_l3) {
        int l2s = acquire_l2_slot(ctx);
        if (l2s < 0) return QWEN_ASR_TIER_NONE;
        if (!read_l3_odirect_frame(ctx, meta, ctx->l2_slots[l2s].h_pinned_fp8, ctx->l2_slots[l2s].h_pinned_scales)) {
            if (record_hit_stats) ctx->kdn_stats.misses++;
            return QWEN_ASR_TIER_NONE;
        }
        ctx->l2_slots[l2s].in_use = true;
        ctx->l2_slots[l2s].key = key;
        meta.l2_slot = l2s;

        int l1s = acquire_l1_slot(ctx);
        if (l1s < 0) return QWEN_ASR_TIER_NONE;
        cudaMemcpyAsync(ctx->l1_slots[l1s].d_fp8, ctx->l2_slots[l2s].h_pinned_fp8,
                        meta.fp8_bytes, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->l1_slots[l1s].d_scales, ctx->l2_slots[l2s].h_pinned_scales,
                        meta.scale_bytes, cudaMemcpyHostToDevice, ctx->stream);
        ctx->l1_slots[l1s].in_use = true;
        ctx->l1_slots[l1s].key = key;
        meta.l1_slot = l1s;
        if (record_hit_stats) ctx->kdn_stats.l3_hits++;
        refresh_kdn_resident_counts(ctx);
        if (out_meta) *out_meta = &meta;
        return QWEN_ASR_TIER_L3_NVME_ODIRECT;
    }

    if (record_hit_stats) ctx->kdn_stats.misses++;
    return QWEN_ASR_TIER_NONE;
}

// Run greedy decode loop (using 6-bucket CUDA Graph when enabled) for B items
void run_decode_loop(
    qwen_asr_cuda_ctx_t* ctx,
    int B,
    int max_new_tokens,
    std::vector<std::vector<int>>& gen_tokens_out,
    bool* used_graph_out) {
    gen_tokens_out.assign(B, {});
    std::vector<bool> finished(B, false);
    int num_done = 0;

    // Fetch first token emitted by prefill
    cudaMemcpyAsync(ctx->h_pinned_next_tok, ctx->d_next_tokens, B * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream);
    cudaStreamSynchronize(ctx->stream);
    for (int b = 0; b < B; ++b) {
        int tok = ctx->h_pinned_next_tok[b];
        gen_tokens_out[b].push_back(tok);
        if (tok == kImEndId || tok == kEndOfTextId) {
            finished[b] = true;
            ++num_done;
        }
    }

    // Select smallest captured CUDA Graph bucket >= B
    const GraphBucket* bucket = nullptr;
    if (ctx->params.use_cuda_graph) {
        for (const auto& gb : ctx->graphs) {
            if (gb.batch_size >= B && gb.exec != nullptr) {
                bucket = &gb;
                break;
            }
        }
        // Pad unused slots B .. bucket->batch_size - 1 with decode_pos = 0 so they stay safe
        if (bucket && bucket->batch_size > B) {
            for (int b = B; b < bucket->batch_size; ++b) ctx->h_pinned_pos[b] = 0;
            cudaMemcpyAsync(ctx->d_decode_pos + B, ctx->h_pinned_pos + B,
                            (bucket->batch_size - B) * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
        }
    }
    if (used_graph_out) *used_graph_out = (bucket != nullptr);

    for (int step = 1; step < max_new_tokens && num_done < B; ++step) {
        // Cooperative <1 ms P0/P2 preemption point (engines/CONTRACT.md)
        if (__atomic_load_n(&ctx->step_yield, __ATOMIC_ACQUIRE) != 0) {
            cudaStreamSynchronize(ctx->stream);
            ::sched_yield();
            break;
        }

        if (bucket) {
            cudaGraphLaunch(bucket->exec, ctx->stream);
        } else {
            enqueue_decode_step(ctx, B);
        }
        cudaMemcpyAsync(ctx->h_pinned_next_tok, ctx->d_next_tokens, B * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);

        for (int b = 0; b < B; ++b) {
            if (finished[b]) continue;
            int tok = ctx->h_pinned_next_tok[b];
            gen_tokens_out[b].push_back(tok);
            if (tok == kImEndId || tok == kEndOfTextId) {
                finished[b] = true;
                ++num_done;
            }
        }
    }
}

char* dup_cstr(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

} // namespace
} // namespace ominix::qwen_asr

extern "C" {

void qwen_asr_cuda_default_params(qwen_asr_cuda_params_t* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->hycore_path = "/mnt/arena/workspace/OminiX-ds4f-Cuda/engines/qwen_asr/build/qwen3_asr_sm120.hycore";
    out->vocab_path = "/mnt/arena/nvme/gaac-multimodal/models/Qwen3-ASR-1.7B/vocab.json";
    out->merges_path = "/mnt/arena/nvme/gaac-multimodal/models/Qwen3-ASR-1.7B/merges.txt";
    out->kdn_l3_dir = "/mnt/arena/nvme/gaac-multimodal/kdn-l3/asr";
    out->device_id = 0;
    out->max_batch_size = 8;
    out->max_seq_len = 2560;
    out->max_new_tokens = 128;
    out->use_cuda_graph = 1;
    out->use_fp8_gemm = 1;
    out->kdn_l1_max_slots = 4;
    out->kdn_l2_max_slots = 16;
    out->kdn_min_tokens_l3 = 128;
    out->warmup_on_init = 1;
}

qwen_asr_cuda_ctx_t* qwen_asr_cuda_load(const qwen_asr_cuda_params_t* in_params) {
    using namespace ominix::qwen_asr;
    qwen_asr_cuda_params_t p{};
    if (in_params) p = *in_params;
    else qwen_asr_cuda_default_params(&p);

    if (p.max_batch_size <= 0) p.max_batch_size = 8;
    if (p.max_batch_size > 16) p.max_batch_size = 16;
    if (p.max_seq_len < 512) p.max_seq_len = 2560;
    if (p.max_new_tokens <= 0) p.max_new_tokens = 128;
    if (p.kdn_l1_max_slots < 1) p.kdn_l1_max_slots = 4;
    if (p.kdn_l2_max_slots < 0) p.kdn_l2_max_slots = 16;
    if (p.kdn_min_tokens_l3 <= 0) p.kdn_min_tokens_l3 = 128;

    if (cudaSetDevice(p.device_id) != cudaSuccess) {
        std::fprintf(stderr, "[qwen_asr_cuda] cudaSetDevice(%d) failed\n", p.device_id);
        return nullptr;
    }

    auto* ctx = new qwen_asr_cuda_ctx();
    ctx->params = p;
    ctx->hycore_path_s = p.hycore_path ? p.hycore_path : "";
    ctx->vocab_path_s = p.vocab_path ? p.vocab_path : "";
    ctx->merges_path_s = p.merges_path ? p.merges_path : "";
    ctx->kdn_l3_dir_s = p.kdn_l3_dir ? p.kdn_l3_dir : "";
    ctx->params.hycore_path = ctx->hycore_path_s.c_str();
    ctx->params.vocab_path = ctx->vocab_path_s.c_str();
    ctx->params.merges_path = ctx->merges_path_s.c_str();
    ctx->params.kdn_l3_dir = ctx->kdn_l3_dir_s.c_str();
    ctx->alloc_batch = p.max_batch_size;

    if (!ctx->tokenizer.load(ctx->vocab_path_s, ctx->merges_path_s)) {
        std::fprintf(stderr, "[qwen_asr_cuda] Failed loading tokenizer (%s, %s)\n",
                     ctx->vocab_path_s.c_str(), ctx->merges_path_s.c_str());
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }

    // 1. mmap HYASR120 Runtime Core bundle
    ctx->hycore_fd = ::open(ctx->hycore_path_s.c_str(), O_RDONLY);
    if (ctx->hycore_fd < 0) {
        std::fprintf(stderr, "[qwen_asr_cuda] Failed opening hycore %s\n", ctx->hycore_path_s.c_str());
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }
    struct stat st{};
    ::fstat(ctx->hycore_fd, &st);
    ctx->hycore_bytes = static_cast<size_t>(st.st_size);
    ctx->hycore_mmap = ::mmap(nullptr, ctx->hycore_bytes, PROT_READ, MAP_PRIVATE, ctx->hycore_fd, 0);
    if (ctx->hycore_mmap == MAP_FAILED) {
        ctx->hycore_mmap = nullptr;
        std::fprintf(stderr, "[qwen_asr_cuda] mmap failed on %s\n", ctx->hycore_path_s.c_str());
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }
    ::madvise(ctx->hycore_mmap, ctx->hycore_bytes, MADV_SEQUENTIAL);

    const auto* hdr = static_cast<const HycoreHeader*>(ctx->hycore_mmap);
    if (std::memcmp(hdr->magic, "HYASR120", 8) != 0 || hdr->version != 1) {
        std::fprintf(stderr, "[qwen_asr_cuda] Invalid HYASR120 header magic/version\n");
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }

    const auto* toc = reinterpret_cast<const HycoreTocEntry*>(
        static_cast<const uint8_t*>(ctx->hycore_mmap) + sizeof(HycoreHeader));

    struct HostSlice { const uint8_t* ptr; size_t nbytes; };
    std::unordered_map<std::string, HostSlice> host_tensors;
    host_tensors.reserve(hdr->num_tensors);

    auto should_upload = [&](const std::string& name) -> bool {
        if (name.rfind("dec.l", 0) == 0) {
            if (p.use_fp8_gemm) {
                if (name.size() > 5 && name.substr(name.size() - 5) == ".bf16") return false;
            } else {
                if (name.size() > 4 && name.substr(name.size() - 4) == ".fp8") return false;
            }
        }
        return true;
    };

    size_t total_w_bytes = 0;
    for (uint32_t i = 0; i < hdr->num_tensors; ++i) {
        std::string tname(toc[i].name);
        uint64_t nb = (static_cast<uint64_t>(toc[i].nbytes_hi) << 32) | toc[i].nbytes_lo;
        host_tensors[tname] = {static_cast<const uint8_t*>(ctx->hycore_mmap) + toc[i].offset, static_cast<size_t>(nb)};
        if (should_upload(tname)) {
            total_w_bytes += align_up(static_cast<size_t>(nb), 256);
        }
    }

    cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    cublasLtCreate(&ctx->lt_handle);

    // 2. Upload active weights into a single contiguous HBM weight pool
    if (cudaMalloc(&ctx->d_weight_pool, total_w_bytes) != cudaSuccess) {
        std::fprintf(stderr, "[qwen_asr_cuda] cudaMalloc weight pool (%zu MiB) failed\n", total_w_bytes >> 20);
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }
    ctx->weight_vram_bytes = total_w_bytes;

    std::unordered_map<std::string, void*> dev_tensors;
    dev_tensors.reserve(hdr->num_tensors);
    size_t w_off = 0;
    for (uint32_t i = 0; i < hdr->num_tensors; ++i) {
        std::string tname(toc[i].name);
        if (!should_upload(tname)) continue;
        const auto& hs = host_tensors[tname];
        void* dst = ctx->d_weight_pool + w_off;
        cudaMemcpyAsync(dst, hs.ptr, hs.nbytes, cudaMemcpyHostToDevice, ctx->stream);
        dev_tensors[tname] = dst;
        w_off += align_up(hs.nbytes, 256);
    }

    bool missing_weight = false;
    auto get_t_req = [&](const std::string& n) -> void* {
        auto it = dev_tensors.find(n);
        if (it == dev_tensors.end() || it->second == nullptr) {
            std::fprintf(stderr, "[qwen_asr_cuda] FATAL missing uploaded weight tensor: %s\n", n.c_str());
            missing_weight = true;
            return nullptr;
        }
        return it->second;
    };
    auto get_t_opt = [&](const std::string& n) -> void* {
        auto it = dev_tensors.find(n);
        return (it != dev_tensors.end()) ? it->second : nullptr;
    };

    ctx->w_mel_filters = static_cast<const float*>(get_t_req("front.mel_filters"));
    ctx->w_hann = static_cast<const float*>(get_t_req("front.hann_window"));
    ctx->w_audio_pos_emb = static_cast<const __nv_bfloat16*>(get_t_req("audio.pos_emb"));
    ctx->w_conv1_w = static_cast<const __nv_bfloat16*>(get_t_req("audio.conv1.w"));
    ctx->w_conv1_b = static_cast<const float*>(get_t_req("audio.conv1.b"));
    ctx->w_conv2_w = static_cast<const __nv_bfloat16*>(get_t_req("audio.conv2.w"));
    ctx->w_conv2_b = static_cast<const float*>(get_t_req("audio.conv2.b"));
    ctx->w_conv3_w = static_cast<const __nv_bfloat16*>(get_t_req("audio.conv3.w"));
    ctx->w_conv3_b = static_cast<const float*>(get_t_req("audio.conv3.b"));
    ctx->w_conv_out_w = static_cast<const __nv_bfloat16*>(get_t_req("audio.conv_out.w"));

    for (int l = 0; l < kAudioLayers; ++l) {
        std::string pfx = "audio.l" + std::to_string(l) + ".";
        auto& al = ctx->w_audio_layers[l];
        al.ln1_w = static_cast<const float*>(get_t_req(pfx + "ln1.w"));
        al.ln1_b = static_cast<const float*>(get_t_req(pfx + "ln1.b"));
        al.qkv_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "qkv.w"));
        al.qkv_b = static_cast<const float*>(get_t_req(pfx + "qkv.b"));
        al.out_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "out.w"));
        al.out_b = static_cast<const float*>(get_t_req(pfx + "out.b"));
        al.ln2_w = static_cast<const float*>(get_t_req(pfx + "ln2.w"));
        al.ln2_b = static_cast<const float*>(get_t_req(pfx + "ln2.b"));
        al.fc1_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "fc1.w"));
        al.fc1_b = static_cast<const float*>(get_t_req(pfx + "fc1.b"));
        al.fc2_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "fc2.w"));
        al.fc2_b = static_cast<const float*>(get_t_req(pfx + "fc2.b"));
    }
    ctx->w_audio_ln_post_w = static_cast<const float*>(get_t_req("audio.ln_post.w"));
    ctx->w_audio_ln_post_b = static_cast<const float*>(get_t_req("audio.ln_post.b"));
    ctx->w_proj1_w = static_cast<const __nv_bfloat16*>(get_t_req("audio.proj1.w"));
    ctx->w_proj1_b = static_cast<const float*>(get_t_req("audio.proj1.b"));
    ctx->w_proj2_w = static_cast<const __nv_bfloat16*>(get_t_req("audio.proj2.w"));
    ctx->w_proj2_b = static_cast<const float*>(get_t_req("audio.proj2.b"));

    ctx->w_embed_tokens = static_cast<const __nv_bfloat16*>(get_t_req("dec.embed_tokens.w"));
    ctx->w_lm_head_fp8 = static_cast<const __nv_fp8_storage_t*>(get_t_req("dec.lm_head.fp8"));
    ctx->w_lm_head_scale_row = static_cast<const float*>(get_t_req("dec.lm_head.scale_row"));
    ctx->w_dec_norm = static_cast<const __nv_bfloat16*>(get_t_req("dec.norm.w"));

    for (int l = 0; l < kDecLayers; ++l) {
        std::string pfx = "dec.l" + std::to_string(l) + ".";
        auto& dl = ctx->w_dec_layers[l];
        dl.in_norm_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "in_norm.w"));
        dl.post_norm_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "post_norm.w"));
        dl.q_norm_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "q_norm.w"));
        dl.k_norm_w = static_cast<const __nv_bfloat16*>(get_t_req(pfx + "k_norm.w"));

        dl.qkv_bf16 = static_cast<const __nv_bfloat16*>(p.use_fp8_gemm ? get_t_opt(pfx + "qkv.bf16") : get_t_req(pfx + "qkv.bf16"));
        dl.qkv_fp8 = static_cast<const __nv_fp8_storage_t*>(p.use_fp8_gemm ? get_t_req(pfx + "qkv.fp8") : get_t_opt(pfx + "qkv.fp8"));
        dl.qkv_scale_row = static_cast<const float*>(get_t_req(pfx + "qkv.scale_row"));

        dl.o_bf16 = static_cast<const __nv_bfloat16*>(p.use_fp8_gemm ? get_t_opt(pfx + "o.bf16") : get_t_req(pfx + "o.bf16"));
        dl.o_fp8 = static_cast<const __nv_fp8_storage_t*>(p.use_fp8_gemm ? get_t_req(pfx + "o.fp8") : get_t_opt(pfx + "o.fp8"));
        dl.o_scale_row = static_cast<const float*>(get_t_req(pfx + "o.scale_row"));

        dl.gu_bf16 = static_cast<const __nv_bfloat16*>(p.use_fp8_gemm ? get_t_opt(pfx + "gu.bf16") : get_t_req(pfx + "gu.bf16"));
        dl.gu_fp8 = static_cast<const __nv_fp8_storage_t*>(p.use_fp8_gemm ? get_t_req(pfx + "gu.fp8") : get_t_opt(pfx + "gu.fp8"));
        dl.gu_scale_row = static_cast<const float*>(get_t_req(pfx + "gu.scale_row"));

        dl.down_bf16 = static_cast<const __nv_bfloat16*>(p.use_fp8_gemm ? get_t_opt(pfx + "down.bf16") : get_t_req(pfx + "down.bf16"));
        dl.down_fp8 = static_cast<const __nv_fp8_storage_t*>(p.use_fp8_gemm ? get_t_req(pfx + "down.fp8") : get_t_opt(pfx + "down.fp8"));
        dl.down_scale_row = static_cast<const float*>(get_t_req(pfx + "down.scale_row"));
    }
    if (missing_weight) {
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }

    // 3. Allocate Single Contiguous AOT Static Scratch Arena (0 runtime cudaMalloc!)
    const int B_max = std::max(ctx->alloc_batch, 16);
    const int S_max = ctx->params.max_seq_len;
    const size_t kv_layer_bytes = align_up(static_cast<size_t>(B_max) * S_max * kDecKvDim * 2, 256);

    // Compute big transient stage requirement: max(Audio CNN, Decoder Prefill, KDN BF16 roundtrip) + 512 MiB headroom
    const int max_tot_chunks = std::max(B_max * 32, 256);
    const size_t cnn_need =
        align_up(static_cast<size_t>(max_tot_chunks) * 13 * kDecHidden * 2, 256) +
        align_up(static_cast<size_t>(max_tot_chunks) * 480 * 64 * 50 * 2, 256) +
        align_up(static_cast<size_t>(max_tot_chunks) * 32 * 25 * 4320 * 2, 256) +
        align_up(static_cast<size_t>(max_tot_chunks) * 32 * 25 * 480 * 2, 256);

    const int max_prefill_tokens = std::max(S_max * 2, B_max * 768);
    const size_t prefill_need =
        align_up(static_cast<size_t>(max_prefill_tokens) * (kDecHidden * 5 + kDecQkvDim + kDecGuDim + kDecInter) * 2, 4096) +
        32ULL * 1024ULL * 1024ULL;

    const size_t kdn_bf16_need =
        align_up(2ULL * 28ULL * 2ULL * kMaxKdnTokens * kDecKvDim * 2ULL, 4096) + 16ULL * 1024ULL * 1024ULL;

    ctx->stage_big_bytes = std::max({cnn_need, prefill_need, kdn_bf16_need}) + (512ULL << 20);

    size_t arena_sz = 0;
    auto bump = [&](size_t nb) -> size_t {
        size_t o = arena_sz;
        arena_sz += align_up(nb, 256);
        return o;
    };

    size_t o_dft_cos = bump(201 * 400 * sizeof(float));
    size_t o_dft_sin = bump(201 * 400 * sizeof(float));
    size_t o_lt_ws = bump(kLtWorkspaceBytes);
    size_t o_w_unpack = bump(p.use_fp8_gemm ? (static_cast<size_t>(kDecGuDim) * kDecHidden * 2) : 256);
    size_t o_kv_start = arena_sz;
    for (int l = 0; l < kDecLayers * 2; ++l) bump(kv_layer_bytes);
    size_t o_k_ptrs = bump(kDecLayers * sizeof(void*));
    size_t o_v_ptrs = bump(kDecLayers * sizeof(void*));

    size_t o_pcm = bump(kMaxAudioSamples * sizeof(float));
    size_t o_mel_raw = bump(128 * kMaxMelFrames * sizeof(float));
    size_t o_max_sort = bump(16 * sizeof(uint32_t));
    size_t o_chunks = bump(static_cast<size_t>(max_tot_chunks) * 128 * 100 * 2);
    size_t o_src_chunk = bump(static_cast<size_t>(B_max) * kMaxAudioTokens * sizeof(int32_t));
    size_t o_src_fpos = bump(static_cast<size_t>(B_max) * kMaxAudioTokens * sizeof(int32_t));
    size_t o_cu_seq = bump(static_cast<size_t>(B_max * 64 + 64) * sizeof(int32_t));
    size_t o_stage_big = bump(ctx->stage_big_bytes);

    // Persistent Decode Buffers (sized for 16 so any bucket <= 16 fits)
    size_t o_dec_h = bump(16 * kDecHidden * 2);
    size_t o_dec_norm = bump(16 * kDecHidden * 2);
    size_t o_dec_qkv = bump(16 * kDecQkvDim * 2);
    size_t o_dec_q = bump(16 * kDecHidden * 2);
    size_t o_dec_attn = bump(16 * kDecHidden * 2);
    size_t o_dec_gu = bump(16 * kDecGuDim * 2);
    size_t o_dec_ffn = bump(16 * kDecInter * 2);
    size_t o_logits = bump(16ULL * kVocabSize * 2);
    size_t o_next_tok = bump(16 * sizeof(int32_t));
    size_t o_base_pos = bump(16 * sizeof(int32_t));
    size_t o_dec_pos = bump(16 * sizeof(int32_t));
    size_t o_valid_s = bump(16 * sizeof(int32_t));
    size_t o_tok_ids = bump(static_cast<size_t>(B_max) * S_max * sizeof(int32_t));
    size_t o_am_vals = bump(16 * 128 * sizeof(float));
    size_t o_am_idxs = bump(16 * 128 * sizeof(int32_t));
    size_t o_cos = bump(4 * sizeof(double));

    if (cudaMalloc(&ctx->d_arena, arena_sz) != cudaSuccess) {
        std::fprintf(stderr, "[qwen_asr_cuda] cudaMalloc static arena (%zu MiB) failed\n", arena_sz >> 20);
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }
    ctx->arena_vram_bytes = arena_sz;
    cudaMemsetAsync(ctx->d_arena, 0, arena_sz, ctx->stream);

    ctx->d_dft_cos = reinterpret_cast<float*>(ctx->d_arena + o_dft_cos);
    ctx->d_dft_sin = reinterpret_cast<float*>(ctx->d_arena + o_dft_sin);
    ctx->d_lt_ws = ctx->d_arena + o_lt_ws;
    ctx->d_w_unpack = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_w_unpack);

    __nv_bfloat16* h_k_ptrs[kDecLayers];
    __nv_bfloat16* h_v_ptrs[kDecLayers];
    for (int l = 0; l < kDecLayers; ++l) {
        ctx->d_k_cache[l] = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_kv_start + (2 * l) * kv_layer_bytes);
        ctx->d_v_cache[l] = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_kv_start + (2 * l + 1) * kv_layer_bytes);
        h_k_ptrs[l] = ctx->d_k_cache[l];
        h_v_ptrs[l] = ctx->d_v_cache[l];
    }
    ctx->d_k_ptrs_dev = reinterpret_cast<__nv_bfloat16**>(ctx->d_arena + o_k_ptrs);
    ctx->d_v_ptrs_dev = reinterpret_cast<__nv_bfloat16**>(ctx->d_arena + o_v_ptrs);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(ctx->d_k_ptrs_dev, h_k_ptrs, sizeof(h_k_ptrs), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_v_ptrs_dev, h_v_ptrs, sizeof(h_v_ptrs), cudaMemcpyHostToDevice);

    ctx->d_pcm = reinterpret_cast<float*>(ctx->d_arena + o_pcm);
    ctx->d_mel_raw = reinterpret_cast<float*>(ctx->d_arena + o_mel_raw);
    ctx->d_max_sortable = reinterpret_cast<uint32_t*>(ctx->d_arena + o_max_sort);
    ctx->d_chunks = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_chunks);
    ctx->d_src_chunk = reinterpret_cast<int32_t*>(ctx->d_arena + o_src_chunk);
    ctx->d_src_fpos = reinterpret_cast<int32_t*>(ctx->d_arena + o_src_fpos);
    ctx->d_cu_seqlens = reinterpret_cast<int32_t*>(ctx->d_arena + o_cu_seq);
    ctx->d_stage_big = ctx->d_arena + o_stage_big;

    ctx->d_dec_h = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_dec_h);
    ctx->d_dec_norm = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_dec_norm);
    ctx->d_dec_qkv = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_dec_qkv);
    ctx->d_dec_q = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_dec_q);
    ctx->d_dec_attn = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_dec_attn);
    ctx->d_dec_gu = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_dec_gu);
    ctx->d_dec_ffn = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_dec_ffn);
    ctx->d_logits = reinterpret_cast<__nv_bfloat16*>(ctx->d_arena + o_logits);
    ctx->d_next_tokens = reinterpret_cast<int32_t*>(ctx->d_arena + o_next_tok);
    ctx->d_base_pos = reinterpret_cast<int32_t*>(ctx->d_arena + o_base_pos);
    ctx->d_decode_pos = reinterpret_cast<int32_t*>(ctx->d_arena + o_dec_pos);
    ctx->d_valid_s = reinterpret_cast<int32_t*>(ctx->d_arena + o_valid_s);
    ctx->d_token_ids = reinterpret_cast<int32_t*>(ctx->d_arena + o_tok_ids);
    ctx->d_argmax_vals = reinterpret_cast<float*>(ctx->d_arena + o_am_vals);
    ctx->d_argmax_idxs = reinterpret_cast<int32_t*>(ctx->d_arena + o_am_idxs);
    ctx->d_cos_stats = reinterpret_cast<double*>(ctx->d_arena + o_cos);

    launch_init_dft_tables(ctx->d_dft_cos, ctx->d_dft_sin, ctx->stream);

    // 4. Pre-allocate 3-Tier FP8 KDN Pools (L1 HBM + L2 Pinned RAM + 4K O_DIRECT Stage)
    const size_t max_kdn_elems = 28ULL * 2ULL * kMaxKdnTokens * kDecKvDim;
    ctx->kdn_slot_fp8_cap = align_up(max_kdn_elems, 256);
    ctx->kdn_slot_scale_cap = align_up(((max_kdn_elems + kKdnBlockElems - 1) / kKdnBlockElems) * sizeof(float), 256);
    ctx->kdn_slot_stride = align_up(ctx->kdn_slot_fp8_cap + ctx->kdn_slot_scale_cap, kODirectAlign);

    ctx->kdn_l1_vram_bytes = static_cast<size_t>(p.kdn_l1_max_slots) * ctx->kdn_slot_stride;
    if (cudaMalloc(&ctx->d_kdn_l1_pool, ctx->kdn_l1_vram_bytes) != cudaSuccess) {
        std::fprintf(stderr, "[qwen_asr_cuda] cudaMalloc KDN L1 pool failed\n");
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }
    ctx->l1_slots.resize(p.kdn_l1_max_slots);
    for (int i = 0; i < p.kdn_l1_max_slots; ++i) {
        uint8_t* base = ctx->d_kdn_l1_pool + static_cast<size_t>(i) * ctx->kdn_slot_stride;
        ctx->l1_slots[i].d_fp8 = reinterpret_cast<__nv_fp8_storage_t*>(base);
        ctx->l1_slots[i].d_scales = reinterpret_cast<float*>(base + ctx->kdn_slot_fp8_cap);
    }

    if (p.kdn_l2_max_slots > 0) {
        ctx->kdn_l2_host_bytes = static_cast<size_t>(p.kdn_l2_max_slots) * ctx->kdn_slot_stride;
        if (cudaHostAlloc(&ctx->h_kdn_l2_pool, ctx->kdn_l2_host_bytes, cudaHostAllocPortable) != cudaSuccess) {
            std::fprintf(stderr, "[qwen_asr_cuda] cudaHostAlloc KDN L2 pool failed\n");
            qwen_asr_cuda_free(ctx);
            return nullptr;
        }
        ctx->l2_slots.resize(p.kdn_l2_max_slots);
        for (int i = 0; i < p.kdn_l2_max_slots; ++i) {
            uint8_t* base = ctx->h_kdn_l2_pool + static_cast<size_t>(i) * ctx->kdn_slot_stride;
            ctx->l2_slots[i].h_pinned_fp8 = base;
            ctx->l2_slots[i].h_pinned_scales = reinterpret_cast<float*>(base + ctx->kdn_slot_fp8_cap);
        }
    }

    void* aligned_io = nullptr;
    if (::posix_memalign(&aligned_io, kODirectAlign, ctx->kdn_slot_stride + 2 * kODirectAlign) != 0) {
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }
    ctx->h_kdn_io_stage = static_cast<uint8_t*>(aligned_io);
    if (!ctx->kdn_l3_dir_s.empty()) mkdir_p(ctx->kdn_l3_dir_s);

    // Pinned host control buffers
    cudaHostAlloc(&ctx->h_pinned_next_tok, 16 * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&ctx->h_pinned_pos, 16 * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&ctx->h_pinned_valid_s, 16 * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&ctx->h_pinned_token_ids, static_cast<size_t>(B_max) * S_max * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&ctx->h_pinned_audio_idx, static_cast<size_t>(4 * B_max * kMaxAudioTokens) * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&ctx->h_pinned_cos_stats, 4 * sizeof(double), cudaHostAllocPortable);

    cudaStreamSynchronize(ctx->stream);

    // Release mmap pages back to page cache now that weights are resident in HBM
    ::madvise(ctx->hycore_mmap, ctx->hycore_bytes, MADV_DONTNEED);

    // 5. Eager Warmup + Capture 6-Bucket CUDA Graphs (ThreadLocal mode + safe eager fallback)
    for (int b = 0; b < 16; ++b) {
        cudaMemcpyAsync(ctx->d_dec_h + static_cast<size_t>(b) * kDecHidden,
                        ctx->w_embed_tokens, kDecHidden * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, ctx->stream);
    }
    cudaMemsetAsync(ctx->d_decode_pos, 0, 16 * sizeof(int32_t), ctx->stream);
    cudaStreamSynchronize(ctx->stream);

    // Pre-warm decode kernels eagerly once before stream capture so SM120 cubins are loaded outside capture!
    enqueue_decode_step(ctx, 1);
    cudaError_t warm_err = cudaStreamSynchronize(ctx->stream);
    if (warm_err != cudaSuccess) {
        std::fprintf(stderr, "[qwen_asr_cuda] FATAL eager decode warmup failed: %s\n", cudaGetErrorString(warm_err));
        qwen_asr_cuda_free(ctx);
        return nullptr;
    }

    if (p.use_cuda_graph) {
        const int cap_B = ctx->alloc_batch;
        std::vector<int> bucket_candidates;
        if (cap_B >= 16) bucket_candidates = {1, 2, 4, 8, 12, 16};
        else if (cap_B >= 8) bucket_candidates = {1, 2, 3, 4, 6, 8};
        else {
            for (int b : {1, 2, 3, 4, 6, 8}) {
                if (b <= cap_B) bucket_candidates.push_back(b);
            }
            if (bucket_candidates.empty() || bucket_candidates.back() != cap_B) bucket_candidates.push_back(cap_B);
        }

        for (int bg : bucket_candidates) {
            cudaMemsetAsync(ctx->d_decode_pos, 0, 16 * sizeof(int32_t), ctx->stream);
            enqueue_decode_step(ctx, bg);
            cudaMemsetAsync(ctx->d_decode_pos, 0, 16 * sizeof(int32_t), ctx->stream);
            if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
                std::fprintf(stderr, "[qwen_asr_cuda] WARN pre-capture eager bg=%d failed, disabling CUDA Graph\n", bg);
                cudaGetLastError();
                ctx->params.use_cuda_graph = 0;
                break;
            }

            GraphBucket gb{};
            gb.batch_size = bg;
            cudaError_t e1 = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal);
            if (e1 == cudaSuccess) {
                enqueue_decode_step(ctx, bg);
                cudaError_t e2 = cudaStreamEndCapture(ctx->stream, &gb.graph);
                if (e2 == cudaSuccess && gb.graph) {
                    cudaError_t e3 = cudaGraphInstantiate(&gb.exec, gb.graph, 0);
                    if (e3 != cudaSuccess) {
                        std::fprintf(stderr, "[qwen_asr_cuda] WARN cudaGraphInstantiate(bg=%d) failed: %s\n",
                                     bg, cudaGetErrorString(e3));
                        cudaGetLastError();
                        gb.exec = nullptr;
                    }
                } else {
                    std::fprintf(stderr, "[qwen_asr_cuda] WARN cudaStreamEndCapture(bg=%d) failed: %s\n",
                                 bg, cudaGetErrorString(e2));
                    cudaGetLastError();
                }
            } else {
                std::fprintf(stderr, "[qwen_asr_cuda] WARN cudaStreamBeginCapture(bg=%d) failed: %s\n",
                             bg, cudaGetErrorString(e1));
                cudaGetLastError();
            }

            if (gb.exec) {
                bool ok = true;
                if (p.warmup_on_init) {
                    cudaError_t el = cudaGraphLaunch(gb.exec, ctx->stream);
                    cudaError_t es = cudaStreamSynchronize(ctx->stream);
                    if (el != cudaSuccess || es != cudaSuccess) {
                        std::fprintf(stderr, "[qwen_asr_cuda] WARN cudaGraphLaunch(bg=%d) failed (%s / %s), falling back to eager\n",
                                     bg, cudaGetErrorString(el), cudaGetErrorString(es));
                        cudaGetLastError();
                        cudaGraphExecDestroy(gb.exec);
                        if (gb.graph) cudaGraphDestroy(gb.graph);
                        gb.exec = nullptr;
                        gb.graph = nullptr;
                        ok = false;
                    }
                }
                if (ok) ctx->graphs.push_back(gb);
            } else if (gb.graph) {
                cudaGraphDestroy(gb.graph);
            }
        }
        cudaMemsetAsync(ctx->d_decode_pos, 0, 16 * sizeof(int32_t), ctx->stream);
        cudaStreamSynchronize(ctx->stream);
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        ctx->peak_vram_bytes = ctx->weight_vram_bytes + ctx->arena_vram_bytes + ctx->kdn_l1_vram_bytes;
    }
    return ctx;
}

void qwen_asr_cuda_free(qwen_asr_cuda_ctx_t* ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    for (auto& gb : ctx->graphs) {
        if (gb.exec) cudaGraphExecDestroy(gb.exec);
        if (gb.graph) cudaGraphDestroy(gb.graph);
    }
    ctx->graphs.clear();

    if (ctx->h_pinned_next_tok) cudaFreeHost(ctx->h_pinned_next_tok);
    if (ctx->h_pinned_pos) cudaFreeHost(ctx->h_pinned_pos);
    if (ctx->h_pinned_valid_s) cudaFreeHost(ctx->h_pinned_valid_s);
    if (ctx->h_pinned_token_ids) cudaFreeHost(ctx->h_pinned_token_ids);
    if (ctx->h_pinned_audio_idx) cudaFreeHost(ctx->h_pinned_audio_idx);
    if (ctx->h_pinned_cos_stats) cudaFreeHost(ctx->h_pinned_cos_stats);
    if (ctx->h_kdn_l2_pool) cudaFreeHost(ctx->h_kdn_l2_pool);
    if (ctx->h_kdn_io_stage) std::free(ctx->h_kdn_io_stage);

    if (ctx->d_kdn_l1_pool) cudaFree(ctx->d_kdn_l1_pool);
    if (ctx->d_arena) cudaFree(ctx->d_arena);
    if (ctx->d_weight_pool) cudaFree(ctx->d_weight_pool);

    if (ctx->lt_handle) cublasLtDestroy(ctx->lt_handle);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);

    if (ctx->hycore_mmap) ::munmap(ctx->hycore_mmap, ctx->hycore_bytes);
    if (ctx->hycore_fd >= 0) ::close(ctx->hycore_fd);
    delete ctx;
}

volatile int32_t* qwen_asr_cuda_step_yield_ptr(qwen_asr_cuda_ctx_t* ctx) {
    return ctx ? &ctx->step_yield : nullptr;
}

int qwen_asr_cuda_transcribe_pcm(
    qwen_asr_cuda_ctx_t* ctx,
    const float*         samples_16k,
    size_t               num_samples,
    const char*          system_prompt,
    int                  use_unpinned_l1,
    char**               text_out) {
    using namespace ominix::qwen_asr;
    if (!ctx || !samples_16k || num_samples == 0 || !text_out) return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);
    __atomic_store_n(&ctx->step_yield, 0, __ATOMIC_RELEASE);

    auto t_start = std::chrono::steady_clock::now();
    qwen_asr_cuda_timing_t tim{};
    tim.arena_vram_bytes = ctx->arena_vram_bytes;
    tim.peak_vram_bytes = ctx->peak_vram_bytes;

    // 1. Optional unpinned L1 lookup if requested
    int prefix_restored = 0;
    std::vector<int32_t> prefix_ids = build_system_prefix_tokens(ctx, system_prompt);
    std::string eph_key;
    if (use_unpinned_l1 && system_prompt && system_prompt[0] != '\0') {
        auto t_k0 = std::chrono::steady_clock::now();
        eph_key = "stateless_l1:" + std::string(system_prompt);
        auto it = ctx->kdn_index.find(eph_key);
        if (it != ctx->kdn_index.end() && it->second.l1_slot >= 0) {
            auto& meta = it->second;
            meta.last_access_tick = ++ctx->kdn_tick;
            ctx->kdn_stats.l1_hits++;
            const int64_t total_elems = 28LL * 2LL * meta.num_tokens * kDecKvDim;
            __nv_bfloat16* d_bf16 = reinterpret_cast<__nv_bfloat16*>(ctx->d_stage_big);
            launch_kdn_unpack_fp8_block64_to_bf16(
                ctx->l1_slots[meta.l1_slot].d_fp8, ctx->l1_slots[meta.l1_slot].d_scales,
                d_bf16, total_elems, ctx->stream);
            launch_scatter_kv_prefix_bf16(
                d_bf16, const_cast<__nv_bfloat16* const*>(ctx->d_k_ptrs_dev),
                const_cast<__nv_bfloat16* const*>(ctx->d_v_ptrs_dev),
                0, 0, meta.num_tokens, ctx->params.max_seq_len, ctx->stream);
            cudaStreamSynchronize(ctx->stream);
            prefix_restored = meta.num_tokens;
            tim.kdn_hit_tier = QWEN_ASR_TIER_L1_HBM;
        } else {
            ctx->kdn_stats.misses++;
            tim.kdn_hit_tier = QWEN_ASR_TIER_NONE;
        }
        tim.kdn_lookup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_k0).count();
    } else {
        // Isolated stateless utterance without ctx_id bypasses L3 SSD
        ctx->kdn_stats.l3_bypasses++;
        tim.kdn_hit_tier = QWEN_ASR_TIER_NONE;
    }

    // 2. Audio Frontend + 24L AudioEncoder -> place projected audio embeddings at end of d_stage_big safe zone
    // Actually let's place d_prefill_h at start of d_stage_big! Wait: run_audio_encoder_batch uses d_stage_big after d_audio_embeds_out,
    // so if d_audio_embeds_out is at the start of d_stage_big, it remains untouched at the start of d_stage_big!
    __nv_bfloat16* d_audio_tmp = reinterpret_cast<__nv_bfloat16*>(ctx->d_stage_big);
    std::vector<int> mel_f, aud_t;
    const float* p_list[1] = {samples_16k};
    size_t n_list[1] = {num_samples};
    run_audio_encoder_batch(ctx, p_list, n_list, 1, d_audio_tmp, mel_f, aud_t, &tim.mel_ms, &tim.encoder_ms);
    const int T_aud = aud_t[0];
    tim.mel_frames = mel_f[0];
    tim.audio_tokens = T_aud;
    tim.prefix_tokens = static_cast<int>(prefix_ids.size());

    // 3. Assemble Prefill embeddings [1, S, 2048] cleanly after d_audio_tmp
    auto t_pf0 = std::chrono::steady_clock::now();
    const int32_t suffix_ids[6] = {kAudioEndId, kImEndId, 198, kImStartId, 77091, 198};
    int32_t base_pos = 0;
    int S = 0;

    __nv_bfloat16* d_prefill_h = d_audio_tmp + align_up(static_cast<size_t>(T_aud) * kDecHidden, 256);

    if (prefix_restored > 0) {
        base_pos = prefix_restored;
        S = T_aud + 6;
        cudaMemcpyAsync(d_prefill_h, d_audio_tmp, static_cast<size_t>(T_aud) * kDecHidden * 2,
                        cudaMemcpyDeviceToDevice, ctx->stream);
        std::memcpy(ctx->h_pinned_token_ids, suffix_ids, 6 * sizeof(int32_t));
        cudaMemcpyAsync(ctx->d_token_ids, ctx->h_pinned_token_ids, 6 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream);
        launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids,
                                 d_prefill_h + static_cast<size_t>(T_aud) * kDecHidden, 6, kDecHidden, ctx->stream);
    } else {
        const int P = static_cast<int>(prefix_ids.size());
        base_pos = 0;
        S = P + T_aud + 6;
        std::memcpy(ctx->h_pinned_token_ids, prefix_ids.data(), P * sizeof(int32_t));
        std::memcpy(ctx->h_pinned_token_ids + P, suffix_ids, 6 * sizeof(int32_t));
        cudaMemcpyAsync(ctx->d_token_ids, ctx->h_pinned_token_ids, (P + 6) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream);
        launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids, d_prefill_h, P, kDecHidden, ctx->stream);
        cudaMemcpyAsync(d_prefill_h + static_cast<size_t>(P) * kDecHidden, d_audio_tmp,
                        static_cast<size_t>(T_aud) * kDecHidden * 2, cudaMemcpyDeviceToDevice, ctx->stream);
        launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids + P,
                                 d_prefill_h + static_cast<size_t>(P + T_aud) * kDecHidden, 6, kDecHidden, ctx->stream);
    }

    run_decoder_prefill(ctx, d_prefill_h, 1, S, &base_pos, nullptr, /*emit_first_token=*/true);
    cudaStreamSynchronize(ctx->stream);
    tim.prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pf0).count();

    // If unpinned L1 cache missed on a non-empty system prompt, populate unpinned L1 (no L3 write!)
    if (use_unpinned_l1 && prefix_restored == 0 && !eph_key.empty() && static_cast<int>(prefix_ids.size()) <= kMaxKdnTokens) {
        snapshot_kv_to_kdn(ctx, eph_key, /*ctx_id=*/"", QWEN_ASR_KDN_CAUSAL_PAGED_KV,
                           static_cast<int>(prefix_ids.size()), /*pin_in_l1=*/false, /*persist_l3=*/false);
    }

    // 4. 6-Bucket CUDA Graph Decode
    auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<std::vector<int>> gen_toks;
    bool used_g = false;
    run_decode_loop(ctx, 1, ctx->params.max_new_tokens, gen_toks, &used_g);
    tim.decode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_dec0).count();
    tim.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    tim.gen_tokens = static_cast<int>(gen_toks[0].size());
    tim.used_cuda_graph = used_g ? 1 : 0;
    ctx->last_timing = tim;

    std::string clean = ctx->tokenizer.decode(gen_toks[0], /*strip_asr_prefix=*/true);
    *text_out = dup_cstr(clean);
    return 0;
}

int qwen_asr_cuda_transcribe_wav(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          wav_path,
    const char*          system_prompt,
    int                  use_unpinned_l1,
    char**               text_out) {
    if (!ctx || !wav_path || !text_out) return -1;
    std::vector<float> pcm;
    if (!ominix::qwen_asr::load_wav_16k_mono(std::string(wav_path), pcm) || pcm.empty()) {
        std::fprintf(stderr, "[qwen_asr_cuda] Failed loading WAV: %s\n", wav_path);
        return -2;
    }
    return qwen_asr_cuda_transcribe_pcm(ctx, pcm.data(), pcm.size(), system_prompt, use_unpinned_l1, text_out);
}

int qwen_asr_cuda_transcribe_batch_pcm(
    qwen_asr_cuda_ctx_t* ctx,
    const float* const*  samples_list,
    const size_t*        num_samples_list,
    int                  batch_size,
    char**               texts_out) {
    using namespace ominix::qwen_asr;
    if (!ctx || !samples_list || !num_samples_list || batch_size <= 0 || batch_size > ctx->alloc_batch || !texts_out) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);
    __atomic_store_n(&ctx->step_yield, 0, __ATOMIC_RELEASE);

    auto t_start = std::chrono::steady_clock::now();
    qwen_asr_cuda_timing_t tim{};
    tim.arena_vram_bytes = ctx->arena_vram_bytes;
    tim.peak_vram_bytes = ctx->peak_vram_bytes;

    __nv_bfloat16* d_audio_all = reinterpret_cast<__nv_bfloat16*>(ctx->d_stage_big);
    std::vector<int> mel_f, aud_t;
    run_audio_encoder_batch(ctx, samples_list, num_samples_list, batch_size, d_audio_all, mel_f, aud_t,
                            &tim.mel_ms, &tim.encoder_ms);

    int total_aud = 0;
    int max_s = 0;
    std::vector<int32_t> h_base(batch_size, 0);
    std::vector<int32_t> h_valid(batch_size, 0);
    for (int b = 0; b < batch_size; ++b) {
        total_aud += aud_t[b];
        int sb = 9 + aud_t[b] + 6;
        h_valid[b] = sb;
        if (sb > max_s) max_s = sb;
    }
    tim.mel_frames = mel_f[0];
    tim.audio_tokens = aud_t[0];
    tim.prefix_tokens = 9;

    auto t_pf0 = std::chrono::steady_clock::now();
    const int32_t pfx9[9] = {kImStartId, 8948, 198, kImEndId, 198, kImStartId, 872, 198, kAudioStartId};
    const int32_t sfx6[6] = {kAudioEndId, kImEndId, 198, kImStartId, 77091, 198};
    std::memcpy(ctx->h_pinned_token_ids, pfx9, 9 * sizeof(int32_t));
    std::memcpy(ctx->h_pinned_token_ids + 9, sfx6, 6 * sizeof(int32_t));
    cudaMemcpyAsync(ctx->d_token_ids, ctx->h_pinned_token_ids, 15 * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);

    __nv_bfloat16* d_pfx_emb = d_audio_all + align_up(static_cast<size_t>(total_aud) * kDecHidden, 256);
    __nv_bfloat16* d_sfx_emb = d_pfx_emb + 9 * kDecHidden;
    __nv_bfloat16* d_prefill_h = d_sfx_emb + align_up(6 * kDecHidden, 256);

    launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids, d_pfx_emb, 15, kDecHidden, ctx->stream);
    cudaMemsetAsync(d_prefill_h, 0, static_cast<size_t>(batch_size) * max_s * kDecHidden * 2, ctx->stream);

    int aud_off = 0;
    for (int b = 0; b < batch_size; ++b) {
        __nv_bfloat16* dst_b = d_prefill_h + static_cast<size_t>(b) * max_s * kDecHidden;
        cudaMemcpyAsync(dst_b, d_pfx_emb, 9 * kDecHidden * 2, cudaMemcpyDeviceToDevice, ctx->stream);
        cudaMemcpyAsync(dst_b + 9 * kDecHidden, d_audio_all + static_cast<size_t>(aud_off) * kDecHidden,
                        static_cast<size_t>(aud_t[b]) * kDecHidden * 2, cudaMemcpyDeviceToDevice, ctx->stream);
        cudaMemcpyAsync(dst_b + (9 + aud_t[b]) * kDecHidden, d_sfx_emb,
                        6 * kDecHidden * 2, cudaMemcpyDeviceToDevice, ctx->stream);
        aud_off += aud_t[b];
    }

    run_decoder_prefill(ctx, d_prefill_h, batch_size, max_s, h_base.data(), h_valid.data(), /*emit_first_token=*/true);
    cudaStreamSynchronize(ctx->stream);
    tim.prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pf0).count();

    auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<std::vector<int>> gen_toks;
    bool used_g = false;
    run_decode_loop(ctx, batch_size, ctx->params.max_new_tokens, gen_toks, &used_g);
    tim.decode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_dec0).count();
    tim.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();

    int tot_gen = 0;
    for (int b = 0; b < batch_size; ++b) {
        tot_gen += static_cast<int>(gen_toks[b].size());
        texts_out[b] = dup_cstr(ctx->tokenizer.decode(gen_toks[b], true));
    }
    tim.gen_tokens = tot_gen;
    tim.used_cuda_graph = used_g ? 1 : 0;
    ctx->last_timing = tim;
    return 0;
}

int qwen_asr_cuda_transcribe_batch_wav(
    qwen_asr_cuda_ctx_t* ctx,
    const char* const*   wav_paths,
    int                  batch_size,
    char**               texts_out) {
    if (!ctx || !wav_paths || batch_size <= 0 || !texts_out) return -1;
    std::vector<std::vector<float>> pcms(batch_size);
    std::vector<const float*> ptrs(batch_size);
    std::vector<size_t> lens(batch_size);
    for (int b = 0; b < batch_size; ++b) {
        if (!ominix::qwen_asr::load_wav_16k_mono(std::string(wav_paths[b]), pcms[b]) || pcms[b].empty()) {
            return -2;
        }
        ptrs[b] = pcms[b].data();
        lens[b] = pcms[b].size();
    }
    return qwen_asr_cuda_transcribe_batch_pcm(ctx, ptrs.data(), lens.data(), batch_size, texts_out);
}

int qwen_asr_kdn_put_hotword_prefix(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    const char*          ctx_id,
    const char*          hotword_glossary,
    int                  pin_in_l1,
    int                  persist_l3,
    int*                 prefix_tokens_out) {
    using namespace ominix::qwen_asr;
    if (!ctx || !key || key[0] == '\0') return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);

    auto prefix_ids = build_system_prefix_tokens(ctx, hotword_glossary);
    const int P = static_cast<int>(prefix_ids.size());
    if (prefix_tokens_out) *prefix_tokens_out = P;

    // Prefill prefix tokens [1, P, 2048] into slot 0 KV cache
    std::memcpy(ctx->h_pinned_token_ids, prefix_ids.data(), P * sizeof(int32_t));
    cudaMemcpyAsync(ctx->d_token_ids, ctx->h_pinned_token_ids, P * sizeof(int32_t),
                    cudaMemcpyHostToDevice, ctx->stream);

    __nv_bfloat16* d_prefill_h = reinterpret_cast<__nv_bfloat16*>(ctx->d_stage_big);
    launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids, d_prefill_h, P, kDecHidden, ctx->stream);

    int32_t base_pos = 0;
    run_decoder_prefill(ctx, d_prefill_h, 1, P, &base_pos, nullptr, /*emit_first_token=*/false);

    std::string cid = ctx_id ? ctx_id : "";
    if (!snapshot_kv_to_kdn(ctx, std::string(key), cid, QWEN_ASR_KDN_CAUSAL_PAGED_KV,
                            P, pin_in_l1 != 0, persist_l3 != 0)) {
        return -2;
    }
    return 0;
}

int qwen_asr_kdn_pin(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    int                  pinned) {
    using namespace ominix::qwen_asr;
    if (!ctx || !key) return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);

    auto it = ctx->kdn_index.find(std::string(key));
    if (it == ctx->kdn_index.end()) return -2;
    it->second.pinned = (pinned != 0);
    if (pinned != 0 && it->second.l1_slot < 0) {
        promote_kdn_to_l1(ctx, std::string(key), /*record_hit_stats=*/false, nullptr);
        cudaStreamSynchronize(ctx->stream);
    }
    return 0;
}

int qwen_asr_kdn_hint_prefetch(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key) {
    using namespace ominix::qwen_asr;
    if (!ctx || !key) return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);

    ctx->kdn_stats.prefetches++;
    int tier = promote_kdn_to_l1(ctx, std::string(key), /*record_hit_stats=*/false, nullptr);
    cudaStreamSynchronize(ctx->stream);
    return (tier == QWEN_ASR_TIER_NONE) ? -2 : 0;
}

int qwen_asr_kdn_demote(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    int                  target_tier) {
    using namespace ominix::qwen_asr;
    if (!ctx || !key || (target_tier != 2 && target_tier != 3)) return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);

    auto it = ctx->kdn_index.find(std::string(key));
    if (it == ctx->kdn_index.end()) return -2;
    auto& meta = it->second;
    meta.pinned = false;

    // Ensure L2 copy exists first if currently in L1
    if (meta.l1_slot >= 0) {
        if (meta.l2_slot < 0 && !ctx->l2_slots.empty()) {
            int l2s = acquire_l2_slot(ctx);
            if (l2s >= 0) {
                cudaMemcpyAsync(ctx->l2_slots[l2s].h_pinned_fp8, ctx->l1_slots[meta.l1_slot].d_fp8,
                                meta.fp8_bytes, cudaMemcpyDeviceToHost, ctx->stream);
                cudaMemcpyAsync(ctx->l2_slots[l2s].h_pinned_scales, ctx->l1_slots[meta.l1_slot].d_scales,
                                meta.scale_bytes, cudaMemcpyDeviceToHost, ctx->stream);
                cudaStreamSynchronize(ctx->stream);
                ctx->l2_slots[l2s].in_use = true;
                ctx->l2_slots[l2s].key = meta.key;
                meta.l2_slot = l2s;
            }
        }
        ctx->l1_slots[meta.l1_slot].in_use = false;
        ctx->l1_slots[meta.l1_slot].key.clear();
        meta.l1_slot = -1;
        ctx->kdn_stats.l1_evictions_to_l2++;
    }

    if (target_tier == 3) {
        if (!meta.on_l3 && meta.l2_slot >= 0) {
            if (!write_l3_odirect_frame(ctx, meta, ctx->l2_slots[meta.l2_slot].h_pinned_fp8,
                                        ctx->l2_slots[meta.l2_slot].h_pinned_scales)) {
                return -3;
            }
            ctx->kdn_stats.l2_spills_to_l3++;
        }
        if (meta.l2_slot >= 0) {
            ctx->l2_slots[meta.l2_slot].in_use = false;
            ctx->l2_slots[meta.l2_slot].key.clear();
            meta.l2_slot = -1;
        }
    }
    refresh_kdn_resident_counts(ctx);
    return 0;
}

int qwen_asr_oasp_transcribe_pcm(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          kdn_key,
    const char*          ctx_id,
    const float*         samples_16k,
    size_t               num_samples,
    int                  export_streaming_window,
    const char*          window_out_key,
    char**               text_out) {
    using namespace ominix::qwen_asr;
    if (!ctx || !samples_16k || num_samples == 0 || !text_out) return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);
    __atomic_store_n(&ctx->step_yield, 0, __ATOMIC_RELEASE);

    auto t_start = std::chrono::steady_clock::now();
    qwen_asr_cuda_timing_t tim{};
    tim.arena_vram_bytes = ctx->arena_vram_bytes;
    tim.peak_vram_bytes = ctx->peak_vram_bytes;

    // 1. Lookup & unpack KDN prefix from L1 HBM / L2 Pinned RAM / L3 O_DIRECT NVMe
    auto t_k0 = std::chrono::steady_clock::now();
    int hit_tier = QWEN_ASR_TIER_NONE;
    int prefix_len = 0;
    if (kdn_key && kdn_key[0] != '\0') {
        KdnEntryMeta* meta = nullptr;
        hit_tier = promote_kdn_to_l1(ctx, std::string(kdn_key), /*record_hit_stats=*/true, &meta);
        if (hit_tier != QWEN_ASR_TIER_NONE && meta && meta->l1_slot >= 0) {
            const int64_t total_elems = 28LL * 2LL * meta->num_tokens * kDecKvDim;
            __nv_bfloat16* d_bf16 = reinterpret_cast<__nv_bfloat16*>(ctx->d_stage_big);
            launch_kdn_unpack_fp8_block64_to_bf16(
                ctx->l1_slots[meta->l1_slot].d_fp8, ctx->l1_slots[meta->l1_slot].d_scales,
                d_bf16, total_elems, ctx->stream);
            launch_scatter_kv_prefix_bf16(
                d_bf16, const_cast<__nv_bfloat16* const*>(ctx->d_k_ptrs_dev),
                const_cast<__nv_bfloat16* const*>(ctx->d_v_ptrs_dev),
                /*batch_slot=*/0, /*start_pos=*/0, meta->num_tokens, ctx->params.max_seq_len, ctx->stream);
            cudaStreamSynchronize(ctx->stream);
            prefix_len = meta->num_tokens;
        }
    } else if (!ctx_id || ctx_id[0] == '\0') {
        ctx->kdn_stats.l3_bypasses++;
    }
    tim.kdn_lookup_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_k0).count();
    tim.kdn_hit_tier = hit_tier;

    // 2. GPU STFT+Mel + 24L AudioEncoder
    __nv_bfloat16* d_audio_tmp = reinterpret_cast<__nv_bfloat16*>(ctx->d_stage_big);
    std::vector<int> mel_f, aud_t;
    const float* p_list[1] = {samples_16k};
    size_t n_list[1] = {num_samples};
    run_audio_encoder_batch(ctx, p_list, n_list, 1, d_audio_tmp, mel_f, aud_t, &tim.mel_ms, &tim.encoder_ms);
    const int T_aud = aud_t[0];
    tim.mel_frames = mel_f[0];
    tim.audio_tokens = T_aud;

    // 3. Delta Prefill (ONLY audio tokens + 6 assistant suffix tokens when KDN hit!)
    auto t_pf0 = std::chrono::steady_clock::now();
    const int32_t suffix_ids[6] = {kAudioEndId, kImEndId, 198, kImStartId, 77091, 198};
    __nv_bfloat16* d_prefill_h = d_audio_tmp + align_up(static_cast<size_t>(T_aud) * kDecHidden, 256);

    int32_t base_pos = 0;
    int S = 0;
    if (prefix_len > 0) {
        tim.prefix_tokens = prefix_len;
        base_pos = prefix_len;
        S = T_aud + 6;
        cudaMemcpyAsync(d_prefill_h, d_audio_tmp, static_cast<size_t>(T_aud) * kDecHidden * 2,
                        cudaMemcpyDeviceToDevice, ctx->stream);
        std::memcpy(ctx->h_pinned_token_ids, suffix_ids, 6 * sizeof(int32_t));
        cudaMemcpyAsync(ctx->d_token_ids, ctx->h_pinned_token_ids, 6 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream);
        launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids,
                                 d_prefill_h + static_cast<size_t>(T_aud) * kDecHidden, 6, kDecHidden, ctx->stream);
    } else {
        auto pfx = build_system_prefix_tokens(ctx, nullptr);
        const int P = static_cast<int>(pfx.size());
        tim.prefix_tokens = P;
        base_pos = 0;
        S = P + T_aud + 6;
        std::memcpy(ctx->h_pinned_token_ids, pfx.data(), P * sizeof(int32_t));
        std::memcpy(ctx->h_pinned_token_ids + P, suffix_ids, 6 * sizeof(int32_t));
        cudaMemcpyAsync(ctx->d_token_ids, ctx->h_pinned_token_ids, (P + 6) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream);
        launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids, d_prefill_h, P, kDecHidden, ctx->stream);
        cudaMemcpyAsync(d_prefill_h + static_cast<size_t>(P) * kDecHidden, d_audio_tmp,
                        static_cast<size_t>(T_aud) * kDecHidden * 2, cudaMemcpyDeviceToDevice, ctx->stream);
        launch_embed_tokens_bf16(ctx->w_embed_tokens, ctx->d_token_ids + P,
                                 d_prefill_h + static_cast<size_t>(P + T_aud) * kDecHidden, 6, kDecHidden, ctx->stream);
    }

    run_decoder_prefill(ctx, d_prefill_h, 1, S, &base_pos, nullptr, /*emit_first_token=*/true);
    cudaStreamSynchronize(ctx->stream);
    tim.prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pf0).count();

    if (export_streaming_window && window_out_key && window_out_key[0] != '\0') {
        int win_toks = std::min(kMaxKdnTokens, static_cast<int>(base_pos) + S);
        snapshot_kv_to_kdn(ctx, std::string(window_out_key), ctx_id ? std::string(ctx_id) : std::string(""),
                           QWEN_ASR_KDN_STREAMING_WINDOW, win_toks, /*pin_in_l1=*/false, /*persist_l3=*/true);
    }

    // 4. 6-Bucket CUDA Graph Decode
    auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<std::vector<int>> gen_toks;
    bool used_g = false;
    run_decode_loop(ctx, 1, ctx->params.max_new_tokens, gen_toks, &used_g);
    tim.decode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_dec0).count();
    tim.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    tim.gen_tokens = static_cast<int>(gen_toks[0].size());
    tim.used_cuda_graph = used_g ? 1 : 0;
    ctx->last_timing = tim;

    *text_out = dup_cstr(ctx->tokenizer.decode(gen_toks[0], true));
    return 0;
}

int qwen_asr_oasp_transcribe_wav(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          kdn_key,
    const char*          ctx_id,
    const char*          wav_path,
    int                  export_streaming_window,
    const char*          window_out_key,
    char**               text_out) {
    if (!ctx || !wav_path || !text_out) return -1;
    std::vector<float> pcm;
    if (!ominix::qwen_asr::load_wav_16k_mono(std::string(wav_path), pcm) || pcm.empty()) {
        return -2;
    }
    return qwen_asr_oasp_transcribe_pcm(ctx, kdn_key, ctx_id, pcm.data(), pcm.size(),
                                        export_streaming_window, window_out_key, text_out);
}

int qwen_asr_kdn_verify_roundtrip(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    double*              fp8_cosine_out) {
    using namespace ominix::qwen_asr;
    if (!ctx || !key || !fp8_cosine_out) return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    cudaSetDevice(ctx->params.device_id);

    auto it = ctx->kdn_index.find(std::string(key));
    if (it == ctx->kdn_index.end()) return -2;

    // If persisted on L3, also verify full L3 O_DIRECT + CRC32 readback integrity
    if (it->second.on_l3 && !ctx->l2_slots.empty()) {
        int tmp_l2 = acquire_l2_slot(ctx);
        if (tmp_l2 >= 0) {
            if (!read_l3_odirect_frame(ctx, it->second, ctx->l2_slots[tmp_l2].h_pinned_fp8,
                                       ctx->l2_slots[tmp_l2].h_pinned_scales)) {
                return -3;
            }
        }
    }
    *fp8_cosine_out = it->second.verified_cosine;
    return 0;
}

int qwen_asr_cuda_last_timing(const qwen_asr_cuda_ctx_t* ctx, qwen_asr_cuda_timing_t* out) {
    if (!ctx || !out) return -1;
    *out = ctx->last_timing;
    return 0;
}

int qwen_asr_kdn_get_stats(const qwen_asr_cuda_ctx_t* ctx, qwen_asr_kdn_stats_t* out) {
    if (!ctx || !out) return -1;
    *out = ctx->kdn_stats;
    return 0;
}

void qwen_asr_kdn_reset_stats(qwen_asr_cuda_ctx_t* ctx) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    uint32_t c1 = ctx->kdn_stats.l1_resident_count;
    uint32_t c2 = ctx->kdn_stats.l2_resident_count;
    uint32_t c3 = ctx->kdn_stats.l3_resident_count;
    std::memset(&ctx->kdn_stats, 0, sizeof(ctx->kdn_stats));
    ctx->kdn_stats.l1_resident_count = c1;
    ctx->kdn_stats.l2_resident_count = c2;
    ctx->kdn_stats.l3_resident_count = c3;
}

void qwen_asr_cuda_string_free(char* s) {
    if (s) std::free(s);
}

} // extern "C"
