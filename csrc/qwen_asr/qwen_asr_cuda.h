/**
 * qwen_asr_cuda.h — Hyperflare Native SM120 C ABI for Qwen3-ASR-1.7B (`libqwen_asr_cuda.so`).
 *
 * Features:
 *  - Zero-Python serving hot path (`HYASR120` mmap bundle + AOT Static Scratch Arena, 0 runtime cudaMalloc)
 *  - SM120 FP8 E4M3 + cuBLASLt BF16/FP8 Tensor Core GEMMs & 6-bucket CUDA Graph decode replay
 *  - Cooperative P0/P2 preemption atomic flag (`step_yield`) per `engines/CONTRACT.md`
 *  - Polymorphic FP8 3-Tier KDN (`LMKDN001`: L1 HBM <-> L2 Pinned RAM <-> L3 4K O_DIRECT NVMe)
 *    for `CausalPagedKv` (domain hotword glossary prefix) & `StreamingWindowState` (VAD pause window),
 *    automatically bypassing L3 SSD for isolated short utterances (<128 prefix tokens or no ctx_id).
 */

#ifndef OMINIX_QWEN_ASR_CUDA_H
#define OMINIX_QWEN_ASR_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qwen_asr_cuda_ctx qwen_asr_cuda_ctx_t;

typedef enum {
    QWEN_ASR_KDN_CAUSAL_PAGED_KV = 0,
    QWEN_ASR_KDN_STREAMING_WINDOW = 1,
} qwen_asr_kdn_kind_t;

typedef enum {
    QWEN_ASR_TIER_NONE = 0,
    QWEN_ASR_TIER_L1_HBM = 1,
    QWEN_ASR_TIER_L2_PINNED_RAM = 2,
    QWEN_ASR_TIER_L3_NVME_ODIRECT = 3,
} qwen_asr_kdn_tier_t;

typedef struct {
    const char* hycore_path;        /* Path to qwen3_asr_sm120.hycore */
    const char* vocab_path;         /* Path to vocab.json */
    const char* merges_path;        /* Path to merges.txt */
    const char* kdn_l3_dir;         /* L3 O_DIRECT NVMe directory (e.g. /mnt/arena/nvme/gaac-multimodal/kdn-l3/asr) */
    int         device_id;          /* CUDA device index (default 0) */
    int         max_batch_size;     /* Max batch size <= 16 (default 8) */
    int         max_seq_len;        /* Max decoder sequence length (default 2560) */
    int         max_new_tokens;     /* Default max generated tokens (default 128) */
    int         use_cuda_graph;     /* 1 = enable 6-bucket CUDA Graph decode (default 1) */
    int         use_fp8_gemm;       /* 1 = enable SM120 FP8 E4M3 weights & cuBLASLt FP8/GEMV (default 1) */
    int         kdn_l1_max_slots;   /* Max hotword/window KV slots resident in L1 HBM (default 4) */
    int         kdn_l2_max_slots;   /* Max hotword/window KV slots resident in L2 Pinned RAM (default 16) */
    int         kdn_min_tokens_l3;  /* Minimum prefix tokens to persist to L3 SSD (default 128) */
    int         warmup_on_init;     /* 1 = capture CUDA Graphs & warm kernels on load (default 1) */
} qwen_asr_cuda_params_t;

typedef struct {
    double   mel_ms;
    double   encoder_ms;
    double   kdn_lookup_ms;
    double   prefill_ms;
    double   decode_ms;
    double   total_ms;
    int      mel_frames;
    int      audio_tokens;
    int      prefix_tokens;
    int      gen_tokens;
    int      kdn_hit_tier;          /* qwen_asr_kdn_tier_t (0=miss, 1=L1, 2=L2, 3=L3) */
    int      used_cuda_graph;
    size_t   arena_vram_bytes;
    size_t   peak_vram_bytes;
} qwen_asr_cuda_timing_t;

typedef struct {
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t l3_hits;
    uint64_t misses;
    uint64_t l3_bypasses;
    uint64_t puts;
    uint64_t prefetches;
    uint64_t l1_evictions_to_l2;
    uint64_t l2_spills_to_l3;
    uint64_t o_direct_writes;
    uint64_t o_direct_reads;
    uint64_t bytes_written_l3;
    uint64_t bytes_read_l3;
    uint32_t l1_resident_count;
    uint32_t l2_resident_count;
    uint32_t l3_resident_count;
} qwen_asr_kdn_stats_t;

/* Lifecycle */
void qwen_asr_cuda_default_params(qwen_asr_cuda_params_t* out);
qwen_asr_cuda_ctx_t* qwen_asr_cuda_load(const qwen_asr_cuda_params_t* params);
void qwen_asr_cuda_free(qwen_asr_cuda_ctx_t* ctx);

/* Cooperative P0/P2 preemption atomic flag pointer (per engines/CONTRACT.md) */
volatile int32_t* qwen_asr_cuda_step_yield_ptr(qwen_asr_cuda_ctx_t* ctx);

/* Stateless / Isolated Transcription (automatically bypasses L3 SSD when no ctx_id / short prompt) */
int qwen_asr_cuda_transcribe_pcm(
    qwen_asr_cuda_ctx_t* ctx,
    const float*         samples_16k,
    size_t               num_samples,
    const char*          system_prompt,   /* NULL or "" for standard utterance; or stateless hotwords */
    int                  use_unpinned_l1, /* 1 = allow unpinned L1 prefix cache lookup/insert (subject to churn) */
    char**               text_out
);

int qwen_asr_cuda_transcribe_wav(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          wav_path,
    const char*          system_prompt,
    int                  use_unpinned_l1,
    char**               text_out
);

int qwen_asr_cuda_transcribe_batch_pcm(
    qwen_asr_cuda_ctx_t* ctx,
    const float* const*  samples_list,
    const size_t*        num_samples_list,
    int                  batch_size,
    char**               texts_out
);

int qwen_asr_cuda_transcribe_batch_wav(
    qwen_asr_cuda_ctx_t* ctx,
    const char* const*   wav_paths,
    int                  batch_size,
    char**               texts_out
);

/* Stateful OASP + Polymorphic FP8 3-Tier KDN (`LMKDN001`) Operations */
int qwen_asr_kdn_put_hotword_prefix(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    const char*          ctx_id,
    const char*          hotword_glossary,
    int                  pin_in_l1,
    int                  persist_l3,
    int*                 prefix_tokens_out
);

int qwen_asr_kdn_pin(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    int                  pinned
);

int qwen_asr_kdn_hint_prefetch(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key
);

int qwen_asr_kdn_demote(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    int                  target_tier /* 2 = evict from L1 to L2/L3; 3 = evict from L1+L2 to L3 only */
);

int qwen_asr_oasp_transcribe_pcm(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          kdn_key,
    const char*          ctx_id,
    const float*         samples_16k,
    size_t               num_samples,
    int                  export_streaming_window, /* 1 = also snapshot VAD pause StreamingWindowState */
    const char*          window_out_key,
    char**               text_out
);

int qwen_asr_oasp_transcribe_wav(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          kdn_key,
    const char*          ctx_id,
    const char*          wav_path,
    int                  export_streaming_window,
    const char*          window_out_key,
    char**               text_out
);

int qwen_asr_kdn_verify_roundtrip(
    qwen_asr_cuda_ctx_t* ctx,
    const char*          key,
    double*              fp8_cosine_out
);

int qwen_asr_cuda_last_timing(const qwen_asr_cuda_ctx_t* ctx, qwen_asr_cuda_timing_t* out);
int qwen_asr_kdn_get_stats(const qwen_asr_cuda_ctx_t* ctx, qwen_asr_kdn_stats_t* out);
void qwen_asr_kdn_reset_stats(qwen_asr_cuda_ctx_t* ctx);
void qwen_asr_cuda_string_free(char* s);

#ifdef __cplusplus
}
#endif

#endif /* OMINIX_QWEN_ASR_CUDA_H */
