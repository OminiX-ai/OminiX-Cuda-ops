#ifndef OMINIX_QWEN_TTS_CUDA_H
#define OMINIX_QWEN_TTS_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/* Hyperflare Ignition -> Helios Aligned Runtime Core Binary Format           */
/* ========================================================================== */

#define QWEN_TTS_CORE_MAGIC "QWENTTS1"
#define QWEN_TTS_CORE_VERSION 1U

enum QwenTtsCoreDType : uint32_t {
    QWEN_TTS_DTYPE_F32      = 0,
    QWEN_TTS_DTYPE_BF16     = 1,
    QWEN_TTS_DTYPE_FP8_E4M3 = 2,
    QWEN_TTS_DTYPE_I32      = 3,
};

typedef struct {
    char     magic[8];          /* "QWENTTS1" */
    uint32_t version;           /* 1 */
    uint32_t num_tensors;       /* count of CoreTensorEntry records */
    uint64_t data_slab_offset;  /* 4096-aligned byte offset to tensor data slab */
    uint64_t total_data_bytes;  /* 256-aligned total device weight arena size */
    uint32_t has_fp8_talker;    /* 1 if SM120 FP8 E4M3 Talker weights included */
    uint32_t reserved[7];
} QwenTtsCoreFilePrefix;

typedef struct {
    char     name[80];          /* null-terminated tensor identifier */
    uint32_t dtype;             /* QwenTtsCoreDType */
    uint32_t ndim;              /* 1..4 */
    int64_t  shape[4];          /* row-major dimensions */
    uint64_t data_offset;       /* 256-byte aligned offset from data_slab_offset */
    uint64_t data_bytes;        /* exact byte length */
    uint64_t reserved;
} QwenTtsCoreTensorEntry;

/* ========================================================================== */
/* Opaque Native SM120 Engine Handle & Metrics                                */
/* ========================================================================== */

typedef struct OminixQwenTtsHandle OminixQwenTtsHandle;

typedef struct {
    double   ttfa_ms;             /* Streaming Time-To-First-Audio (chunk 0 ready) */
    double   prefill_ms;          /* Talker prefill latency */
    double   decode_loop_ms;      /* CUDA Graph Talker+CodePredictor frame loop */
    double   vocoder_ms;          /* Total 12Hz AudioVAE GPU vocoder latency */
    double   e2e_ms;              /* Total end-to-end synthesis latency */
    double   kdn_restore_ms;      /* KDN tier hit/unpack latency (0 if stateless) */
    int32_t  kdn_hit_tier;        /* -1=stateless, 0=L1_HBM, 1=L2_PINNED_RAM, 2=L3_NVME_ODIRECT */
    int32_t  n_frames;            /* Generated 12.5 Hz codec frames */
    int32_t  n_samples;           /* Generated 24 kHz mono PCM samples */
    int32_t  runtime_malloc_cnt;  /* Verified 0 dynamic cudaMalloc calls in hot path */
} QwenTtsSynthMetrics;

typedef struct {
    int32_t  max_new_frames;      /* Max generated 12.5 Hz frames (e.g. 256) */
    int32_t  min_new_frames;      /* Minimum frames before allowing EOS (default 2) */
    int32_t  greedy;              /* 1 = deterministic greedy, 0 = top-k sampling */
    float    temperature;         /* Talker temperature (default 0.9) */
    int32_t  top_k;               /* Talker top-k (default 50) */
    float    repetition_penalty;  /* Talker group-0 repetition penalty (default 1.05) */
    float    cp_temperature;      /* CodePredictor temperature (default 0.9) */
    int32_t  cp_top_k;            /* CodePredictor top-k (default 50) */
    uint64_t seed;                /* RNG seed */
    int32_t  first_chunk_frames;  /* Streaming chunk-0 frame count (e.g. 4 = 320 ms) */
    int32_t  stream_chunk_frames; /* Subsequent streaming chunk frames (e.g. 24) */
    int32_t  use_cuda_graph;      /* 1 = replay captured Talker+CP CUDA Graph */
    int32_t  use_fp8_gemm;        /* 1 = SM120 cuBLASLt FP8 E4M3 Talker GEMM */
} QwenTtsSamplingCfg;

/**
 * Streaming audio chunk callback invoked synchronously as each 24kHz float32
 * mono PCM chunk is decoded on GPU and copied to pinned host memory.
 * Return non-zero to continue, 0 to cancel early.
 */
typedef int (*QwenTtsStreamCallback)(
    const float* pcm_chunk,
    int32_t      n_samples,
    int32_t      chunk_idx,
    double       elapsed_ms,
    void*        user_data
);

/* ========================================================================== */
/* Engine Lifecycle & AOT Static Scratch Management                           */
/* ========================================================================== */

OminixQwenTtsHandle* ominix_qwen_tts_init(
    const char* core_bin_path,
    const char* kdn_l3_dir,
    int32_t     l1_max_slots,
    int32_t     l2_max_slots,
    int32_t     device_id
);

void ominix_qwen_tts_destroy(OminixQwenTtsHandle* h);

/** Register external atomic yield flag for Phase 2 cross-modality preemption. */
void ominix_qwen_tts_set_yield_flag(OminixQwenTtsHandle* h, volatile int32_t* yield_flag);

void ominix_qwen_tts_get_memory_stats(
    OminixQwenTtsHandle* h,
    size_t* weight_hbm_bytes,
    size_t* scratch_hbm_bytes,
    size_t* kdn_l1_hbm_bytes,
    size_t* kdn_l2_pinned_bytes
);

/* ========================================================================== */
/* Synthesis Entrypoints (CustomVoice, Stateless ICL, Stateful OASP KDN ICL)  */
/* ========================================================================== */

/**
 * CustomVoice synthesis (built-in speaker token ID, non-streaming text conditioning
 * + CUDA Graph Talker/CodePredictor decode + streaming first-chunk 12Hz AudioVAE).
 */
int ominix_qwen_tts_synthesize_customvoice(
    OminixQwenTtsHandle*       h,
    const int32_t*             target_text_ids,
    int32_t                    n_target_text,
    int32_t                    speaker_codec_id,
    int32_t                    language_codec_id,
    const QwenTtsSamplingCfg*  cfg,
    QwenTtsStreamCallback      cb,
    void*                      user_data,
    int32_t*                   codes_out_t16,   /* optional [max_new_frames * 16] */
    float*                     pcm_out,         /* optional [max_pcm_samples] */
    int32_t                    max_pcm_samples,
    QwenTtsSynthMetrics*       metrics_out
);

/**
 * Stateless ICL voice-cloning synthesis (re-prefills full reference audio codec
 * frames + reference transcript + speaker embedding from scratch every call).
 */
int ominix_qwen_tts_synthesize_icl_stateless(
    OminixQwenTtsHandle*       h,
    const int32_t*             ref_text_ids,
    int32_t                    n_ref_text,
    const int32_t*             ref_codes_t16,   /* [n_ref_frames * 16] */
    int32_t                    n_ref_frames,
    const float*               spk_emb_2048,    /* optional [2048], NULL = zero/custom */
    const int32_t*             target_text_ids,
    int32_t                    n_target_text,
    int32_t                    language_codec_id,
    const QwenTtsSamplingCfg*  cfg,
    QwenTtsStreamCallback      cb,
    void*                      user_data,
    int32_t*                   codes_out_t16,
    float*                     pcm_out,
    int32_t                    max_pcm_samples,
    QwenTtsSynthMetrics*       metrics_out
);

/* ========================================================================== */
/* Polymorphic FP8 3-Tier KDN (`LMKDN001`: L1 HBM <-> L2 Pinned <-> L3 NVMe)  */
/* ========================================================================== */

/**
 * Prefill & register an ICL cloned voice into 3-tier FP8 KDN:
 *   - CausalPagedKv: 28L Talker KV cache over invariant voice prefix, packed on GPU
 *     into SM120 FP8 E4M3 + block-64 FP32 scales;
 *   - MultimodalCondBundle: pre-summed reference codec embeddings (FP8 E4M3) +
 *     reference codec tail frames (for seamless AudioVAE overlap) + speaker embedding.
 * Persists LMKDN001 frame with IEEE-CRC32 to L3 4096B O_DIRECT NVMe if write_through_l3 != 0.
 */
int ominix_qwen_tts_register_voice_kdn(
    OminixQwenTtsHandle* h,
    const char*          voice_key,
    const int32_t*       ref_text_ids,
    int32_t              n_ref_text,
    const int32_t*       ref_codes_t16,
    int32_t              n_ref_frames,
    const float*         spk_emb_2048,
    int32_t              language_codec_id,
    int32_t              write_through_l3
);

/** OASP `ctx.pin`: pin or unpin a registered voice key in L1 GPU HBM. */
int ominix_qwen_tts_kdn_pin(OminixQwenTtsHandle* h, const char* voice_key, int32_t pinned);

/**
 * OASP `ctx.hint(prefetch)`: promote registered voice key from L3 O_DIRECT NVMe
 * -> L2 Pinned RAM -> L1 GPU HBM (async unpack via SM120 FP8 kernel).
 */
int ominix_qwen_tts_kdn_hint_prefetch(OminixQwenTtsHandle* h, const char* voice_key);

/** Inspect current tier residency of `voice_key`: 0=L1, 1=L2, 2=L3, -1=not found. */
int ominix_qwen_tts_kdn_query_tier(OminixQwenTtsHandle* h, const char* voice_key, int32_t* l3_o_direct_out);

/** Export registered voice KDN entry as a raw CRC32-verified `LMKDN001` binary frame. */
int ominix_qwen_tts_export_lmkdn001(
    OminixQwenTtsHandle* h,
    const char*          voice_key,
    uint8_t*             out_buf,
    size_t               max_bytes,
    size_t*              written_bytes
);

/** Import raw `LMKDN001` binary frame into L2 Pinned RAM (and optionally L3 O_DIRECT NVMe). */
int ominix_qwen_tts_import_lmkdn001(
    OminixQwenTtsHandle* h,
    const uint8_t*       raw_frame,
    size_t               frame_bytes,
    int32_t              write_through_l3
);

/**
 * Stateful OASP voice-clone synthesis using a registered 3-tier FP8 KDN voice bundle.
 * Restores prefix KV from L1 HBM (or L2 Pinned RAM / L3 O_DIRECT NVMe via SM120 FP8 unpack),
 * runs incremental Talker prefill ONLY on the target-conditioned suffix, and streams PCM.
 */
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
    QwenTtsSynthMetrics*       metrics_out
);

/** Direct 12Hz AudioVAE GPU decoder entrypoint (for golden numerical parity checks). */
int ominix_qwen_tts_decode_codes_to_pcm(
    OminixQwenTtsHandle* h,
    const int32_t*       codes_t16,
    int32_t              n_frames,
    float*               pcm_out,
    int32_t              max_pcm_samples,
    int32_t*             n_samples_out,
    double*              vocoder_ms_out
);

#ifdef __cplusplus
}
#endif

#endif /* OMINIX_QWEN_TTS_CUDA_H */
