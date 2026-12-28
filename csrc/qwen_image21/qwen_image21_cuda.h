#pragma once
// Hyperflare Native SM120 Single-Stream DiT Engine Public C ABI (`libqwen_image21_cuda.so`)
// Supports BOTH `Qwen-Image-2.1` (`QwenImage21Transformer2DModel`) AND `Z-Image-Turbo` (`ZImageTransformer2DModel`).
// Zero Python dependency, AOT Static Scratch Arena (0 online cudaMalloc), N=4 Sub-Graph CUDA Graph replay
// with <1-2 ms cooperative `step_yield` preemption + Pinned-Host Swapper + Polymorphic FP8 3-Tier KDN (`LMKDN001`).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QImg21EngineHandle QImg21EngineHandle;

typedef struct QImg21Config {
    const char* model_dir;         // Path to Z-Image-Turbo or Qwen-Image-2.1 directory
    const char* kdn_l3_dir;        // e.g. "/mnt/arena/nvme/gaac-multimodal/kdn-l3/img21"
    size_t kdn_l1_max_bytes;       // L1 HBM Prefix KV budget (e.g. 2 GiB)
    size_t kdn_l2_max_bytes;       // L2 Pinned Host RAM budget (e.g. 8 GiB)
    int device_id;                 // Target CUDA device index (0 inside single-GPU container)
    int use_fp8_gemm;              // 1 = SM120 cuBLASLt FP8 (E4M3) GEMM, 0 = BF16 cuBLASLt GEMM
    int use_cuda_graph;            // 1 = N=4 Block Sub-Graph cudaGraphLaunch, 0 = eager stream launch
    int subgraph_blocks;           // Default 4 blocks per captured sub-graph (<2ms yield boundary)
    int enable_swapper;            // 1 = allocate pinned-host weight mirror for O(ms) swap_out/swap_in
    int load_text_encoder;         // 1 = load native C++17 Qwen3/Qwen3-VL 36L text encoder
    int load_vae;                  // 1 = load native CUDA VAE encoder + decoder
} QImg21Config;

typedef struct QImg21RunMetrics {
    double e2e_ms;
    double text_encode_ms;
    double ref_vae_encode_ms;
    double prefix_prefill_ms;
    double dit_denoise_ms;
    double dit_per_step_ms;
    double vae_decode_ms;
    double kdn_io_ms;
    double yield_wait_ms;
    int steps_executed;
    int subgraphs_launched;
    int yield_count;
    int kdn_hit_tier;              // 0 = MISS, 1 = L1_HBM, 2 = L2_RAM, 3 = L3_NVME_ODIRECT
    int l3_bypassed;               // 1 = one-shot prompt-only bypassed L3 SSD write
    int l3_used_o_direct;          // 1 = Linux O_DIRECT 4K aligned I/O verified
    uint64_t runtime_cuda_mallocs; // Must be 0 during warm inference
    uint64_t peak_vram_bytes;
    uint64_t static_arena_bytes;
    uint64_t weight_vram_bytes;
} QImg21RunMetrics;

typedef struct QImg21KdnStats {
    uint64_t l1_entries;
    uint64_t l1_pinned_entries;
    uint64_t l1_used_bytes;
    uint64_t l2_entries;
    uint64_t l2_used_bytes;
    uint64_t l3_entries;
    uint64_t hits_l1;
    uint64_t hits_l2;
    uint64_t hits_l3;
    uint64_t misses;
    uint64_t o_direct_writes;
    uint64_t o_direct_reads;
    uint64_t forks;
} QImg21KdnStats;

// Lifecycle
QImg21EngineHandle* qimg21_engine_create(const QImg21Config* cfg);
void qimg21_engine_destroy(QImg21EngineHandle* eng);
const char* qimg21_engine_arch_name(const QImg21EngineHandle* eng);

// Cooperative step_yield (OASP Phase 2 P0 critical window preemption) & Pinned-Host Swapper
// pause_action: 0 = resume, 1 = pause at next N-block sub-graph boundary (<2 ms), 2 = pause + swap_out
int qimg21_engine_set_yield(QImg21EngineHandle* eng, int pause_action);
double qimg21_engine_last_pause_latency_ms(const QImg21EngineHandle* eng);
int qimg21_engine_swap_out(QImg21EngineHandle* eng, double* elapsed_ms_out);
int qimg21_engine_swap_in(QImg21EngineHandle* eng, double* elapsed_ms_out);
int qimg21_engine_is_swapped_out(const QImg21EngineHandle* eng);

// Full End-to-End Text-to-Image (Native BPE + Qwen3 36L TextEncoder + DiT Sub-Graphs + Euler + Native VAE)
// rgb_out must point to width * height * 3 bytes (if non-null); latents_out to (height/8)*(width/8)*16 floats (or /16*64 for Image21).
int qimg21_generate_t2i(
    QImg21EngineHandle* eng,
    const char* prompt,
    int width,
    int height,
    int steps,
    uint64_t seed,
    const float* external_init_latents_f32, // optional [C, H_lat, W_lat] for bit-exact PyTorch golden test
    const float* external_cap_feats_f32,    // optional [L_cap, cap_dim] for bit-exact DiT-only golden test
    int external_cap_len,
    uint8_t* rgb_out,
    float* final_latents_f32_out,
    QImg21RunMetrics* metrics_out);

// Stateful OASP / Stateless HTTP Multi-Reference Iterative Image Editing
// ref_images_rgb: [num_refs * ref_h * ref_w * 3] uint8 RGB images
// If use_oasp_kdn == 0 (Stateless HTTP): re-encodes all ref images via VAE + full DiT prefix prefill every call, no KDN persistence.
// If use_oasp_kdn == 1 (Native OASP): checks L1 -> L2 -> L3 O_DIRECT FP8 BlockCausalPrefixKv by ctx_id/kdn_key;
// on miss, encodes once, packs BF16 -> SM120 FP8 E4M3 Block-64, registers L1 + persists L2/L3; on hit, skips VAE & prefix prefill!
int qimg21_edit_multiref(
    QImg21EngineHandle* eng,
    const char* prompt,
    const float* external_cap_feats_f32,
    int external_cap_len,
    const uint8_t* ref_images_rgb,
    int num_refs,
    int ref_w,
    int ref_h,
    int out_w,
    int out_h,
    int steps,
    uint64_t seed,
    int use_oasp_kdn,
    const char* ctx_id,
    const char* kdn_key,
    int pin_l1,
    uint8_t* rgb_out,
    QImg21RunMetrics* metrics_out);

// OASP Control Verbs for Polymorphic 3-Tier FP8 KDN (`BlockCausalPrefixKv`)
int qimg21_kdn_pin(QImg21EngineHandle* eng, const char* kdn_key, int pinned);
int qimg21_kdn_hint_prefetch(QImg21EngineHandle* eng, const char* kdn_key, double* prefetch_ms_out);
int qimg21_kdn_fork(QImg21EngineHandle* eng, const char* parent_key, const char* child_key, const char* child_ctx_id);
// Simulates multi-tenant L1 HBM pressure: evicts all unpinned L1 entries (spilling to L2/L3 if OASP, dropping if ephemeral)
int qimg21_kdn_evict_unpinned_l1(QImg21EngineHandle* eng, int drop_l2_for_cold_l3_test);
void qimg21_kdn_get_stats(QImg21EngineHandle* eng, QImg21KdnStats* stats_out);
void qimg21_kdn_reset_stats(QImg21EngineHandle* eng);

#ifdef __cplusplus
}
#endif
