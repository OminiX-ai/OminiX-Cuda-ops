#pragma once
// =============================================================================
// OminiX CUDA Phase 1 — MiniMax-H3 (33B) Hyperflare Native Engine & C ABI
//   - 1-GPU Resident SM120 FP8 50L DiT (~19.4 GiB with Rank-8 Pruned AdaLN!)
//   - Segmented N-Block Sub-Graph CUDA Graph Replay + <2ms OASP Atomic Preemption
//   - CUDA-Graph BigVGAN 32kHz Stereo AudioVAE + CUDA-Graph 36L Video ViT & 8L DWD
//   - Polymorphic FP8 3-Tier KDN (`LMKDN001` MultimodalCondBundle)
// =============================================================================

#include "h3_common.h"
#include "h3_kdn_bundle.cuh"
#include "h3_sm120_kernels.h"

#include <condition_variable>

namespace ominix::h3 {

// =============================================================================
// 1. CUDA-Graph Captured BigVGAN 32kHz Stereo AudioVAE Engine
// =============================================================================
class AudioVaeCudaEngine {
public:
    AudioVaeCudaEngine() = default;
    ~AudioVaeCudaEngine() { release(); }

    bool load(const std::string& audio_vae_dir, CublasLtFp8Engine* shared_gemm, cudaStream_t stream);
    void release();

    // Decode [2, 32, A_lat] float32 latents -> [2, A_lat * 800] float32 stereo 32kHz waveform!
    // If `apply_denorm` is true, applies `z = z * latents_std + latents_mean` first.
    double decode(
        const float* h_latents_f32,
        int A_lat,
        bool apply_denorm,
        std::vector<float>& out_stereo_f32,
        bool use_cuda_graph = true);

    size_t weight_vram_bytes() const { return weight_bytes_; }

private:
    struct Conv1dDev {
        float* d_w = nullptr;
        float* d_b = nullptr;
        int ci = 0, co = 0, k = 1, stride = 1, pad = 0, dil = 1;
        bool transposed = false;
    };
    struct Act1dDev {
        float* d_alpha_exp = nullptr;
        float* d_inv_beta = nullptr;
        float* d_uf2 = nullptr;
        float* d_df = nullptr;
        int channels = 0;
    };
    struct AmpBlockDev {
        Conv1dDev convs1[3];
        Conv1dDev convs2[3];
        Act1dDev  acts[6];
    };

    void record_forward_ops_(int A_lat);

    CublasLtFp8Engine* gemm_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool loaded_ = false;
    size_t weight_bytes_ = 0;

    std::vector<float> latents_mean_;
    std::vector<float> latents_std_;

    Conv1dDev dec_in_proj_{};
    Conv1dDev conv_pre_{};
    Conv1dDev ups_[7]{};
    AmpBlockDev rbs_[21]{};
    Act1dDev act_post_{};
    Conv1dDev conv_post_{};

    // Static AOT scratch buffers sized for max_a_lat_ (up to 600 = 15s stereo!)
    int max_a_lat_ = 0;
    StaticDeviceArena arena_;
    float* d_in_ = nullptr;
    float* d_buf_h_ = nullptr;
    float* d_buf_acc_ = nullptr;
    float* d_buf_x_ = nullptr;
    float* d_buf_a_ = nullptr;
    float* d_buf_b_ = nullptr;
    float* d_col_ = nullptr;
    float* d_out_ = nullptr;

    std::unordered_map<int, cudaGraphExec_t> graph_cache_;
    std::unordered_map<int, cudaGraph_t> raw_graphs_;
};

// =============================================================================
// 2. CUDA-Graph Captured 36-Layer Video ViT Decoder (`AutoencoderKLMiniMaxH3`)
// =============================================================================
class VideoVitCudaEngine {
public:
    VideoVitCudaEngine() = default;
    ~VideoVitCudaEngine() { release(); }

    bool load(const std::string& vae_dir, CublasLtFp8Engine* shared_gemm, cudaStream_t stream);
    void release();

    // Decode [1, 24, lf, lh, lw] float32 latents -> ImageNet-space or [0,1] RGB float32 [num_frames, 3, H, W]!
    double decode(
        const float* h_latents_f32,
        int lf, int lh, int lw,
        bool apply_latent_denorm,
        bool apply_imagenet_denorm,
        bool use_tiling,
        std::vector<float>& out_frames_chw_f32,
        int& out_num_frames,
        bool use_cuda_graph = true);

    size_t weight_vram_bytes() const { return weight_bytes_; }

private:
    struct VitBlockDev {
        float* d_norm1_w = nullptr;
        float* d_norm2_w = nullptr;
        float* d_scale1  = nullptr;
        float* d_scale2  = nullptr;
        void*  d_qkv_w_bf16 = nullptr;   // [6144, 2048] BF16
        float* d_qkv_b_f32  = nullptr;   // [6144] FP32
        void*  d_out_w_bf16 = nullptr;   // [2048, 2048] BF16
        float* d_out_b_f32  = nullptr;   // [2048] FP32
        void*  d_fc1_w_bf16 = nullptr;   // [16384, 2048] BF16
        float* d_fc1_b_f32  = nullptr;   // [16384] FP32
        void*  d_fc2_w_bf16 = nullptr;   // [2048, 8192] BF16
        float* d_fc2_b_f32  = nullptr;   // [2048] FP32
    };

    void decode_single_clip_tile_(
        const float* h_tile_f32, // [24, tc, th, tw]
        int tc, int th, int tw,
        std::vector<float>& out_clip_f32, // [3, tc*4, th*16, tw*16]
        bool use_cuda_graph);

    CublasLtFp8Engine* gemm_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool loaded_ = false;
    size_t weight_bytes_ = 0;

    std::vector<float> latents_mean_;
    std::vector<float> latents_std_;

    // Folded (proj_in o post_quant_conv): [2048, 24] FP32 + [2048] FP32
    float* d_proj_in_w_ = nullptr;
    float* d_proj_in_b_ = nullptr;
    std::vector<float> h_reg_tokens_; // [4 * 2048] FP32
    float* d_reg_tokens_ = nullptr;   // [5 * 2048] FP32 (4 registers + 1 zero cls)

    VitBlockDev blocks_[36]{};
    float* d_norm_out_w_ = nullptr;
    float* d_norm_out_b_ = nullptr;
    float* d_proj_out_w_ = nullptr;   // [3072, 2048] FP32
    float* d_proj_out_b_ = nullptr;   // [3072] FP32

    // Static AOT scratch buffers for up to max_s_pad_ tokens
    int max_s_pad_ = 0;
    StaticDeviceArena arena_;
    float* d_in_patches_ = nullptr;
    float* d_x_f32_      = nullptr;
    void*  d_norm_bf16_  = nullptr;
    void*  d_qkv_bf16_   = nullptr;
    void*  d_q_bhsd_     = nullptr;
    void*  d_k_bhsd_     = nullptr;
    void*  d_v_bhsd_     = nullptr;
    void*  d_attn_shd_   = nullptr;
    void*  d_proj_bf16_  = nullptr;
    void*  d_fc1_bf16_   = nullptr;
    void*  d_swi_bf16_   = nullptr;
    float* d_cos_f32_    = nullptr;
    float* d_sin_f32_    = nullptr;
    float* d_ln_out_f32_ = nullptr;
    float* d_pix_patches_= nullptr;

    struct TileKey {
        int tc, th, tw;
        bool operator==(const TileKey& o) const { return tc == o.tc && th == o.th && tw == o.tw; }
    };
    struct TileKeyHash {
        size_t operator()(const TileKey& k) const { return (k.tc << 16) ^ (k.th << 8) ^ k.tw; }
    };
    TileKey last_rope_key_{-1, -1, -1};
    std::unordered_map<TileKey, cudaGraphExec_t, TileKeyHash> graph_cache_;
    std::unordered_map<TileKey, cudaGraph_t, TileKeyHash> raw_graphs_;
};

// =============================================================================
// 2B. CUDA-Graph Captured 8-Layer SolH3DWDHead Pixel Refiner (`pi-H3` DWD Head)
// =============================================================================
class SolH3DwdCudaEngine {
public:
    SolH3DwdCudaEngine() = default;
    ~SolH3DwdCudaEngine() { release(); }

    // Loads from `pi_h3` adapter safetensors if available, or initializes from VideoViT first 8 blocks for CUDA Graph replay
    bool init_from_safetensors_or_vit(
        const std::string& dwd_or_vae_dir,
        CublasLtFp8Engine* shared_gemm,
        cudaStream_t stream);
    void release();

    // Runs 8-Layer Shifted-Window SolH3DWDHead CUDA Graph on [t_lat * ph * pw, 5376] DiT hidden states -> RGB [num_frames, 3, H, W]
    double decode_from_dit_hidden(
        const float* h_dit_vid_hidden_f32,
        int t_lat, int patch_h, int patch_w,
        std::vector<float>& out_rgb_f32,
        bool use_cuda_graph = true);

private:
    struct DwdBlk {
        float* d_norm1_w = nullptr;
        float* d_norm2_w = nullptr;
        float* d_scale1  = nullptr;
        float* d_scale2  = nullptr;
        void*  d_qkv_w_bf16 = nullptr; // [6144, 2048]
        float* d_qkv_b_f32  = nullptr;
        void*  d_out_w_bf16 = nullptr; // [2048, 2048]
        float* d_out_b_f32  = nullptr;
        void*  d_fc1_w_bf16 = nullptr; // [16384, 2048]
        float* d_fc1_b_f32  = nullptr;
        void*  d_fc2_w_bf16 = nullptr; // [2048, 8192]
        float* d_fc2_b_f32  = nullptr;
    };

    CublasLtFp8Engine* gemm_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool loaded_ = false;
    float* d_fe_w_ = nullptr;     // [8192, 5376] FP32
    float* d_fe_b_ = nullptr;     // [8192] FP32
    float* d_regs_ = nullptr;     // [5 * 2048] FP32
    DwdBlk blks_[8]{};
    float* d_norm_out_w_ = nullptr;
    float* d_norm_out_b_ = nullptr;
    float* d_proj_out_w_ = nullptr; // [3072, 2048]
    float* d_proj_out_b_ = nullptr;

    StaticDeviceArena arena_;
    float* d_in_5376_ = nullptr;
    float* d_exp_8192_= nullptr;
    float* d_x_2048_  = nullptr;
    void*  d_norm_bf16_ = nullptr;
    void*  d_qkv_bf16_  = nullptr;
    void*  d_q_bhsd_    = nullptr;
    void*  d_k_bhsd_    = nullptr;
    void*  d_v_bhsd_    = nullptr;
    void*  d_attn_shd_  = nullptr;
    void*  d_proj_bf16_ = nullptr;
    void*  d_fc1_bf16_  = nullptr;
    void*  d_swi_bf16_  = nullptr;
    float* d_cos_e_     = nullptr;
    float* d_sin_e_     = nullptr;
    float* d_cos_o_     = nullptr;
    float* d_sin_o_     = nullptr;
    float* d_ln_f32_    = nullptr;
    float* d_pix_3072_  = nullptr;

    std::unordered_map<uint64_t, cudaGraphExec_t> graph_cache_;
    std::unordered_map<uint64_t, cudaGraph_t> raw_graphs_;
};

// =============================================================================
// 3. Full 50-Layer 33B MiniMax-H3 Hyperflare Native Engine
// =============================================================================
struct H3GenerationTimings {
    double kdn_lookup_ms = 0.0;
    int    kdn_hit_tier = 0;
    double token_refiner_ms = 0.0;
    double dit_total_ms = 0.0;
    double dit_per_step_ms = 0.0;
    double audio_vae_ms = 0.0;
    double audio_rtf = 0.0;
    double video_vae_ms = 0.0;
    double e2e_total_ms = 0.0;
    size_t peak_vram_bytes = 0;
    uint64_t runtime_cuda_mallocs = 0;
    int    num_subgraphs = 0;
    int    yield_count = 0;
    double max_yield_latency_ms = 0.0;
};

class MiniMaxH3CudaEngine {
public:
    MiniMaxH3CudaEngine() = default;
    ~MiniMaxH3CudaEngine() { release(); }

    bool init(
        const std::string& model_dir,
        const std::string& ignition_dir,
        const std::string& kdn_l3_dir,
        int num_subgraphs = 10,
        bool enable_video_vae = true,
        bool enable_audio_vae = true,
        bool enable_pinned_swapper = false);

    void release();

    // OASP <2ms Sub-Graph Preemption & Pinned Swapper Control
    void set_pause(bool paused, bool evict_weights = false);
    double last_yield_latency_ms() const { return last_yield_ms_.load(std::memory_order_relaxed); }
    int total_yields() const { return total_yields_.load(std::memory_order_relaxed); }

    H3ThreeTierKdnManager& kdn() { return kdn_; }
    AudioVaeCudaEngine& audio_vae() { return audio_vae_; }
    VideoVitCudaEngine& video_vae() { return video_vae_; }
    SolH3DwdCudaEngine& dwd_head() { return dwd_head_; }

    // Exact 1-Step 50L FP8 DiT Forward Parity Endpoint (matches MiniMaxH3Transformer3DModel.forward)
    double run_dit_single_step(
        const uint16_t* h_text_embeds_bf16, int num_text,
        const float* h_video_rows_f32, int num_cond_vid, int cond_lh, int cond_lw,
        const float* h_audio_rows_f32, int num_cond_aud,
        int lf, int lh, int lw, int la,
        float video_t, float audio_t, float cond_video_t,
        std::vector<float>& out_video_vel_f32,
        std::vector<float>& out_audio_vel_f32,
        bool use_subgraphs = true);

    // Full Zero-Python E2E Joint Audio-Video Generation
    bool generate_e2e(
        const MultimodalCondHost& cond,
        int width, int height, int num_frames,
        int num_inference_steps,
        uint64_t seed,
        bool decode_video,
        bool decode_audio,
        std::vector<float>& out_video_latents_f32,
        std::vector<float>& out_audio_latents_f32,
        std::vector<float>& out_video_rgb_f32,
        int& out_decoded_frames,
        std::vector<float>& out_stereo_pcm_f32,
        H3GenerationTimings& out_timings);

private:
    static constexpr int kD   = 5376;
    static constexpr int kH   = 56;
    static constexpr int kHD  = 128;
    static constexpr int kInner = kH * kHD; // 7168
    static constexpr int kFFN = 14336;
    static constexpr int kNL  = 50;
    static constexpr int kMaxSeqPad = 8192;
    static constexpr int kMaxModRows = 16; // >= 4 unique timesteps * 3 modalities

    struct Fp8LinearDev {
        void*  d_w_fp8 = nullptr;     // [N, K] FP8 E4M3
        float* d_w_scale = nullptr;   // [1] FP32 global scale
        float* d_col_corr = nullptr;  // [N] FP32 per-channel correction
        size_t bytes = 0;
    };

    struct RefinerBlockDev {
        void* d_norm1_bf16 = nullptr;
        void* d_norm2_bf16 = nullptr;
        void* d_norm_q_bf16 = nullptr;
        void* d_norm_k_bf16 = nullptr;
        Fp8LinearDev qkv;
        Fp8LinearDev out;
        Fp8LinearDev fc1;
        Fp8LinearDev fc2;
    };

    struct DitBlockDev {
        void* d_norm1_bf16 = nullptr;
        void* d_norm2_bf16 = nullptr;
        void* d_norm_q_bf16 = nullptr;
        void* d_norm_k_bf16 = nullptr;
        Fp8LinearDev qkv;
        Fp8LinearDev out;
        Fp8LinearDev fc1;
        Fp8LinearDev fc2;
        // Static modulation slots [kMaxModRows, D] BF16 updated per step in <0.1ms!
        void* d_sh1_bf16 = nullptr;
        void* d_sc1_bf16 = nullptr;
        void* d_g1_bf16  = nullptr;
        void* d_sh2_bf16 = nullptr;
        void* d_sc2_bf16 = nullptr;
        void* d_g2_bf16  = nullptr;
    };

    struct SubgraphSet {
        std::vector<cudaGraph_t> raw_graphs;
        std::vector<cudaGraphExec_t> execs;
    };

    void check_and_handle_pause_();
    void run_token_refiner_gpu_(const uint16_t* h_text_bf16, int num_text);
    void update_step_adaln_gpu_(const std::vector<float>& unique_ts);
    void record_block_range_(int b_start, int b_end, int seq_len, int seq_pad);
    SubgraphSet& ensure_subgraphs_(int seq_len, int seq_pad);

    bool initialized_ = false;
    int num_subgraphs_ = 10;
    cudaStream_t stream_ = nullptr;
    CublasLtFp8Engine gemm_;
    H3ThreeTierKdnManager kdn_;
    AudioVaeCudaEngine audio_vae_;
    VideoVitCudaEngine video_vae_;
    SolH3DwdCudaEngine dwd_head_;
    PinnedWeightSwapper swapper_;

    // Preemption state
    std::atomic<int> pause_flag_{0};
    std::atomic<int> evict_flag_{0};
    std::atomic<int> total_yields_{0};
    std::atomic<double> last_yield_ms_{0.0};
    Clock::time_point pause_req_tp_{};
    std::mutex pause_mu_;
    std::condition_variable pause_cv_;

    // Timestep MLP & Rank-8 Pruned AdaLN weights
    std::vector<float> time_lin1_w_, time_lin1_b_; // [5376, 256], [5376]
    std::vector<float> time_lin2_w_, time_lin2_b_; // [2688, 5376], [2688]
    std::vector<float> adaln_mean_;                // [2688]
    std::vector<float> adaln_basis_;               // [8, 2688]
    float* d_adaln_w_all50_ = nullptr;             // [50 * 96768, 8] FP32 (154 MB!)
    float* d_adaln_b_all50_ = nullptr;             // [50 * 96768] FP32 (19 MB!)
    void** d_adaln_slot_ptrs_ = nullptr;           // [50 * 6] BF16 device slot pointers

    // Context embedder, TokenRefiner, Input/Output heads
    void*  d_ctx_w_bf16_ = nullptr;                // [5376, 5120] BF16
    float* d_ctx_b_f32_  = nullptr;                // [5376] FP32
    RefinerBlockDev refiner_[2]{};
    void*  d_refiner_final_norm_bf16_ = nullptr;

    float* d_proj_in_w_ = nullptr;                 // [5376, 96] FP32
    float* d_proj_in_b_ = nullptr;                 // [5376] FP32
    float* d_aud_in_w_  = nullptr;                 // [5376, 32] FP32
    float* d_aud_in_b_  = nullptr;                 // [5376] FP32

    DitBlockDev blocks_[kNL]{};

    std::vector<float> norm_out_lin_w_, norm_out_lin_b_; // [10752, 2688], [10752]
    void*  d_norm_out_w_bf16_ = nullptr;           // [5376] BF16
    void*  d_norm_out_sh_bf16_ = nullptr;          // [kMaxModRows, 5376] BF16
    void*  d_norm_out_sc_bf16_ = nullptr;          // [kMaxModRows, 5376] BF16
    float* d_proj_out_w_ = nullptr;                // [96, 5376] FP32
    float* d_proj_out_b_ = nullptr;                // [96] FP32
    float* d_aud_out_w_  = nullptr;                // [32, 5376] FP32
    float* d_aud_out_b_  = nullptr;                // [32] FP32

    // AOT Static Scratch Arena (0 runtime cudaMalloc!)
    StaticDeviceArena arena_;
    void*    d_text_in_bf16_ = nullptr;
    void*    d_refined_text_bf16_ = nullptr;
    float*   d_vid_rows_f32_ = nullptr;
    float*   d_aud_rows_f32_ = nullptr;
    float*   d_vid_emb_f32_  = nullptr;
    float*   d_aud_emb_f32_  = nullptr;
    void*    d_x_bf16_       = nullptr;
    void*    d_norm_bf16_    = nullptr;
    void*    d_act_fp8_      = nullptr;
    int32_t* d_amax_i32_     = nullptr;
    float*   d_act_scale_    = nullptr;
    void*    d_qkv_bf16_     = nullptr;
    void*    d_q_bhsd_       = nullptr;
    void*    d_k_bhsd_       = nullptr;
    void*    d_v_bhsd_       = nullptr;
    void*    d_attn_shd_     = nullptr;
    void*    d_attn_fp8_     = nullptr;
    void*    d_attn_out_bf16_= nullptr;
    void*    d_fc1_bf16_     = nullptr;
    void*    d_swi_bf16_     = nullptr;
    void*    d_swi_fp8_      = nullptr;
    void*    d_mlp_out_bf16_ = nullptr;
    float*   d_rope_cos_     = nullptr;
    float*   d_rope_sin_     = nullptr;
    int32_t* d_adaln_idx_    = nullptr;
    int32_t* d_t_idx_        = nullptr;
    float*   d_temb_c8_      = nullptr;
    float*   d_mod_all50_f32_= nullptr;
    float*   d_final_mod_f32_= nullptr;
    float*   d_vid_vel_f32_  = nullptr;
    float*   d_aud_vel_f32_  = nullptr;

    size_t static_weight_vram_ = 0;
    std::unordered_map<uint64_t, SubgraphSet> subgraph_cache_;
};

} // namespace ominix::h3

// =============================================================================
// C ABI Exported by `libminimax_h3_cuda.so`
// =============================================================================
extern "C" {

struct H3CGenerationStats {
    double kdn_lookup_ms;
    int    kdn_hit_tier;
    double token_refiner_ms;
    double dit_total_ms;
    double dit_per_step_ms;
    double audio_vae_ms;
    double audio_rtf;
    double video_vae_ms;
    double e2e_total_ms;
    uint64_t peak_vram_bytes;
    uint64_t runtime_cuda_mallocs;
    int    num_subgraphs;
    int    yield_count;
    double max_yield_latency_ms;
};

void* h3_engine_create(
    const char* model_dir,
    const char* ignition_dir,
    const char* kdn_l3_dir,
    int num_subgraphs,
    int enable_video_vae,
    int enable_audio_vae,
    int enable_pinned_swapper);

void h3_engine_destroy(void* handle);

void h3_engine_set_pause(void* handle, int paused, int evict_weights);
double h3_engine_get_last_yield_ms(void* handle);
int h3_engine_get_total_yields(void* handle);

int h3_engine_kdn_put(
    void* handle,
    const char* key,
    const char* ctx_id,
    const uint16_t* text_bf16, int num_text,
    const uint16_t* cvid_bf16, int num_cvid, int cvid_lh, int cvid_lw,
    const uint16_t* caud_bf16, int num_caud,
    int pin_l1, int write_l3,
    double* out_io_ms, int* out_used_odirect, uint64_t* out_frame_bytes);

int h3_engine_kdn_pin(void* handle, const char* key, int pinned);
void h3_engine_kdn_evict_tier(void* handle, const char* key, int drop_l1, int drop_l2);

double h3_engine_run_dit_step_parity(
    void* handle,
    const uint16_t* text_bf16, int num_text,
    const float* video_rows_f32, int num_cond_vid, int cond_lh, int cond_lw,
    const float* audio_rows_f32, int num_cond_aud,
    int lf, int lh, int lw, int la,
    float video_t, float audio_t, float cond_video_t,
    float* out_video_vel_f32,
    float* out_audio_vel_f32,
    int use_subgraphs);

double h3_engine_decode_audio_vae(
    void* handle,
    const float* latents_f32,
    int a_lat,
    int apply_denorm,
    int use_cuda_graph,
    float* out_stereo_f32);

double h3_engine_decode_video_vae(
    void* handle,
    const float* latents_f32,
    int lf, int lh, int lw,
    int apply_latent_denorm,
    int apply_imagenet_denorm,
    int use_tiling,
    int use_cuda_graph,
    float* out_frames_chw_f32,
    int* out_num_frames);

double h3_engine_run_sol_dwd_head(
    void* handle,
    const float* dit_vid_hidden_f32,
    int t_lat, int patch_h, int patch_w,
    int use_cuda_graph,
    float* out_rgb_f32);

int h3_engine_generate_from_kdn(
    void* handle,
    const char* kdn_key,
    const uint16_t* fallback_text_bf16, int fallback_num_text,
    int width, int height, int num_frames,
    int num_inference_steps,
    uint64_t seed,
    int decode_video,
    int decode_audio,
    float* out_video_rgb_f32,
    int* out_decoded_frames,
    float* out_stereo_pcm_f32,
    H3CGenerationStats* out_stats);

} // extern "C"
