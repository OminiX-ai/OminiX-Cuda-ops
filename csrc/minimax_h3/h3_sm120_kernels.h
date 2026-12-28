#pragma once
// =============================================================================
// OminiX CUDA Phase 1 — SM120 Native CUDA Kernels & cuBLASLt FP8 GEMM Interface
// Compiled with: nvcc -O3 -std=c++17 -arch=sm_120a -lcublasLt -lcublas
// =============================================================================

#include "h3_common.h"

#include <cublasLt.h>
#include <cublas_v2.h>

namespace ominix::h3 {

class CublasLtFp8Engine {
public:
    CublasLtFp8Engine() = default;
    ~CublasLtFp8Engine() { release(); }

    void init(size_t workspace_bytes = 64ULL * 1024 * 1024);
    void release();

    // Row-major Y_bf16 [M, N] = X_fp8 [M, K] @ W_fp8 [N, K]^T
    // Uses SM120 native TN FP8 (CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3 -> CUDA_R_16BF, CUBLAS_COMPUTE_32F)
    // with device scale pointers d_w_scale and d_x_scale (100% CUDA Graph capturable!).
    void gemm_fp8_e4m3_to_bf16(
        int M, int N, int K,
        const void* d_x_fp8, const float* d_x_scale,
        const void* d_w_fp8, const float* d_w_scale,
        void* d_y_bf16,
        cudaStream_t stream);

    // Row-major Y_bf16 [M, N] = X_bf16 [M, K] @ W_bf16 [N, K]^T (optional bias added via separate/epilogue kernel)
    void gemm_bf16(
        int M, int N, int K,
        const void* d_x_bf16,
        const void* d_w_bf16,
        void* d_y_bf16,
        cudaStream_t stream,
        float alpha = 1.0f,
        float beta = 0.0f);

    // Row-major Y_f32 [M, N] = X_f32 [M, K] @ W_f32 [N, K]^T (IEEE FP32 exact)
    void gemm_f32(
        int M, int N, int K,
        const float* d_x_f32,
        const float* d_w_f32,
        float* d_y_f32,
        cudaStream_t stream,
        float alpha = 1.0f,
        float beta = 0.0f);

    // General FP32 row-major GEMM: C [M, N] = alpha * op(A) @ op(B) + beta * C
    void gemm_f32_ex(
        bool trans_a_rm, bool trans_b_rm,
        int M, int N, int K,
        const float* d_a, int lda_rm,
        const float* d_b, int ldb_rm,
        float* d_c, int ldc_rm,
        cudaStream_t stream,
        float alpha = 1.0f,
        float beta = 0.0f);

    cublasHandle_t cublas() const { return cublas_; }
    cublasLtHandle_t cublas_lt() const { return lt_; }

private:
    struct Fp8PlanKey {
        int m, n, k;
        bool operator==(const Fp8PlanKey& o) const { return m == o.m && n == o.n && k == o.k; }
    };
    struct Fp8PlanKeyHash {
        size_t operator()(const Fp8PlanKey& x) const {
            return (static_cast<size_t>(x.m) * 1315423911ULL) ^
                   (static_cast<size_t>(x.n) << 16) ^ static_cast<size_t>(x.k);
        }
    };
    struct CachedAlgo {
        bool has_algo = false;
        cublasLtMatmulAlgo_t algo{};
    };

    cublasLtHandle_t lt_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
    std::unordered_map<Fp8PlanKey, CachedAlgo, Fp8PlanKeyHash> algo_cache_;
};

// Offline/Init helper: Quantize row-major FP32 [N, K] weight matrix to SM120 FP8 E4M3 [N, K]
// with normalized global scalar `out_global_scale` + per-output-channel correction `out_col_corr [N]`.
void quantize_weight_fp32_to_fp8_per_channel(
    const float* w_f32, int N, int K,
    std::vector<uint8_t>& out_w_fp8,
    float& out_global_scale,
    std::vector<float>& out_col_corr);

// DiT & TokenRefiner SM120 Fused Kernels
void launch_rmsnorm_adaln_to_fp8(
    void* d_x_bf16,                  // [S_pad, D] BF16 (in-place updated if d_delta_bf16 != nullptr)
    const void* d_delta_bf16,        // [S_pad, D] BF16 (optional previous sublayer output)
    const float* d_delta_corr_f32,   // [D] FP32 per-channel FP8 weight correction (optional)
    const void* d_prev_gate_bf16,    // [M_mod, D] BF16 (optional previous sublayer gate)
    const void* d_norm_w_bf16,       // [D] BF16
    const void* d_shift_bf16,        // [M_mod, D] BF16 (nullptr if !has_adaln)
    const void* d_scale_bf16,        // [M_mod, D] BF16 (nullptr if !has_adaln)
    const int32_t* d_adaln_idx,      // [S_pad] int32 (nullptr if !has_adaln)
    void* d_out_bf16,                // [S_pad, D] BF16 scratch
    void* d_out_fp8,                 // [S_pad, D] FP8 E4M3
    int32_t* d_amax_i32,             // [1] int32 scratch
    float* d_out_scale_f32,          // [1] float output dynamic scale
    int seq_len, int seq_pad, int D, float eps,
    cudaStream_t stream);

void launch_qkv_rmsnorm_rope3d(
    const void* d_qkv_bf16,          // [S_pad, 3 * H * HD] BF16
    const float* d_qkv_corr_f32,     // [3 * H * HD] FP32 (optional)
    const float* d_qkv_bias_f32,     // [3 * H * HD] FP32 (optional, for Video ViT)
    const void* d_norm_q_bf16,       // [HD] BF16 (nullptr = unaffine RMSNorm in FP32, for Video ViT)
    const void* d_norm_k_bf16,       // [HD] BF16 (nullptr = unaffine RMSNorm in FP32)
    const float* d_cos_f32,          // [S_pad, rot_dim] FP32 (nullptr if !do_rope)
    const float* d_sin_f32,          // [S_pad, rot_dim] FP32
    void* d_q_bhsd_bf16,             // [H, S_pad, HD] BF16
    void* d_k_bhsd_bf16,             // [H, S_pad, HD] BF16
    void* d_v_bhsd_bf16,             // [H, S_pad, HD] BF16
    int seq_len, int seq_pad, int rope_valid_tokens,
    int H, int HD, int rot_dim, float eps,
    cudaStream_t stream);

// SM120 Tensor Core wmma FlashAttention-2 (HD=128 or HD=64), directly writes [S_pad, H*HD] BF16!
void launch_flash_attn_sm120_to_shd(
    const void* d_q_bhsd_bf16,       // [H, S_pad, HD] BF16
    const void* d_k_bhsd_bf16,       // [H, S_pad, HD] BF16
    const void* d_v_bhsd_bf16,       // [H, S_pad, HD] BF16
    void* d_out_shd_bf16,            // [S_pad, H * HD] BF16
    int seq_len, int seq_pad, int H, int HD,
    cudaStream_t stream);

void launch_bf16_to_fp8_dynamic(
    const void* d_in_bf16,
    void* d_out_fp8,
    int32_t* d_amax_i32,
    float* d_out_scale_f32,
    int64_t total_elems,
    cudaStream_t stream);

// Diffusers SwiGLU: fc1 = [value (FFN); gate (FFN)] -> out = value * silu(gate), emitted in BF16 + FP8!
void launch_swiglu_to_fp8(
    const void* d_fc1_bf16,          // [S_pad, 2 * FFN] BF16
    const float* d_fc1_corr_f32,     // [2 * FFN] FP32 (optional)
    const float* d_fc1_bias_f32,     // [2 * FFN] FP32 (optional)
    void* d_out_bf16,                // [S_pad, FFN] BF16
    void* d_out_fp8,                 // [S_pad, FFN] FP8 E4M3 (optional, nullptr skips FP8)
    int32_t* d_amax_i32,
    float* d_out_scale_f32,
    int seq_len, int seq_pad, int FFN,
    cudaStream_t stream);

void launch_gate_residual_bf16(
    void* d_x_bf16,                  // [S_pad, D] BF16
    const void* d_delta_bf16,        // [S_pad, D] BF16
    const float* d_delta_corr_f32,   // [D] FP32 (optional)
    const float* d_delta_bias_f32,   // [D] FP32 (optional)
    const void* d_gate_bf16,         // [M_mod, D] BF16 (or [D] FP32 if d_adaln_idx == nullptr)
    const float* d_scale_vec_f32,    // [D] FP32 (used when d_adaln_idx == nullptr, e.g. Video ViT scale1/scale2)
    const int32_t* d_adaln_idx,      // [S_pad] int32 (optional)
    int seq_len, int D,
    cudaStream_t stream);

void launch_pack_modalities_bf16(
    const void* d_text_bf16,         // [num_text, D] BF16
    const float* d_vid_f32,          // [num_vid, D] FP32 (cond_vid + target_vid)
    const float* d_aud_f32,          // [num_aud, D] FP32 (cond_aud + target_aud)
    const float* d_vid_bias_f32,     // [D] FP32
    const float* d_aud_bias_f32,     // [D] FP32
    void* d_packed_bf16,             // [S_pad, D] BF16
    int num_text, int cond_vid_start, int num_cond_vid,
    int aud_start, int num_all_aud,
    int target_vid_start, int num_target_vid,
    int seq_pad, int D,
    cudaStream_t stream);

void launch_norm_out_f32(
    const void* d_x_bf16,            // [S_pad, D] BF16
    const void* d_norm_w_bf16,       // [D] BF16
    const void* d_shift_bf16,        // [T_uniq, D] BF16
    const void* d_scale_bf16,        // [T_uniq, D] BF16
    const int32_t* d_t_idx,          // [S_pad] int32
    float* d_out_f32,                // [n_rows, D] FP32
    int row_start, int n_rows, int D, float eps,
    cudaStream_t stream);

void launch_add_bias_euler_blend_f32(
    float* d_sample_f32,             // [n_rows, C] FP32 (updated in-place!)
    const float* d_vel_f32,          // [n_rows, C] FP32
    const float* d_bias_f32,         // [C] FP32
    float sigma_from_t,
    float sigma_cur,
    float sigma_next,
    int n_rows, int C,
    cudaStream_t stream);

// Video ViT 36L Helpers
void launch_vit_rmsnorm_f32_to_bf16(
    const float* d_x_f32,            // [S, D] FP32
    const float* d_norm_w_f32,       // [D] FP32
    void* d_out_bf16,                // [S, D] BF16
    int S, int D, float eps,
    cudaStream_t stream);

void launch_vit_scale_residual_f32(
    float* d_x_f32,                  // [S, D] FP32
    const void* d_delta_bf16,        // [S, D] BF16
    const float* d_bias_f32,         // [D] FP32
    const float* d_scale_f32,        // [D] FP32
    int S, int D,
    cudaStream_t stream);

void launch_vit_layernorm_f32(
    const float* d_x_f32,            // [S, D] FP32
    const float* d_w_f32,            // [D] FP32
    const float* d_b_f32,            // [D] FP32
    float* d_out_f32,                // [S, D] FP32
    int S, int D, float eps,
    cudaStream_t stream);

// BigVGAN 32kHz Stereo AudioVAE Kernels (Exact IEEE FP32, 100% CUDA Graph capturable!)
void launch_audio_act1d_f32(
    const float* d_x_f32,            // [B, C, L] FP32
    const float* d_alpha_exp_f32,    // [C] FP32
    const float* d_inv_beta_f32,     // [C] FP32
    const float* d_uf2_f32,          // [12] FP32 (filter * 2.0f)
    const float* d_df_f32,           // [12] FP32
    float* d_y_f32,                  // [B, C, L] FP32
    int B, int C, int L,
    cudaStream_t stream);

void launch_audio_conv1d_f32(
    CublasLtFp8Engine& gemm,
    const float* d_x_f32,            // [B, Ci, L] FP32
    const float* d_w_f32,            // [Co, Ci, K] FP32
    const float* d_b_f32,            // [Co] FP32 (optional)
    float* d_col_scratch_f32,        // [Ci * K, B * L] FP32 scratch
    float* d_y_f32,                  // [B, Co, L] FP32
    int B, int Ci, int Co, int L, int K, int pad, int dil,
    bool clamp_unit,
    cudaStream_t stream);

void launch_audio_conv_transpose1d_f32(
    CublasLtFp8Engine& gemm,
    const float* d_x_f32,            // [B, Ci, Li] FP32
    const float* d_w_f32,            // [Ci, Co, K] FP32
    const float* d_b_f32,            // [Co] FP32 (optional)
    float* d_col_scratch_f32,        // [Co * K, B * Li] FP32 scratch
    float* d_y_f32,                  // [B, Co, Lo] FP32 (Lo = Li * stride)
    int B, int Ci, int Co, int Li, int K, int stride, int pad,
    cudaStream_t stream);

void launch_audio_add_scale_f32(
    const float* d_a_f32,
    const float* d_b_f32,            // optional (nullptr => d_out = d_a * scale)
    float* d_out_f32,
    float scale,
    int64_t n,
    cudaStream_t stream);

} // namespace ominix::h3
