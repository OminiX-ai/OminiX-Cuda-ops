#pragma once
// SM120 Native CUDA Kernels + cuBLASLt FP8(E4M3)/BF16 Dispatcher for Qwen-Image-2.1 & Z-Image-Turbo

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <unordered_map>

namespace ominix::img21 {

enum AttnMaskMode : int {
    ATTN_MASK_NONE = 0,
    ATTN_MASK_CAUSAL = 1,
    ATTN_MASK_BLOCK_CAUSAL = 2, // q < s_prefix only attends kv < s_prefix (or causal if causal_prefix); q >= s_prefix attends all
};

struct AlgoKey {
    int M;
    int N;
    int K;
    bool operator==(const AlgoKey& o) const { return M == o.M && N == o.N && K == o.K; }
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const {
        return (static_cast<size_t>(k.M) * 1315423911ULL) ^
               (static_cast<size_t>(k.N) << 16) ^
               static_cast<size_t>(k.K);
    }
};

class CublasLtRunner {
public:
    bool init(void* static_workspace_dev, size_t workspace_bytes, float* d_one_scalar_f32);
    void destroy();

    // Y_bf16 [M, N] = dequant(X_fp8 [M, K] @ W_fp8^T [K, N], scale_x[M], scale_w[N]) + bias_f32[N]
    // Uses Y_f32_scratch [M, N] from AOT static arena for lossless per-token x per-channel FP32 accumulation!
    bool gemm_fp8_per_tok_chan(
        const void* W_fp8,       // [N, K] __nv_fp8_e4m3
        const float* d_scale_w,  // [N] float
        const void* X_fp8,       // [M, K] __nv_fp8_e4m3
        const float* d_scale_x,  // [M] float
        const float* d_bias_f32, // [N] float or nullptr
        float* Y_f32_scratch,    // [M, N] float
        __nv_bfloat16* Y_bf16,   // [M, N] bf16
        int M, int N, int K,
        cudaStream_t stream);

    // Y_bf16 [M, N] = X_bf16 [M, K] @ W_bf16^T [K, N] + bias_f32[N]
    bool gemm_bf16(
        const __nv_bfloat16* W_bf16, // [N, K]
        const __nv_bfloat16* X_bf16, // [M, K]
        const float* d_bias_f32,     // [N] or nullptr
        __nv_bfloat16* Y_bf16,       // [M, N]
        int M, int N, int K,
        cudaStream_t stream);

    cublasHandle_t blas() const { return blas_; }

private:
    cublasLtHandle_t lt_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    void* d_ws_ = nullptr;
    size_t ws_bytes_ = 0;
    float* d_one_f32_ = nullptr;
    std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> fp8_algos_;
    std::unordered_map<AlgoKey, bool, AlgoKeyHash> fp8_algo_valid_;
};

// Fused RMSNorm / LayerNorm + Step-Indexed AdaLN Scale + Dynamic Per-Token FP8(E4M3) Quantize
void launch_rmsnorm_adaln_quant(
    const __nv_bfloat16* x_in,       // [M, K]
    const float* w_norm_f32,         // [K] or nullptr (when is_layernorm=true)
    const float* d_mod_table,        // [max_steps, mod_row_stride] or nullptr (no modulation)
    const int* d_step_idx,           // device scalar step index (CUDA Graph safe!) or nullptr (use step 0)
    int mod_row_stride,
    int mod_col_offset,              // offset inside mod row for scale (already 1.0 + scale!)
    int prefix_clean_tokens,         // if >0 and d_clean_mod_row != nullptr, rows [0..prefix_clean_tokens-1] use clean mod
    const float* d_clean_mod_row,    // [mod_row_stride] or nullptr
    __nv_bfloat16* out_bf16,         // [M, K] (may be nullptr if only FP8 needed)
    void* out_fp8,                   // [M, K] __nv_fp8_storage_t or nullptr
    float* out_row_scales,           // [M] float or nullptr
    int M, int K, float eps,
    bool is_layernorm,
    cudaStream_t stream);

// Fused Post-Sublayer RMSNorm (optional) + Step-Indexed Gated Residual Add: u[m,c] += gate[c] * norm2(delta[m,c])
void launch_rmsnorm_gated_residual(
    __nv_bfloat16* u_inout,          // [M, K]
    const __nv_bfloat16* delta_in,   // [M, K]
    const float* w_norm2_f32,        // [K] or nullptr (skip RMSNorm2 when nullptr)
    const float* d_mod_table,        // [max_steps, mod_row_stride] or nullptr (gate = 1.0)
    const int* d_step_idx,
    int mod_row_stride,
    int gate_col_offset,             // offset inside mod row for tanh(gate)
    int prefix_clean_tokens,
    const float* d_clean_mod_row,
    int M, int K, float eps,
    cudaStream_t stream);

// Fused SwiGLU (`silu(gu[:, :I]) * gu[:, I:]`) + Optional Dynamic Per-Token FP8 Quantize
void launch_swiglu_quant(
    const __nv_bfloat16* gu_in,      // [M, 2 * INTER]
    __nv_bfloat16* out_bf16,         // [M, INTER]
    void* out_fp8,                   // [M, INTER] or nullptr
    float* out_row_scales,           // [M] or nullptr
    int M, int INTER,
    cudaStream_t stream);

void launch_gelu_tanh_bf16(__nv_bfloat16* x_inout, int64_t n_elems, cudaStream_t stream);
void launch_silu_bf16(const __nv_bfloat16* x_in, __nv_bfloat16* y_out, int64_t n_elems, cudaStream_t stream);

// Quantize arbitrary BF16 [M, K] -> Per-Token FP8 [M, K] + row_scales [M]
void launch_quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* x_in,
    void* out_fp8,
    float* out_row_scales,
    int M, int K,
    cudaStream_t stream);

// Fused Per-Head QK-RMSNorm (D_h=128) + 3D Complex-Pair (or 1D Split-Half) RoPE + Head-Major KV Scatter
void launch_qk_rmsnorm_rope_scatter(
    const __nv_bfloat16* qkv_in,     // [M, (Hq + 2*Hkv) * 128]
    const float* norm_q_f32,         // [128] or nullptr
    const float* norm_k_f32,         // [128] or nullptr
    const float* rope_cos_f32,       // [M, 64]
    const float* rope_sin_f32,       // [M, 64]
    __nv_bfloat16* q_head_major_out, // [Hq, M, 128]
    __nv_bfloat16* k_cache_out,      // [Hkv, kv_max_seq, 128]
    __nv_bfloat16* v_cache_out,      // [Hkv, kv_max_seq, 128]
    int M, int Hq, int Hkv,
    int kv_max_seq, int kv_write_offset,
    float eps, bool split_half_rope,
    cudaStream_t stream);

// Pack/Unpack Head-Major Prefix KV [Hkv, kv_max_seq, 128] (first s_prefix tokens) <-> Contiguous [Hkv, s_prefix, 128]
void launch_copy_kv_prefix_slice(
    const __nv_bfloat16* src_cache,  // [Hkv, src_stride_seq, 128]
    __nv_bfloat16* dst_contig,       // [Hkv, dst_stride_seq, 128]
    int Hkv, int s_prefix, int src_stride_seq, int dst_stride_seq,
    cudaStream_t stream);

// SM120 Tensor-Core WMMA (16x16x16 BF16->FP32) Tiled Flash-SDPA Kernel (D_h = 128)
// Reads Q [Hq, S_q, 128], K [Hkv, kv_stride_seq, 128], V [Hkv, kv_stride_seq, 128] (active len S_kv)
// Writes token-major Out [S_q, Hq * 128] BF16!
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
    cudaStream_t stream);

// Patchify / Pad / Unpatchify + FlowMatch Euler Step
void launch_patchify_nchw_to_seq_bf16(
    const float* latents_nchw,       // [C, H_lat, W_lat]
    __nv_bfloat16* patches_out,      // [S_img_pad, patch_dim]
    int C, int H_lat, int W_lat, int patch_size, int s_img_pad,
    cudaStream_t stream);

void launch_overwrite_pad_tokens_bf16(
    __nv_bfloat16* seq_inout,        // [S_pad, D]
    const __nv_bfloat16* pad_tok,    // [D]
    int ori_len, int pad_total_len, int D,
    cudaStream_t stream);

void launch_unpatchify_and_euler_step(
    const __nv_bfloat16* model_out,  // [S_out_stride, patch_dim] (reads first H_t * W_t rows at row_offset)
    float* latents_nchw_inout,       // [C, H_lat, W_lat]
    int row_offset,
    int C, int H_lat, int W_lat, int patch_size,
    float dt, bool negate_model_out,
    cudaStream_t stream);

// VAE Kernels (GroupNorm-32 + SiLU, Strip-Tiled im2col + NCHW scatter, Upsample2x, RGB pack/unpack, Row Softmax)
void launch_groupnorm_act_nchw_bf16(
    const __nv_bfloat16* x_in,       // [C, H, W]
    const float* gamma_f32,          // [C]
    const float* beta_f32,           // [C] or nullptr (RMS-style channel norm in QwenImage21VAE)
    __nv_bfloat16* y_out,            // [C, H, W]
    int C, int H, int W, int num_groups, float eps, bool apply_silu,
    cudaStream_t stream);

void launch_im2col_strip_bf16(
    const __nv_bfloat16* x_nchw,     // [C_in, H_in, W_in]
    __nv_bfloat16* col_out,          // [strip_h_out * W_out, C_in * k * k]
    int C_in, int H_in, int W_in,
    int k, int stride, int pad_top_left,
    int y_out_start, int strip_h_out, int W_out,
    cudaStream_t stream);

void launch_col2nchw_strip_bias_bf16(
    const __nv_bfloat16* gemm_out,   // [strip_h_out * W_out, C_out]
    const float* bias_f32,           // [C_out] or nullptr
    __nv_bfloat16* y_nchw,           // [C_out, H_out, W_out]
    int C_out, int H_out, int W_out,
    int y_out_start, int strip_h_out,
    cudaStream_t stream);

void launch_upsample_nearest2x_nchw_bf16(
    const __nv_bfloat16* x_in,       // [C, H, W]
    __nv_bfloat16* y_out,            // [C, 2*H, 2*W]
    int C, int H, int W,
    cudaStream_t stream);

void launch_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t n, cudaStream_t stream);

void launch_nchw_to_hwc_bf16(const __nv_bfloat16* nchw, __nv_bfloat16* hwc, int C, int HW, cudaStream_t stream);
void launch_hwc_to_nchw_add_bf16(const __nv_bfloat16* hwc, __nv_bfloat16* nchw_acc, int C, int HW, cudaStream_t stream);
void launch_row_softmax_scale_bf16(__nv_bfloat16* scores, int rows, int cols, float scale, cudaStream_t stream);

void launch_vae_pre_decode_latents(
    const float* latents_f32,        // [C, H, W]
    const float* mean_f32,           // [C] or nullptr
    const float* std_f32,            // [C] or nullptr
    float scaling_factor, float shift_factor,
    __nv_bfloat16* z_bf16_out,       // [C, H, W]
    int C, int HW,
    cudaStream_t stream);

void launch_vae_post_decode_rgb_u8(
    const __nv_bfloat16* dec_nchw,   // [C_out (3 or 4), H, W]
    uint8_t* d_rgb_u8,               // [H * W * 3]
    int H, int W,
    cudaStream_t stream);

void launch_vae_pre_encode_rgb_u8(
    const uint8_t* d_rgb_u8,         // [H * W * 3]
    __nv_bfloat16* x_nchw_bf16,      // [3, H, W] in [-1, 1]
    int H, int W,
    cudaStream_t stream);

void launch_vae_post_encode_latents(
    const __nv_bfloat16* enc_nchw,   // [2*C_lat, H_lat, W_lat]
    float* latents_f32_out,          // [C_lat, H_lat, W_lat]
    float scaling_factor, float shift_factor,
    int C_lat, int HW_lat,
    cudaStream_t stream);

} // namespace ominix::img21
