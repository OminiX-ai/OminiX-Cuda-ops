#pragma once
// SM120 Native CUDA Kernels & cuBLASLt Wrappers for Qwen3-ASR-1.7B (`csrc/qwen_asr/qwen_asr_kernels.cuh`)

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ominix::qwen_asr {

// Precompute [201, 400] DFT cos/sin tables on device
void launch_init_dft_tables(float* d_cos, float* d_sin, cudaStream_t stream);

// GPU STFT + Whisper Mel Filterbank + Log10 + Global Max + 100-Frame Chunking
void launch_stft_mel_chunk_bf16(
    const float* d_pcm,
    int num_samples,
    int mel_T,
    int num_chunks,
    const float* d_hann,        // [400]
    const float* d_dft_cos,     // [201, 400]
    const float* d_dft_sin,     // [201, 400]
    const float* d_mel_filters, // [201, 128]
    float* d_mel_raw,           // [128, mel_T] scratch
    uint32_t* d_max_sortable,   // [1] scratch
    __nv_bfloat16* d_chunks_out,// [num_chunks, 1, 128, 100]
    cudaStream_t stream);

// Audio Conv2d1 direct (IC=1, OC=480, 3x3, s=2, p=1) + bias + GELU(erf)
// Input: [N_c, 1, 128, 100] BF16 -> Output: [N_c, 480, 64, 50] BF16
void launch_conv2d1_gelu_bf16(
    const __nv_bfloat16* d_in,
    const __nv_bfloat16* d_w,   // [480, 9]
    const float* d_b,           // [480]
    __nv_bfloat16* d_out,
    int num_chunks,
    cudaStream_t stream);

// Im2col 3x3 stride=2 pad=1 for NCHW BF16: [N_c, C, H, W] -> [N_c * H_out * W_out, C * 9]
void launch_im2col_3x3_s2_p1_bf16(
    const __nv_bfloat16* d_in,
    __nv_bfloat16* d_col,
    int num_chunks,
    int C,
    int H,
    int W,
    int H_out,
    int W_out,
    cudaStream_t stream);

// Conv2 post-GEMM: [N_c * H_out * W_out, OC=480] + bias + GELU(erf) -> NCHW [N_c, 480, H_out, W_out]
void launch_conv_bias_gelu_to_nchw_bf16(
    const __nv_bfloat16* d_gemm_out,
    const float* d_bias,
    __nv_bfloat16* d_nchw_out,
    int num_chunks,
    int OC,
    int H_out,
    int W_out,
    cudaStream_t stream);

// Conv3 post-GEMM: [N_c * 16 * 13, 480] + bias + GELU(erf) -> permuted [N_c * 13, 480 * 16 = 7680]
void launch_conv3_bias_gelu_permute_bf16(
    const __nv_bfloat16* d_gemm_out,
    const float* d_bias,
    __nv_bfloat16* d_flat_out,  // [N_c * 13, 7680]
    int num_chunks,
    cudaStream_t stream);

// Gather valid post-CNN frames across chunks & add SinusoidsPositionEmbedding [1500, 1024]
void launch_pack_audio_frames_pos_emb_bf16(
    const __nv_bfloat16* d_conv_proj, // [total_chunks * 13, 1024]
    const __nv_bfloat16* d_pos_emb,   // [1500, 1024]
    const int32_t* d_src_chunk,       // [total_valid_frames]
    const int32_t* d_src_fpos,        // [total_valid_frames] (0..12)
    __nv_bfloat16* d_out,             // [total_valid_frames, 1024]
    int total_valid_frames,
    int d_model,
    cudaStream_t stream);

// Standard LayerNorm (FP32 weight & bias, eps=1e-5) -> BF16
void launch_layernorm_bf16(
    const __nv_bfloat16* d_x,
    const float* d_w,
    const float* d_b,
    __nv_bfloat16* d_y,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream);

// AudioEncoder varlen cu_seqlens windowed bidirectional MHA (W <= 128, 16 heads, head_dim=64)
void launch_audio_window_mha_bf16(
    const __nv_bfloat16* d_qkv,   // [total_frames, 3072]
    const float* d_qkv_bias,      // [3072]
    const int32_t* d_cu_seqlens,  // [num_windows + 1]
    __nv_bfloat16* d_attn_out,    // [total_frames, 1024]
    int num_windows,
    cudaStream_t stream);

// Bias + GELU(erf) in-place or out-of-place on BF16 [rows, cols]
void launch_bias_gelu_erf_bf16(
    const __nv_bfloat16* d_in,
    const float* d_bias,
    __nv_bfloat16* d_out,
    int rows,
    int cols,
    cudaStream_t stream);

// Bias + Residual add: d_out[r, c] = d_residual[r, c] + d_in[r, c] + d_bias[c] (d_bias may be nullptr)
void launch_bias_residual_add_bf16(
    const __nv_bfloat16* d_in,
    const __nv_bfloat16* d_residual,
    const float* d_bias,
    __nv_bfloat16* d_out,
    int rows,
    int cols,
    cudaStream_t stream);

// Scatter audio features into fused prefill embedding buffer or embed token IDs
void launch_embed_tokens_bf16(
    const __nv_bfloat16* d_embed_table, // [vocab, 2048]
    const int32_t* d_token_ids,         // [count]
    __nv_bfloat16* d_out,               // [count, 2048]
    int count,
    int hidden_size,
    cudaStream_t stream);

// Qwen3 RMSNorm (BF16 weight, eps=1e-6) -> BF16
void launch_rmsnorm_bf16(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    __nv_bfloat16* d_y,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream);

// Fused QK-RMSNorm (head_dim=128) + Qwen3 NeoX RoPE (theta=1e6) + KV Cache Write
// d_qkv: [B, S, 4096] (Q:2048, K:1024, V:1024)
// d_k_cache / d_v_cache: [max_batch, max_seq, 8, 128]
void launch_qknorm_rope_kvcache_bf16(
    const __nv_bfloat16* d_qkv,
    const __nv_bfloat16* d_q_norm_w, // [128]
    const __nv_bfloat16* d_k_norm_w, // [128]
    const int32_t* d_base_pos,       // [B] on device (CUDA Graph safe!)
    __nv_bfloat16* d_q_out,          // [B, S, 16, 128]
    __nv_bfloat16* d_k_cache,        // [max_batch, max_seq, 8, 128]
    __nv_bfloat16* d_v_cache,        // [max_batch, max_seq, 8, 128]
    int B,
    int S,
    int max_seq,
    float eps,
    float rope_theta,
    cudaStream_t stream);

// Prefill Causal GQA Attention (16 Q heads, 8 KV heads, head_dim=128, arbitrary start_pos per batch item)
void launch_gqa_prefill_causal_attn_bf16(
    const __nv_bfloat16* d_q,        // [B, S, 16, 128]
    const __nv_bfloat16* d_k_cache,  // [max_batch, max_seq, 8, 128]
    const __nv_bfloat16* d_v_cache,  // [max_batch, max_seq, 8, 128]
    const int32_t* d_base_pos,       // [B]
    const int32_t* d_valid_s,        // [B] valid prefill len per slot (nullptr => all S)
    __nv_bfloat16* d_out,            // [B, S, 2048]
    int B,
    int S,
    int max_seq,
    cudaStream_t stream);

// Decode GQA Flash-Split Attention (100% CUDA Graph safe: reads seq_len = d_decode_pos[b] + 1)
void launch_gqa_decode_attn_bf16(
    const __nv_bfloat16* d_q,        // [B, 1, 16, 128]
    const __nv_bfloat16* d_k_cache,  // [max_batch, max_seq, 8, 128]
    const __nv_bfloat16* d_v_cache,  // [max_batch, max_seq, 8, 128]
    const int32_t* d_decode_pos,     // [B]
    __nv_bfloat16* d_out,            // [B, 2048]
    int B,
    int max_seq,
    cudaStream_t stream);

// Fused SwiGLU: d_gate_up [rows, 2 * inter] -> d_out [rows, inter]
void launch_swiglu_bf16(
    const __nv_bfloat16* d_gate_up,
    __nv_bfloat16* d_out,
    int rows,
    int inter_size,
    cudaStream_t stream);

// SM120 Native FP8 E4M3 Weight x BF16 Activation Warp-Specialized GEMV/GEMM (B = 1..16, CUDA Graph safe)
// Computes Y[b, n] = sum_k(X[b, k] * W_fp8[n, k]) * scale_row[n] + (d_residual ? d_residual[b, n] : 0)
void launch_sm120_fp8_gemv_bf16(
    const __nv_bfloat16* d_x,         // [B, K]
    const __nv_fp8_storage_t* d_w_fp8,// [N, K]
    const float* d_scale_row,         // [N]
    const __nv_bfloat16* d_residual,  // [B, N] or nullptr
    __nv_bfloat16* d_y,               // [B, N]
    int B,
    int N,
    int K,
    cudaStream_t stream);

// Unpack per-row-scaled FP8 E4M3 [N, K] -> BF16 scratch [N, K] for cuBLASLt Tensor Core Prefill
void launch_unpack_fp8_rowscale_to_bf16(
    const __nv_fp8_storage_t* d_w_fp8,
    const float* d_scale_row,
    __nv_bfloat16* d_w_bf16,
    int N,
    int K,
    cudaStream_t stream);

// Dynamic per-tensor BF16 -> FP8 E4M3 activation quantization for cuBLASLt SM120 FP8 GEMM
void launch_quantize_act_bf16_to_fp8_tensor(
    const __nv_bfloat16* d_x,
    __nv_fp8_storage_t* d_x_fp8,
    float* d_scale_out, // [1] FP32
    int total_elems,
    uint32_t* d_amax_scratch, // [1]
    cudaStream_t stream);

// cuBLASLt Row-Major BF16 Tensor Core GEMM: Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
cudaError_t cublaslt_gemm_bf16(
    cublasLtHandle_t lt_handle,
    void* d_workspace,
    size_t workspace_bytes,
    const __nv_bfloat16* d_x, // [M, K]
    const __nv_bfloat16* d_w, // [N, K]
    __nv_bfloat16* d_y,       // [M, N]
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream);

// Gather last valid hidden state per batch slot before decode: d_prefill_h [B, S, H] -> d_last_h [B, H]
void launch_gather_last_hidden_bf16(
    const __nv_bfloat16* d_prefill_h,
    const int32_t* d_valid_s, // [B] (nullptr => index S - 1)
    __nv_bfloat16* d_last_h,
    int B,
    int S,
    int H,
    cudaStream_t stream);

// Greedy ArgMax over [B, vocab] BF16 logits + Next-Token Embed Lookup + Increment d_decode_pos[b] (CUDA Graph end node!)
void launch_argmax_embed_advance_pos(
    const __nv_bfloat16* d_logits,      // [B, vocab_size]
    const __nv_bfloat16* d_embed_table, // [vocab_size, hidden_size]
    int32_t* d_next_tokens,             // [B]
    __nv_bfloat16* d_next_hidden,       // [B, hidden_size]
    int32_t* d_decode_pos,              // [B] (incremented in-place if advance_pos != 0)
    float* d_block_vals,                // [B, 128] scratch
    int32_t* d_block_idxs,              // [B, 128] scratch
    int B,
    int vocab_size,
    int hidden_size,
    int advance_pos,
    cudaStream_t stream);

// Polymorphic KDN SM120 Block-64 BF16 <-> FP8 E4M3 Pack/Unpack + Contiguous Gather/Scatter for [28, 2, prefix_len, 1024]
void launch_gather_kv_prefix_bf16(
    const __nv_bfloat16* const* d_k_ptrs, // [28] pointers to [max_batch, max_seq, 1024]
    const __nv_bfloat16* const* d_v_ptrs, // [28]
    int batch_slot,
    int start_pos,
    int num_tokens,
    int max_seq,
    __nv_bfloat16* d_flat_out,            // [28 * 2 * num_tokens * 1024]
    cudaStream_t stream);

void launch_scatter_kv_prefix_bf16(
    const __nv_bfloat16* d_flat_in,       // [28 * 2 * num_tokens * 1024]
    __nv_bfloat16* const* d_k_ptrs,       // [28]
    __nv_bfloat16* const* d_v_ptrs,       // [28]
    int batch_slot,
    int start_pos,
    int num_tokens,
    int max_seq,
    cudaStream_t stream);

cudaError_t launch_kdn_pack_bf16_to_fp8_block64(
    const __nv_bfloat16* d_src_bf16,
    __nv_fp8_storage_t* d_dst_fp8,
    float* d_dst_scales,
    int64_t total_elems,
    cudaStream_t stream);

cudaError_t launch_kdn_unpack_fp8_block64_to_bf16(
    const __nv_fp8_storage_t* d_src_fp8,
    const float* d_src_scales,
    __nv_bfloat16* d_dst_bf16,
    int64_t total_elems,
    cudaStream_t stream);

} // namespace ominix::qwen_asr
