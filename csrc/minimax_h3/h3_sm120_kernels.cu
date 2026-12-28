// =============================================================================
// OminiX CUDA Phase 1 — SM120 Native CUDA Kernels & cuBLASLt FP8 GEMM Engine
// Target: NVIDIA RTX PRO 6000 Blackwell (SM120, -arch=sm_120a)
// =============================================================================

#include "h3_sm120_kernels.h"
#include "h3_kdn_bundle.cuh"

#include <mma.h>

namespace ominix::h3 {

using namespace nvcuda;

#define H3_CUBLAS_CHECK(expr)                                                                \
    do {                                                                                     \
        cublasStatus_t st__ = (expr);                                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                 \
            std::fprintf(stderr, "[MiniMaxH3][cuBLAS ERROR] %s:%d (%s): status=%d\n",        \
                         __FILE__, __LINE__, #expr, static_cast<int>(st__));                 \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

// =============================================================================
// 1. Offline / Load-Time Per-Channel FP8 E4M3 Weight Quantizer
// =============================================================================
void quantize_weight_fp32_to_fp8_per_channel(
    const float* w_f32, int N, int K,
    std::vector<uint8_t>& out_w_fp8,
    float& out_global_scale,
    std::vector<float>& out_col_corr)
{
    out_w_fp8.resize(static_cast<size_t>(N) * K);
    std::vector<float> row_scales(N, 1e-6f);

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* row = w_f32 + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            float av = std::fabs(row[k]);
            if (av > amax) amax = av;
        }
        row_scales[n] = (amax > 1e-8f) ? (amax / kFp8E4m3Max) : 1e-6f;
    }

    // Use mean row scale as global A_SCALE so col_corr[n] = row_scales[n] / global_scale is O(1)
    double sum_s = 0.0;
    for (int n = 0; n < N; ++n) sum_s += row_scales[n];
    out_global_scale = static_cast<float>(std::max(sum_s / std::max(1, N), 1e-8));
    out_col_corr.resize(N);
    for (int n = 0; n < N; ++n) {
        out_col_corr[n] = row_scales[n] / out_global_scale;
    }

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* row = w_f32 + static_cast<size_t>(n) * K;
        uint8_t* dst = out_w_fp8.data() + static_cast<size_t>(n) * K;
        const float inv_s = 1.0f / row_scales[n];
        for (int k = 0; k < K; ++k) {
            float v = std::max(-kFp8E4m3Max, std::min(kFp8E4m3Max, row[k] * inv_s));
            dst[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

// =============================================================================
// 2. cuBLASLt SM120 Native FP8 E4M3 + BF16/FP32 GEMM Wrapper
// =============================================================================
void CublasLtFp8Engine::init(size_t workspace_bytes) {
    release();
    H3_CUBLAS_CHECK(cublasLtCreate(&lt_));
    H3_CUBLAS_CHECK(cublasCreate(&cublas_));
    workspace_bytes_ = workspace_bytes;
    H3_CUDA_CHECK(cudaMalloc(&workspace_, workspace_bytes_));
}

void CublasLtFp8Engine::release() {
    algo_cache_.clear();
    if (workspace_) {
        cudaFree(workspace_);
        workspace_ = nullptr;
    }
    workspace_bytes_ = 0;
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (lt_) {
        cublasLtDestroy(lt_);
        lt_ = nullptr;
    }
}

void CublasLtFp8Engine::gemm_fp8_e4m3_to_bf16(
    int M, int N, int K,
    const void* d_x_fp8, const float* d_x_scale,
    const void* d_w_fp8, const float* d_w_scale,
    void* d_y_bf16,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr, d_desc = nullptr;
    H3_CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasOperation_t transa = CUBLAS_OP_T;
    cublasOperation_t transb = CUBLAS_OP_N;
    H3_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
    H3_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));
    H3_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale)));
    H3_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale, sizeof(d_x_scale)));

    // Column-major view: A = W^T ([K, N], ld=K, OP_T -> [N, K]), B = X^T ([K, M], ld=K, OP_N -> [K, M]), D = Y^T ([N, M], ld=N)
    H3_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K));
    H3_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K));
    H3_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF,    N, M, N));
    H3_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_16BF,    N, M, N));

    Fp8PlanKey key{M, N, K};
    auto it = algo_cache_.find(key);
    if (it == algo_cache_.end()) {
        cublasLtMatmulPreference_t pref = nullptr;
        H3_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        H3_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_)));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            lt_, op_desc, a_desc, b_desc, c_desc, d_desc, pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        CachedAlgo ca{};
        if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
            ca.has_algo = true;
            ca.algo = heur.algo;
        } else {
            std::fprintf(stderr, "[MiniMaxH3][cuBLASLt FP8] No heuristic for M=%d N=%d K=%d (st=%d)\n",
                         M, N, K, static_cast<int>(hst));
            std::abort();
        }
        it = algo_cache_.emplace(key, ca).first;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    H3_CUBLAS_CHECK(cublasLtMatmul(
        lt_, op_desc, &alpha,
        d_w_fp8, a_desc,
        d_x_fp8, b_desc,
        &beta,
        d_y_bf16, c_desc,
        d_y_bf16, d_desc,
        &it->second.algo,
        workspace_, workspace_bytes_,
        stream));

    cublasLtMatrixLayoutDestroy(d_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op_desc);
}

void CublasLtFp8Engine::gemm_bf16(
    int M, int N, int K,
    const void* d_x_bf16,
    const void* d_w_bf16,
    void* d_y_bf16,
    cudaStream_t stream,
    float alpha,
    float beta)
{
    H3_CUBLAS_CHECK(cublasSetStream(cublas_, stream));
    H3_CUBLAS_CHECK(cublasGemmEx(
        cublas_,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_w_bf16, CUDA_R_16BF, K,
        d_x_bf16, CUDA_R_16BF, K,
        &beta,
        d_y_bf16, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void CublasLtFp8Engine::gemm_f32(
    int M, int N, int K,
    const float* d_x_f32,
    const float* d_w_f32,
    float* d_y_f32,
    cudaStream_t stream,
    float alpha,
    float beta)
{
    H3_CUBLAS_CHECK(cublasSetStream(cublas_, stream));
    H3_CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    H3_CUBLAS_CHECK(cublasSgemm(
        cublas_,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_w_f32, K,
        d_x_f32, K,
        &beta,
        d_y_f32, N));
}

void CublasLtFp8Engine::gemm_f32_ex(
    bool trans_a_rm, bool trans_b_rm,
    int M, int N, int K,
    const float* d_a, int lda_rm,
    const float* d_b, int ldb_rm,
    float* d_c, int ldc_rm,
    cudaStream_t stream,
    float alpha,
    float beta)
{
    // Row-major C [M, N] = op(A) [M, K] @ op(B) [K, N]
    // In column-major: C^T [N, M] = op(B)^T [N, K] @ op(A)^T [K, M]
    H3_CUBLAS_CHECK(cublasSetStream(cublas_, stream));
    H3_CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
    cublasOperation_t op_col_first  = trans_b_rm ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_col_second = trans_a_rm ? CUBLAS_OP_T : CUBLAS_OP_N;
    H3_CUBLAS_CHECK(cublasSgemm(
        cublas_,
        op_col_first, op_col_second,
        N, M, K,
        &alpha,
        d_b, ldb_rm,
        d_a, lda_rm,
        &beta,
        d_c, ldc_rm));
}

// =============================================================================
// 3. KDN Polymorphic Block-64 BF16 <-> FP8 E4M3 Pack / Unpack Kernels
// =============================================================================
__global__ void kdn_pack_bf16_to_fp8_block64_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_storage_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int64_t total_elems)
{
    const int64_t group_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int64_t idx = group_id * kFp8BlockElems + lane;
    const int64_t num_groups = (total_elems + kFp8BlockElems - 1) / kFp8BlockElems;
    if (group_id >= num_groups) return;

    __shared__ float warp_max[4][2];
    float val = (idx < total_elems) ? __bfloat162float(src[idx]) : 0.0f;
    float aval = fabsf(val);

    const int sub_lane = lane & 31;
    const int warp_id = lane >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        aval = fmaxf(aval, __shfl_xor_sync(0xffffffffu, aval, offset));
    }
    if (sub_lane == 0) warp_max[threadIdx.y][warp_id] = aval;
    __syncthreads();

    const float amax = fmaxf(warp_max[threadIdx.y][0], warp_max[threadIdx.y][1]);
    const float scale = (amax > 0.0f) ? (amax / kFp8E4m3Max) : 1.0f;
    if (lane == 0) dst_scales[group_id] = scale;
    if (idx < total_elems) {
        const float scaled = fminf(fmaxf(val / scale, -kFp8E4m3Max), kFp8E4m3Max);
        dst_fp8[idx] = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void kdn_unpack_fp8_block64_to_bf16_kernel(
    const __nv_fp8_storage_t* __restrict__ src_fp8,
    const float* __restrict__ src_scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_elems)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const float scale = src_scales[idx / kFp8BlockElems];
    const float val = __half2float(__nv_cvt_fp8_to_halfraw(src_fp8[idx], __NV_E4M3)) * scale;
    dst_bf16[idx] = __float2bfloat16(val);
}

void launch_kdn_pack_bf16_to_fp8_block64(
    const void* src_bf16, void* dst_fp8, float* dst_scales, int64_t total_elems, cudaStream_t stream)
{
    const int64_t num_groups = (total_elems + kFp8BlockElems - 1) / kFp8BlockElems;
    dim3 block(64, 4, 1);
    dim3 grid(static_cast<unsigned int>((num_groups + 3) / 4), 1, 1);
    kdn_pack_bf16_to_fp8_block64_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_fp8_storage_t*>(dst_fp8),
        dst_scales, total_elems);
}

void launch_kdn_unpack_fp8_block64_to_bf16(
    const void* src_fp8, const float* src_scales, void* dst_bf16, int64_t total_elems, cudaStream_t stream)
{
    const int threads = 256;
    const int blocks = static_cast<int>((total_elems + threads - 1) / threads);
    kdn_unpack_fp8_block64_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_fp8_storage_t*>(src_fp8),
        src_scales,
        static_cast<__nv_bfloat16*>(dst_bf16), total_elems);
}

// =============================================================================
// 4. DiT Fused RMSNorm + AdaLN + Dynamic FP8 Quantization
// =============================================================================
__global__ void bf16_amax_reduce_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    int32_t* __restrict__ d_amax_i32,
    int64_t n)
{
    float local_max = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(in_bf16[i])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float sm[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0 && v > 0.0f) atomicMax(d_amax_i32, __float_as_int(v));
    }
}

__global__ void bf16_to_fp8_with_amax_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    __nv_fp8_storage_t* __restrict__ out_fp8,
    const int32_t* __restrict__ d_amax_i32,
    float* __restrict__ d_scale_f32,
    int64_t n)
{
    const float amax = __int_as_float(*d_amax_i32);
    const float scale = (amax > 1e-8f) ? (amax / kFp8E4m3Max) : 1e-4f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_f32 = scale;
    }
    const float inv_scale = 1.0f / scale;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(in_bf16[idx]) * inv_scale;
        v = fminf(fmaxf(v, -kFp8E4m3Max), kFp8E4m3Max);
        out_fp8[idx] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

void launch_bf16_to_fp8_dynamic(
    const void* d_in_bf16,
    void* d_out_fp8,
    int32_t* d_amax_i32,
    float* d_out_scale_f32,
    int64_t total_elems,
    cudaStream_t stream)
{
    H3_CUDA_CHECK(cudaMemsetAsync(d_amax_i32, 0, sizeof(int32_t), stream));
    const int threads = 256;
    const int red_blocks = static_cast<int>(std::min<int64_t>(1024, (total_elems + threads - 1) / threads));
    bf16_amax_reduce_kernel<<<red_blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_in_bf16), d_amax_i32, total_elems);
    const int q_blocks = static_cast<int>((total_elems + threads - 1) / threads);
    bf16_to_fp8_with_amax_kernel<<<q_blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_in_bf16),
        static_cast<__nv_fp8_storage_t*>(d_out_fp8),
        d_amax_i32, d_out_scale_f32, total_elems);
}

__global__ void rmsnorm_adaln_amax_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ delta_bf16,
    const float* __restrict__ delta_corr,
    const __nv_bfloat16* __restrict__ prev_gate_bf16,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const __nv_bfloat16* __restrict__ shift_bf16,
    const __nv_bfloat16* __restrict__ scale_bf16,
    const int32_t* __restrict__ adaln_idx,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t* __restrict__ d_amax_i32,
    int seq_len, int D, float eps)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(row) * D;
    __nv_bfloat16* o_row = out_bf16 + static_cast<int64_t>(row) * D;

    if (row >= seq_len) {
        for (int d = tid; d < D; d += blockDim.x) o_row[d] = __float2bfloat16(0.0f);
        return;
    }

    const int mod_row = adaln_idx ? adaln_idx[row] : 0;
    const __nv_bfloat16* d_row = delta_bf16 ? (delta_bf16 + static_cast<int64_t>(row) * D) : nullptr;
    const __nv_bfloat16* g_row = (delta_bf16 && prev_gate_bf16) ? (prev_gate_bf16 + static_cast<int64_t>(mod_row) * D) : nullptr;

    float sq_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xv = __bfloat162float(x_row[d]);
        if (d_row) {
            float dv = __bfloat162float(d_row[d]);
            if (delta_corr) dv *= delta_corr[d];
            if (g_row) dv *= __bfloat162float(g_row[d]);
            __nv_bfloat16 xb = __float2bfloat16(xv + dv);
            x_row[d] = xb;
            xv = __bfloat162float(xb);
        }
        sq_sum += xv * xv;
    }

    for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
    __shared__ float sm_sq[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm_sq[wid] = sq_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sm_sq[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_sq[0];

    const __nv_bfloat16* sh_row = shift_bf16 ? (shift_bf16 + static_cast<int64_t>(mod_row) * D) : nullptr;
    const __nv_bfloat16* sc_row = scale_bf16 ? (scale_bf16 + static_cast<int64_t>(mod_row) * D) : nullptr;

    float row_amax = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xv = __bfloat162float(x_row[d]);
        // Match diffusers RMSNorm: norm in FP32 -> cast to BF16 -> multiply by BF16 norm_w -> AdaLN
        float normed = __bfloat162float(__float2bfloat16(xv * inv_rms)) * __bfloat162float(norm_w_bf16[d]);
        if (sc_row && sh_row) {
            normed = normed * (1.0f + __bfloat162float(sc_row[d])) + __bfloat162float(sh_row[d]);
        }
        __nv_bfloat16 yb = __float2bfloat16(normed);
        o_row[d] = yb;
        row_amax = fmaxf(row_amax, fabsf(__bfloat162float(yb)));
    }

    for (int off = 16; off > 0; off >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
    if (lane == 0) sm_sq[wid] = row_amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_sq[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0 && v > 0.0f) atomicMax(d_amax_i32, __float_as_int(v));
    }
}

void launch_rmsnorm_adaln_to_fp8(
    void* d_x_bf16,
    const void* d_delta_bf16,
    const float* d_delta_corr_f32,
    const void* d_prev_gate_bf16,
    const void* d_norm_w_bf16,
    const void* d_shift_bf16,
    const void* d_scale_bf16,
    const int32_t* d_adaln_idx,
    void* d_out_bf16,
    void* d_out_fp8,
    int32_t* d_amax_i32,
    float* d_out_scale_f32,
    int seq_len, int seq_pad, int D, float eps,
    cudaStream_t stream)
{
    H3_CUDA_CHECK(cudaMemsetAsync(d_amax_i32, 0, sizeof(int32_t), stream));
    rmsnorm_adaln_amax_kernel<<<seq_pad, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(d_x_bf16),
        static_cast<const __nv_bfloat16*>(d_delta_bf16),
        d_delta_corr_f32,
        static_cast<const __nv_bfloat16*>(d_prev_gate_bf16),
        static_cast<const __nv_bfloat16*>(d_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(d_shift_bf16),
        static_cast<const __nv_bfloat16*>(d_scale_bf16),
        d_adaln_idx,
        static_cast<__nv_bfloat16*>(d_out_bf16),
        d_amax_i32,
        seq_len, D, eps);

    const int64_t total = static_cast<int64_t>(seq_pad) * D;
    bf16_to_fp8_with_amax_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_out_bf16),
        static_cast<__nv_fp8_storage_t*>(d_out_fp8),
        d_amax_i32, d_out_scale_f32, total);
}

// =============================================================================
// 5. QKV Unpack + Per-Head QK-RMSNorm + 3D Split-Half Partial RoPE (96/128 or 48/64)
// =============================================================================
__global__ void qkv_rmsnorm_rope3d_kernel(
    const __nv_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ qkv_corr,
    const float* __restrict__ qkv_bias,
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ norm_k_w,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    __nv_bfloat16* __restrict__ q_bhsd,
    __nv_bfloat16* __restrict__ k_bhsd,
    __nv_bfloat16* __restrict__ v_bhsd,
    int seq_len, int seq_pad, int rope_valid_tokens,
    int H, int HD, int rot_dim, float eps)
{
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int d = threadIdx.x; // 0..HD-1 (HD <= 128)
    if (d >= HD) return;

    const int64_t out_off = (static_cast<int64_t>(h) * seq_pad + s) * HD + d;
    if (s >= seq_len) {
        q_bhsd[out_off] = __float2bfloat16(0.0f);
        k_bhsd[out_off] = __float2bfloat16(0.0f);
        v_bhsd[out_off] = __float2bfloat16(0.0f);
        return;
    }

    const int inner = H * HD;
    const int64_t row_base = static_cast<int64_t>(s) * (3 * inner);
    const int q_col = h * HD + d;
    const int k_col = inner + h * HD + d;
    const int v_col = 2 * inner + h * HD + d;

    float q = __bfloat162float(qkv_bf16[row_base + q_col]);
    float k = __bfloat162float(qkv_bf16[row_base + k_col]);
    float v = __bfloat162float(qkv_bf16[row_base + v_col]);
    if (qkv_corr) {
        q *= qkv_corr[q_col];
        k *= qkv_corr[k_col];
        v *= qkv_corr[v_col];
    }
    if (qkv_bias) {
        q += qkv_bias[q_col];
        k += qkv_bias[k_col];
        v += qkv_bias[v_col];
    }
    v_bhsd[out_off] = __float2bfloat16(v);

    // Per-head QK RMSNorm across HD threads (2 or 4 warps)
    __shared__ float sm_qk_sq[4][2];
    __shared__ float sm_q[128];
    __shared__ float sm_k[128];

    float q2 = q * q, k2 = k * k;
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, off);
        k2 += __shfl_xor_sync(0xffffffffu, k2, off);
    }
    const int wid = d >> 5;
    const int lane = d & 31;
    const int nwarps = HD >> 5;
    if (lane == 0) {
        sm_qk_sq[wid][0] = q2;
        sm_qk_sq[wid][1] = k2;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float sq = 0.0f, sk = 0.0f;
        for (int w = 0; w < nwarps; ++w) { sq += sm_qk_sq[w][0]; sk += sm_qk_sq[w][1]; }
        sm_qk_sq[0][0] = rsqrtf(sq / static_cast<float>(HD) + eps);
        sm_qk_sq[0][1] = rsqrtf(sk / static_cast<float>(HD) + eps);
    }
    __syncthreads();

    if (norm_q_w && norm_k_w) {
        q = __bfloat162float(__float2bfloat16(q * sm_qk_sq[0][0])) * __bfloat162float(norm_q_w[d]);
        k = __bfloat162float(__float2bfloat16(k * sm_qk_sq[0][1])) * __bfloat162float(norm_k_w[d]);
        q = __bfloat162float(__float2bfloat16(q));
        k = __bfloat162float(__float2bfloat16(k));
    } else {
        // Video ViT unaffine FP32 QK-RMSNorm -> cast to BF16
        q = __bfloat162float(__float2bfloat16(q * sm_qk_sq[0][0]));
        k = __bfloat162float(__float2bfloat16(k * sm_qk_sq[0][1]));
    }

    if (cos_f32 && sin_f32 && rot_dim > 0 && s < rope_valid_tokens) {
        sm_q[d] = q;
        sm_k[d] = k;
        __syncthreads();
        if (d < rot_dim) {
            const int half_rot = rot_dim >> 1;
            const float c = __bfloat162float(__float2bfloat16(cos_f32[static_cast<int64_t>(s) * rot_dim + d]));
            const float sn = __bfloat162float(__float2bfloat16(sin_f32[static_cast<int64_t>(s) * rot_dim + d]));
            const float q_rot = (d < half_rot) ? -sm_q[d + half_rot] : sm_q[d - half_rot];
            const float k_rot = (d < half_rot) ? -sm_k[d + half_rot] : sm_k[d - half_rot];
            q = sm_q[d] * c + q_rot * sn;
            k = sm_k[d] * c + k_rot * sn;
        }
    }
    q_bhsd[out_off] = __float2bfloat16(q);
    k_bhsd[out_off] = __float2bfloat16(k);
}

void launch_qkv_rmsnorm_rope3d(
    const void* d_qkv_bf16,
    const float* d_qkv_corr_f32,
    const float* d_qkv_bias_f32,
    const void* d_norm_q_bf16,
    const void* d_norm_k_bf16,
    const float* d_cos_f32,
    const float* d_sin_f32,
    void* d_q_bhsd_bf16,
    void* d_k_bhsd_bf16,
    void* d_v_bhsd_bf16,
    int seq_len, int seq_pad, int rope_valid_tokens,
    int H, int HD, int rot_dim, float eps,
    cudaStream_t stream)
{
    dim3 grid(H, seq_pad, 1);
    dim3 block(HD, 1, 1);
    qkv_rmsnorm_rope3d_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_qkv_bf16),
        d_qkv_corr_f32,
        d_qkv_bias_f32,
        static_cast<const __nv_bfloat16*>(d_norm_q_bf16),
        static_cast<const __nv_bfloat16*>(d_norm_k_bf16),
        d_cos_f32, d_sin_f32,
        static_cast<__nv_bfloat16*>(d_q_bhsd_bf16),
        static_cast<__nv_bfloat16*>(d_k_bhsd_bf16),
        static_cast<__nv_bfloat16*>(d_v_bhsd_bf16),
        seq_len, seq_pad, rope_valid_tokens,
        H, HD, rot_dim, eps);
}

// =============================================================================
// 6. SM120 Tensor Core wmma FlashAttention-2 Kernel (<48 KiB static SMEM!)
//    kBr = 32 (2 warps = 64 threads/CTA), kBc = 64, templated for HD = 128 or 64
// =============================================================================
template <int HD>
__global__ __launch_bounds__(64) void flash_attn_wmma_shd_kernel(
    const __nv_bfloat16* __restrict__ q_bhsd, // [H, S_pad, HD]
    const __nv_bfloat16* __restrict__ k_bhsd, // [H, S_pad, HD]
    const __nv_bfloat16* __restrict__ v_bhsd, // [H, S_pad, HD]
    __nv_bfloat16* __restrict__ out_shd,      // [S_pad, H * HD]
    int seq_len, int seq_pad, int H, float scale)
{
    constexpr int kBr = 32;
    constexpr int kBc = 64;
    constexpr int kChunksD = HD / 16;

    const int q_blk = blockIdx.x;
    const int h     = blockIdx.y;
    const int tid   = threadIdx.x;   // 0..63
    const int wid   = tid >> 5;      // 0..1 (16 query rows each)
    const int lane  = tid & 31;      // 0..31
    const int q0    = q_blk * kBr;

    // Static shared memory <= 48,128 bytes (fits default 48 KiB SMEM on SM120 with 2+ CTAs/SM!)
    __shared__ __nv_bfloat16 sQP[kBr * HD];      // 8 KiB (reused for sP [2 * 16 * 64] = 4 KiB!)
    __shared__ __nv_bfloat16 sKV[kBc * HD];      // 16 KiB
    __shared__ float         sO[kBr * HD];       // 16 KiB
    __shared__ float         sScratch[kBr * 64]; // 8 KiB ([2 * 16, 64])
    __shared__ float         sM[kBr];            // 128 B
    __shared__ float         sL[kBr];            // 128 B

    const __nv_bfloat16* q_head = q_bhsd + static_cast<int64_t>(h) * seq_pad * HD;
    const __nv_bfloat16* k_head = k_bhsd + static_cast<int64_t>(h) * seq_pad * HD;
    const __nv_bfloat16* v_head = v_bhsd + static_cast<int64_t>(h) * seq_pad * HD;

    // Initialize sQ, sO, sM, sL
    for (int idx = tid; idx < kBr * HD; idx += 64) {
        int r = idx / HD, d = idx % HD;
        int gs = q0 + r;
        sQP[idx] = (gs < seq_len) ? q_head[static_cast<int64_t>(gs) * HD + d] : __float2bfloat16(0.0f);
        sO[idx]  = 0.0f;
    }
    if (tid < kBr) {
        sM[tid] = -1.0e30f;
        sL[tid] = 0.0f;
    }
    __syncthreads();

    if (q0 >= seq_len) {
        for (int idx = tid; idx < kBr * HD; idx += 64) {
            int r = idx / HD, d = idx % HD;
            int gs = q0 + r;
            if (gs < seq_pad) {
                out_shd[static_cast<int64_t>(gs) * (H * HD) + h * HD + d] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    // Load Q fragments into warp registers once; sQP can then hold sP [32, 64]!
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[kChunksD];
    for (int kd = 0; kd < kChunksD; ++kd) {
        wmma::load_matrix_sync(q_frag[kd], &sQP[(wid * 16) * HD + kd * 16], HD);
    }
    __syncthreads();

    __nv_bfloat16* sP = sQP; // [32, 64] BF16 (4096 B <= sizeof(sQP))

    for (int k0 = 0; k0 < seq_len; k0 += kBc) {
        // 1. Load K tile [64, HD]
        for (int idx = tid; idx < kBc * HD; idx += 64) {
            int r = idx / HD, d = idx % HD;
            int gs = k0 + r;
            sKV[idx] = (gs < seq_len) ? k_head[static_cast<int64_t>(gs) * HD + d] : __float2bfloat16(0.0f);
        }
        __syncthreads();

        // 2. Q [16, HD] @ K^T [HD, 64] -> sScratch [wid*16 .. +15, 0..63]
        for (int nb = 0; nb < 4; ++nb) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int kd = 0; kd < kChunksD; ++kd) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, &sKV[(nb * 16) * HD + kd * 16], HD);
                wmma::mma_sync(acc, q_frag[kd], k_frag, acc);
            }
            wmma::store_matrix_sync(&sScratch[(wid * 16) * 64 + nb * 16], acc, 64, wmma::mem_row_major);
        }
        __syncwarp();

        // 3. Online softmax across 64 cols (2 lanes per row: r = lane >> 1, sub = lane & 1)
        const int r_local = lane >> 1;   // 0..15
        const int sub     = lane & 1;    // 0..1
        const int r_cta   = wid * 16 + r_local;
        float* s_row = &sScratch[r_cta * 64];

        float m_tile = -1.0e30f;
        for (int c = sub; c < 64; c += 2) {
            float sv = (k0 + c < seq_len) ? (s_row[c] * scale) : -1.0e30f;
            s_row[c] = sv;
            m_tile = fmaxf(m_tile, sv);
        }
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));

        const float m_old = sM[r_cta];
        const float m_new = fmaxf(m_old, m_tile);
        const float alpha = expf(m_old - m_new);

        float l_tile = 0.0f;
        __nv_bfloat16* p_row = &sP[r_cta * 64];
        for (int c = sub; c < 64; c += 2) {
            float pv = (k0 + c < seq_len) ? expf(s_row[c] - m_new) : 0.0f;
            __nv_bfloat16 pb = __float2bfloat16(pv);
            p_row[c] = pb;
            l_tile += __bfloat162float(pb);
        }
        l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);

        if (sub == 0) {
            sM[r_cta] = m_new;
            sL[r_cta] = sL[r_cta] * alpha + l_tile;
        }
        float* o_row = &sO[r_cta * HD];
        for (int d = sub; d < HD; d += 2) {
            o_row[d] *= alpha;
        }
        __syncthreads();

        // 4. Load V tile [64, HD]
        for (int idx = tid; idx < kBc * HD; idx += 64) {
            int r = idx / HD, d = idx % HD;
            int gs = k0 + r;
            sKV[idx] = (gs < seq_len) ? v_head[static_cast<int64_t>(gs) * HD + d] : __float2bfloat16(0.0f);
        }
        __syncthreads();

        // 5. P [16, 64] @ V [64, HD] -> accumulate into sO [32, HD] in chunks of up to 64 channels
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag[4];
        for (int nb = 0; nb < 4; ++nb) {
            wmma::load_matrix_sync(p_frag[nb], &sP[(wid * 16) * 64 + nb * 16], 64);
        }

        for (int d_base = 0; d_base < HD; d_base += 64) {
            const int sub_chunks = ((HD - d_base) >= 64) ? 4 : ((HD - d_base) / 16);
            for (int sc = 0; sc < sub_chunks; ++sc) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_acc;
                wmma::fill_fragment(pv_acc, 0.0f);
                for (int nb = 0; nb < 4; ++nb) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag;
                    wmma::load_matrix_sync(v_frag, &sKV[(nb * 16) * HD + d_base + sc * 16], HD);
                    wmma::mma_sync(pv_acc, p_frag[nb], v_frag, pv_acc);
                }
                wmma::store_matrix_sync(&sScratch[(wid * 16) * 64 + sc * 16], pv_acc, 64, wmma::mem_row_major);
            }
            __syncwarp();
            const int width_now = sub_chunks * 16;
            for (int c = sub; c < width_now; c += 2) {
                o_row[d_base + c] += s_row[c];
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Normalize by sL and write coalesced [S_pad, H * HD] BF16
    for (int idx = tid; idx < kBr * HD; idx += 64) {
        int r = idx / HD, d = idx % HD;
        int gs = q0 + r;
        if (gs < seq_pad) {
            float val = 0.0f;
            if (gs < seq_len) {
                float denom = fmaxf(sL[r], 1.0e-20f);
                val = sO[idx] / denom;
            }
            out_shd[static_cast<int64_t>(gs) * (H * HD) + h * HD + d] = __float2bfloat16(val);
        }
    }
}

void launch_flash_attn_sm120_to_shd(
    const void* d_q_bhsd_bf16,
    const void* d_k_bhsd_bf16,
    const void* d_v_bhsd_bf16,
    void* d_out_shd_bf16,
    int seq_len, int seq_pad, int H, int HD,
    cudaStream_t stream)
{
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    dim3 grid((seq_pad + 31) / 32, H, 1);
    dim3 block(64, 1, 1);
    if (HD == 128) {
        flash_attn_wmma_shd_kernel<128><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_q_bhsd_bf16),
            static_cast<const __nv_bfloat16*>(d_k_bhsd_bf16),
            static_cast<const __nv_bfloat16*>(d_v_bhsd_bf16),
            static_cast<__nv_bfloat16*>(d_out_shd_bf16),
            seq_len, seq_pad, H, scale);
    } else if (HD == 64) {
        flash_attn_wmma_shd_kernel<64><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_q_bhsd_bf16),
            static_cast<const __nv_bfloat16*>(d_k_bhsd_bf16),
            static_cast<const __nv_bfloat16*>(d_v_bhsd_bf16),
            static_cast<__nv_bfloat16*>(d_out_shd_bf16),
            seq_len, seq_pad, H, scale);
    } else {
        std::fprintf(stderr, "[MiniMaxH3] Unsupported FlashAttn HD=%d\n", HD);
        std::abort();
    }
}

// =============================================================================
// 7. Diffusers SwiGLU ([value; gate] -> value * silu(gate)) + Optional FP8 Quant
// =============================================================================
__global__ void swiglu_amax_kernel(
    const __nv_bfloat16* __restrict__ fc1_bf16,
    const float* __restrict__ fc1_corr,
    const float* __restrict__ fc1_bias,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t* __restrict__ d_amax_i32,
    int seq_len, int FFN)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __nv_bfloat16* o_row = out_bf16 + static_cast<int64_t>(row) * FFN;

    if (row >= seq_len) {
        for (int f = tid; f < FFN; f += blockDim.x) o_row[f] = __float2bfloat16(0.0f);
        return;
    }

    const __nv_bfloat16* in_row = fc1_bf16 + static_cast<int64_t>(row) * (2 * FFN);
    float row_amax = 0.0f;
    for (int f = tid; f < FFN; f += blockDim.x) {
        float val  = __bfloat162float(in_row[f]);
        float gate = __bfloat162float(in_row[FFN + f]);
        if (fc1_corr) {
            val  *= fc1_corr[f];
            gate *= fc1_corr[FFN + f];
        }
        if (fc1_bias) {
            val  += fc1_bias[f];
            gate += fc1_bias[FFN + f];
        }
        // Cast val & gate to BF16 before silu*val to match diffusers FeedForward BF16 semantics
        val  = __bfloat162float(__float2bfloat16(val));
        gate = __bfloat162float(__float2bfloat16(gate));
        float silu_g = gate / (1.0f + expf(-gate));
        __nv_bfloat16 yb = __float2bfloat16(val * __bfloat162float(__float2bfloat16(silu_g)));
        o_row[f] = yb;
        row_amax = fmaxf(row_amax, fabsf(__bfloat162float(yb)));
    }

    if (d_amax_i32) {
        for (int off = 16; off > 0; off >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
        __shared__ float sm[8];
        const int wid = tid >> 5, lane = tid & 31;
        if (lane == 0) sm[wid] = row_amax;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sm[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0 && v > 0.0f) atomicMax(d_amax_i32, __float_as_int(v));
        }
    }
}

void launch_swiglu_to_fp8(
    const void* d_fc1_bf16,
    const float* d_fc1_corr_f32,
    const float* d_fc1_bias_f32,
    void* d_out_bf16,
    void* d_out_fp8,
    int32_t* d_amax_i32,
    float* d_out_scale_f32,
    int seq_len, int seq_pad, int FFN,
    cudaStream_t stream)
{
    if (d_out_fp8) {
        H3_CUDA_CHECK(cudaMemsetAsync(d_amax_i32, 0, sizeof(int32_t), stream));
    }
    swiglu_amax_kernel<<<seq_pad, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_fc1_bf16),
        d_fc1_corr_f32,
        d_fc1_bias_f32,
        static_cast<__nv_bfloat16*>(d_out_bf16),
        d_out_fp8 ? d_amax_i32 : nullptr,
        seq_len, FFN);

    if (d_out_fp8) {
        const int64_t total = static_cast<int64_t>(seq_pad) * FFN;
        bf16_to_fp8_with_amax_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_out_bf16),
            static_cast<__nv_fp8_storage_t*>(d_out_fp8),
            d_amax_i32, d_out_scale_f32, total);
    }
}

// =============================================================================
// 8. Gate Residual, Packing, NormOut & Euler Update Kernels
// =============================================================================
__global__ void gate_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ delta_bf16,
    const float* __restrict__ delta_corr,
    const float* __restrict__ delta_bias,
    const __nv_bfloat16* __restrict__ gate_bf16,
    const float* __restrict__ scale_vec_f32,
    const int32_t* __restrict__ adaln_idx,
    int seq_len, int D)
{
    const int row = blockIdx.x;
    if (row >= seq_len) return;
    const int mod_row = adaln_idx ? adaln_idx[row] : 0;
    __nv_bfloat16* xr = x_bf16 + static_cast<int64_t>(row) * D;
    const __nv_bfloat16* dr = delta_bf16 + static_cast<int64_t>(row) * D;
    const __nv_bfloat16* gr = (gate_bf16 && adaln_idx) ? (gate_bf16 + static_cast<int64_t>(mod_row) * D) : nullptr;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dv = __bfloat162float(dr[d]);
        if (delta_corr) dv *= delta_corr[d];
        if (delta_bias) dv += delta_bias[d];
        if (gr) dv *= __bfloat162float(gr[d]);
        else if (scale_vec_f32) dv *= scale_vec_f32[d];
        xr[d] = __float2bfloat16(__bfloat162float(xr[d]) + dv);
    }
}

void launch_gate_residual_bf16(
    void* d_x_bf16,
    const void* d_delta_bf16,
    const float* d_delta_corr_f32,
    const float* d_delta_bias_f32,
    const void* d_gate_bf16,
    const float* d_scale_vec_f32,
    const int32_t* d_adaln_idx,
    int seq_len, int D,
    cudaStream_t stream)
{
    gate_residual_bf16_kernel<<<seq_len, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(d_x_bf16),
        static_cast<const __nv_bfloat16*>(d_delta_bf16),
        d_delta_corr_f32,
        d_delta_bias_f32,
        static_cast<const __nv_bfloat16*>(d_gate_bf16),
        d_scale_vec_f32,
        d_adaln_idx,
        seq_len, D);
}

__global__ void pack_modalities_bf16_kernel(
    const __nv_bfloat16* __restrict__ text_bf16,
    const float* __restrict__ vid_f32,
    const float* __restrict__ aud_f32,
    const float* __restrict__ vid_bias_f32,
    const float* __restrict__ aud_bias_f32,
    __nv_bfloat16* __restrict__ packed_bf16,
    int num_text, int cond_vid_start, int num_cond_vid,
    int aud_start, int num_all_aud,
    int target_vid_start, int num_target_vid,
    int seq_pad, int D)
{
    const int row = blockIdx.x;
    if (row >= seq_pad) return;
    __nv_bfloat16* dst = packed_bf16 + static_cast<int64_t>(row) * D;

    if (row < num_text) {
        const __nv_bfloat16* src = text_bf16 + static_cast<int64_t>(row) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
    } else if (row >= cond_vid_start && row < cond_vid_start + num_cond_vid) {
        int vr = row - cond_vid_start;
        const float* src = vid_f32 + static_cast<int64_t>(vr) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(src[d] + vid_bias_f32[d]);
    } else if (row >= aud_start && row < aud_start + num_all_aud) {
        int ar = row - aud_start;
        const float* src = aud_f32 + static_cast<int64_t>(ar) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(src[d] + aud_bias_f32[d]);
    } else if (row >= target_vid_start && row < target_vid_start + num_target_vid) {
        int vr = num_cond_vid + (row - target_vid_start);
        const float* src = vid_f32 + static_cast<int64_t>(vr) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(src[d] + vid_bias_f32[d]);
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(0.0f);
    }
}

void launch_pack_modalities_bf16(
    const void* d_text_bf16,
    const float* d_vid_f32,
    const float* d_aud_f32,
    const float* d_vid_bias_f32,
    const float* d_aud_bias_f32,
    void* d_packed_bf16,
    int num_text, int cond_vid_start, int num_cond_vid,
    int aud_start, int num_all_aud,
    int target_vid_start, int num_target_vid,
    int seq_pad, int D,
    cudaStream_t stream)
{
    pack_modalities_bf16_kernel<<<seq_pad, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_text_bf16),
        d_vid_f32, d_aud_f32, d_vid_bias_f32, d_aud_bias_f32,
        static_cast<__nv_bfloat16*>(d_packed_bf16),
        num_text, cond_vid_start, num_cond_vid,
        aud_start, num_all_aud,
        target_vid_start, num_target_vid,
        seq_pad, D);
}

__global__ void norm_out_f32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    const __nv_bfloat16* __restrict__ shift_bf16,
    const __nv_bfloat16* __restrict__ scale_bf16,
    const int32_t* __restrict__ t_idx,
    float* __restrict__ out_f32,
    int row_start, int n_rows, int D, float eps)
{
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int seq_row = row_start + r;
    const int ti = t_idx[seq_row];
    const __nv_bfloat16* xr = x_bf16 + static_cast<int64_t>(seq_row) * D;
    const __nv_bfloat16* sh = shift_bf16 + static_cast<int64_t>(ti) * D;
    const __nv_bfloat16* sc = scale_bf16 + static_cast<int64_t>(ti) * D;
    float* dst = out_f32 + static_cast<int64_t>(r) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float sm[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = __bfloat162float(xr[d]);
        float normed = __bfloat162float(__float2bfloat16(xv * inv_rms)) * __bfloat162float(norm_w_bf16[d]);
        float mod = normed * (1.0f + __bfloat162float(sc[d])) + __bfloat162float(sh[d]);
        // MiniMaxH3AdaLayerNormOut casts modulated BF16 output to float32 before proj_out
        dst[d] = __bfloat162float(__float2bfloat16(mod));
    }
}

void launch_norm_out_f32(
    const void* d_x_bf16,
    const void* d_norm_w_bf16,
    const void* d_shift_bf16,
    const void* d_scale_bf16,
    const int32_t* d_t_idx,
    float* d_out_f32,
    int row_start, int n_rows, int D, float eps,
    cudaStream_t stream)
{
    if (n_rows <= 0) return;
    norm_out_f32_kernel<<<n_rows, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_x_bf16),
        static_cast<const __nv_bfloat16*>(d_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(d_shift_bf16),
        static_cast<const __nv_bfloat16*>(d_scale_bf16),
        d_t_idx,
        d_out_f32,
        row_start, n_rows, D, eps);
}

__global__ void add_bias_euler_blend_f32_kernel(
    float* __restrict__ sample_f32,
    const float* __restrict__ vel_f32,
    const float* __restrict__ bias_f32,
    float sigma_from_t,
    float sigma_cur,
    float sigma_next,
    int n_rows, int C)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(n_rows) * C;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    const float x_t = sample_f32[idx];
    const float v = vel_f32[idx] + bias_f32[c];
    const float denoised = x_t + sigma_from_t * v;
    const float ratio = sigma_next / sigma_cur;
    sample_f32[idx] = ratio * x_t + (1.0f - ratio) * denoised;
}

void launch_add_bias_euler_blend_f32(
    float* d_sample_f32,
    const float* d_vel_f32,
    const float* d_bias_f32,
    float sigma_from_t,
    float sigma_cur,
    float sigma_next,
    int n_rows, int C,
    cudaStream_t stream)
{
    const int64_t total = static_cast<int64_t>(n_rows) * C;
    if (total <= 0) return;
    add_bias_euler_blend_f32_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        d_sample_f32, d_vel_f32, d_bias_f32, sigma_from_t, sigma_cur, sigma_next, n_rows, C);
}

// =============================================================================
// 9. Video ViT 36L FP32 Norm / Residual Kernels
// =============================================================================
__global__ void vit_rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x_f32,
    const float* __restrict__ norm_w_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int S, int D, float eps)
{
    const int r = blockIdx.x;
    if (r >= S) return;
    const float* xr = x_f32 + static_cast<int64_t>(r) * D;
    __nv_bfloat16* dst = out_bf16 + static_cast<int64_t>(r) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sq += xr[d] * xr[d];
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float sm[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(xr[d] * inv_rms * norm_w_f32[d]);
    }
}

void launch_vit_rmsnorm_f32_to_bf16(
    const float* d_x_f32, const float* d_norm_w_f32, void* d_out_bf16,
    int S, int D, float eps, cudaStream_t stream)
{
    vit_rmsnorm_f32_to_bf16_kernel<<<S, 256, 0, stream>>>(
        d_x_f32, d_norm_w_f32, static_cast<__nv_bfloat16*>(d_out_bf16), S, D, eps);
}

__global__ void vit_scale_residual_f32_kernel(
    float* __restrict__ x_f32,
    const __nv_bfloat16* __restrict__ delta_bf16,
    const float* __restrict__ bias_f32,
    const float* __restrict__ scale_f32,
    int S, int D)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(S) * D) return;
    const int d = static_cast<int>(idx % D);
    float dv = __bfloat162float(delta_bf16[idx]) + (bias_f32 ? bias_f32[d] : 0.0f);
    dv = __bfloat162float(__float2bfloat16(dv));
    x_f32[idx] += dv * scale_f32[d];
}

void launch_vit_scale_residual_f32(
    float* d_x_f32, const void* d_delta_bf16, const float* d_bias_f32, const float* d_scale_f32,
    int S, int D, cudaStream_t stream)
{
    const int64_t total = static_cast<int64_t>(S) * D;
    vit_scale_residual_f32_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        d_x_f32, static_cast<const __nv_bfloat16*>(d_delta_bf16), d_bias_f32, d_scale_f32, S, D);
}

__global__ void vit_layernorm_f32_kernel(
    const float* __restrict__ x_f32,
    const float* __restrict__ w_f32,
    const float* __restrict__ b_f32,
    float* __restrict__ out_f32,
    int S, int D, float eps)
{
    const int r = blockIdx.x;
    if (r >= S) return;
    const float* xr = x_f32 + static_cast<int64_t>(r) * D;
    float* dst = out_f32 + static_cast<int64_t>(r) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += xr[d];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float sm[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sm[0] = v / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sm[0];

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = xr[d] - mean;
        var += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = (xr[d] - mean) * inv_std * w_f32[d] + b_f32[d];
    }
}

void launch_vit_layernorm_f32(
    const float* d_x_f32, const float* d_w_f32, const float* d_b_f32, float* d_out_f32,
    int S, int D, float eps, cudaStream_t stream)
{
    vit_layernorm_f32_kernel<<<S, 256, 0, stream>>>(d_x_f32, d_w_f32, d_b_f32, d_out_f32, S, D, eps);
}

// =============================================================================
// 10. BigVGAN 32kHz Stereo AudioVAE Kernels (Fused 1-Pass Act1d + Conv1d / ConvT1d)
// =============================================================================
__global__ void audio_act1d_f32_kernel(
    const float* __restrict__ x_f32,
    const float* __restrict__ alpha_exp,
    const float* __restrict__ inv_beta,
    const float* __restrict__ uf2_g,
    const float* __restrict__ df_g,
    float* __restrict__ y_f32,
    int B, int C, int L)
{
    constexpr int kTile = 256;
    const int tile_idx = blockIdx.x;
    const int bc       = blockIdx.y; // 0 .. B*C - 1
    const int tid      = threadIdx.x; // 0 .. 255
    const int c        = bc % C;
    const int n0       = tile_idx * kTile;
    if (n0 >= L) return;

    __shared__ float s_uf[12];
    __shared__ float s_df[12];
    __shared__ float s_x[kTile + 16];        // covers m_src in [n0 - 6 .. n0 + kTile + 6]
    __shared__ float s_act[2 * (kTile + 6)]; // covers m in [n0 - 3 .. n0 + kTile + 2] (524 samples)

    if (tid < 12) {
        s_uf[tid] = uf2_g[tid];
        s_df[tid] = df_g[tid];
    }
    const float al = alpha_exp[c];
    const float ib = inv_beta[c];
    const float* x_ch = x_f32 + static_cast<int64_t>(bc) * L;

    for (int i = tid; i < kTile + 16; i += kTile) {
        int xi = n0 - 6 + i;
        if (xi < 0) xi = 0;
        if (xi >= L) xi = L - 1;
        s_x[i] = x_ch[xi];
    }
    __syncthreads();

    // Compute 2*(kTile + 6) = 524 upsampled + SnakeBeta samples for m = n0 - 3 + k (k in 0..kTile+5)
    for (int k = tid; k < kTile + 6; k += kTile) {
        int m = n0 - 3 + k;
        if (m >= 0 && m < L) {
            // s_x index of x[p] is p - (n0 - 6) = (k - 3) + 6 + delta = k + 3 + delta
            const int base = k + 3;
            float u_even = 0.0f;
            float u_odd  = 0.0f;
            #pragma unroll
            for (int j = 0; j < 6; ++j) {
                u_even += s_x[base + 2 - j] * s_uf[2 * j + 1];
                u_odd  += s_x[base + 3 - j] * s_uf[2 * j];
            }
            float se = sinf(al * u_even);
            float so = sinf(al * u_odd);
            s_act[2 * k + 0] = u_even + ib * (se * se);
            s_act[2 * k + 1] = u_odd  + ib * (so * so);
        }
    }
    __syncthreads();

    const int n = n0 + tid;
    if (n < L) {
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 12; ++r) {
            int s = 2 * n + r - 5;
            if (s < 0) s = 0;
            if (s >= 2 * L) s = 2 * L - 1;
            // s corresponds to m = s >> 1, odd = s & 1 => k = m - (n0 - 3)
            int local_idx = s - 2 * (n0 - 3);
            acc += s_act[local_idx] * s_df[r];
        }
        y_f32[static_cast<int64_t>(bc) * L + n] = acc;
    }
}

void launch_audio_act1d_f32(
    const float* d_x_f32,
    const float* d_alpha_exp_f32,
    const float* d_inv_beta_f32,
    const float* d_uf2_f32,
    const float* d_df_f32,
    float* d_y_f32,
    int B, int C, int L,
    cudaStream_t stream)
{
    dim3 grid((L + 255) / 256, B * C, 1);
    dim3 block(256, 1, 1);
    audio_act1d_f32_kernel<<<grid, block, 0, stream>>>(
        d_x_f32, d_alpha_exp_f32, d_inv_beta_f32, d_uf2_f32, d_df_f32, d_y_f32, B, C, L);
}

// Fast direct Conv1d for small channels (Ci <= 32) OR im2col + cuBLAS Sgemm for wide channels (Ci > 32)
__global__ void audio_conv1d_direct_kernel(
    const float* __restrict__ x_f32, // [B, Ci, L]
    const float* __restrict__ w_f32, // [Co, Ci, K]
    const float* __restrict__ b_f32, // [Co]
    float* __restrict__ y_f32,       // [B, Co, L]
    int B, int Ci, int Co, int L, int K, int pad, int dil, bool clamp_unit)
{
    extern __shared__ float s_w[]; // [Co * Ci * K]
    const int w_tot = Co * Ci * K;
    for (int i = threadIdx.x; i < w_tot; i += blockDim.x) s_w[i] = w_f32[i];
    __syncthreads();

    const int n  = blockIdx.x * blockDim.x + threadIdx.x;
    const int bo = blockIdx.y; // 0 .. B*Co - 1
    if (n >= L) return;
    const int b  = bo / Co;
    const int co = bo % Co;

    float acc = b_f32 ? b_f32[co] : 0.0f;
    const float* x_b = x_f32 + static_cast<int64_t>(b) * Ci * L;
    const float* w_o = s_w + co * Ci * K;
    for (int ci = 0; ci < Ci; ++ci) {
        const float* x_c = x_b + static_cast<int64_t>(ci) * L;
        const float* w_c = w_o + ci * K;
        for (int k = 0; k < K; ++k) {
            int xi = n - pad + k * dil;
            if (xi >= 0 && xi < L) acc += x_c[xi] * w_c[k];
        }
    }
    if (clamp_unit) acc = fminf(fmaxf(acc, -1.0f), 1.0f);
    y_f32[static_cast<int64_t>(bo) * L + n] = acc;
}

// im2col: packs x [B, Ci, L] into col [B, Ci*K, L] so per-batch GEMM is Y_b [Co, L] = W [Co, Ci*K] @ col_b [Ci*K, L]
__global__ void im2col_1d_batch_kernel(
    const float* __restrict__ x_f32,
    float* __restrict__ col_f32,
    int Ci, int L, int K, int pad, int dil)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(Ci) * K * L;
    if (idx >= total) return;
    const int n  = static_cast<int>(idx % L);
    const int ck = static_cast<int>(idx / L);
    const int k  = ck % K;
    const int ci = ck / K;
    const int b  = blockIdx.y;

    const int xi = n - pad + k * dil;
    float v = 0.0f;
    if (xi >= 0 && xi < L) {
        v = x_f32[(static_cast<int64_t>(b) * Ci + ci) * L + xi];
    }
    col_f32[(static_cast<int64_t>(b) * (Ci * K) + ck) * L + n] = v;
}

__global__ void add_conv1d_bias_clamp_kernel(
    float* __restrict__ y_f32,
    const float* __restrict__ b_f32,
    int Co, int L, bool clamp_unit, int64_t total)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int co = static_cast<int>((idx / L) % Co);
    float v = y_f32[idx] + (b_f32 ? b_f32[co] : 0.0f);
    if (clamp_unit) v = fminf(fmaxf(v, -1.0f), 1.0f);
    y_f32[idx] = v;
}

void launch_audio_conv1d_f32(
    CublasLtFp8Engine& gemm,
    const float* d_x_f32,
    const float* d_w_f32,
    const float* d_b_f32,
    float* d_col_scratch_f32,
    float* d_y_f32,
    int B, int Ci, int Co, int L, int K, int pad, int dil,
    bool clamp_unit,
    cudaStream_t stream)
{
    if (Ci * Co * K <= 4096) {
        dim3 grid((L + 255) / 256, B * Co, 1);
        size_t smem = static_cast<size_t>(Co) * Ci * K * sizeof(float);
        audio_conv1d_direct_kernel<<<grid, 256, smem, stream>>>(
            d_x_f32, d_w_f32, d_b_f32, d_y_f32, B, Ci, Co, L, K, pad, dil, clamp_unit);
        return;
    }

    const int CK = Ci * K;
    if (K == 1 && pad == 0) {
        for (int b = 0; b < B; ++b) {
            gemm.gemm_f32_ex(
                false, false, Co, L, Ci,
                d_w_f32, Ci,
                d_x_f32 + static_cast<int64_t>(b) * Ci * L, L,
                d_y_f32 + static_cast<int64_t>(b) * Co * L, L,
                stream, 1.0f, 0.0f);
        }
    } else {
        const int64_t c_tot = static_cast<int64_t>(CK) * L;
        dim3 grid(static_cast<unsigned int>((c_tot + 255) / 256), B, 1);
        im2col_1d_batch_kernel<<<grid, 256, 0, stream>>>(d_x_f32, d_col_scratch_f32, Ci, L, K, pad, dil);
        for (int b = 0; b < B; ++b) {
            gemm.gemm_f32_ex(
                false, false, Co, L, CK,
                d_w_f32, CK,
                d_col_scratch_f32 + static_cast<int64_t>(b) * CK * L, L,
                d_y_f32 + static_cast<int64_t>(b) * Co * L, L,
                stream, 1.0f, 0.0f);
        }
    }
    if (d_b_f32 || clamp_unit) {
        const int64_t y_tot = static_cast<int64_t>(B) * Co * L;
        add_conv1d_bias_clamp_kernel<<<static_cast<int>((y_tot + 255) / 256), 256, 0, stream>>>(
            d_y_f32, d_b_f32, Co, L, clamp_unit, y_tot);
    }
}

// col2im for ConvTranspose1d: GEMM computes col_b [Co*K, Li] = W^T [Co*K, Ci] @ X_b [Ci, Li]
// Then col2im gathers y_b[co, n] = bias[co] + sum_{k : (n + pad - k) % stride == 0} col_b[co*K + k, (n + pad - k)/stride]
__global__ void col2im_conv_transpose1d_kernel(
    const float* __restrict__ col_f32, // [B, Co*K, Li]
    const float* __restrict__ b_f32,   // [Co]
    float* __restrict__ y_f32,         // [B, Co, Lo]
    int Co, int Li, int Lo, int K, int stride, int pad)
{
    const int n  = blockIdx.x * blockDim.x + threadIdx.x;
    const int bo = blockIdx.y; // 0 .. B*Co - 1
    if (n >= Lo) return;
    const int b  = bo / Co;
    const int co = bo % Co;

    float acc = b_f32 ? b_f32[co] : 0.0f;
    const float* col_bo = col_f32 + (static_cast<int64_t>(b) * (Co * K) + co * K) * Li;
    for (int k = 0; k < K; ++k) {
        int num = n + pad - k;
        if (num >= 0 && (num % stride) == 0) {
            int li = num / stride;
            if (li < Li) acc += col_bo[static_cast<int64_t>(k) * Li + li];
        }
    }
    y_f32[static_cast<int64_t>(bo) * Lo + n] = acc;
}

void launch_audio_conv_transpose1d_f32(
    CublasLtFp8Engine& gemm,
    const float* d_x_f32,
    const float* d_w_f32,
    const float* d_b_f32,
    float* d_col_scratch_f32,
    float* d_y_f32,
    int B, int Ci, int Co, int Li, int K, int stride, int pad,
    cudaStream_t stream)
{
    const int Lo = Li * stride;
    const int CoK = Co * K;
    for (int b = 0; b < B; ++b) {
        // W is [Ci, Co*K] row-major -> W^T [Co*K, Ci] @ X_b [Ci, Li] -> col_b [Co*K, Li]
        gemm.gemm_f32_ex(
            true, false, CoK, Li, Ci,
            d_w_f32, CoK,
            d_x_f32 + static_cast<int64_t>(b) * Ci * Li, Li,
            d_col_scratch_f32 + static_cast<int64_t>(b) * CoK * Li, Li,
            stream, 1.0f, 0.0f);
    }
    dim3 grid((Lo + 255) / 256, B * Co, 1);
    col2im_conv_transpose1d_kernel<<<grid, 256, 0, stream>>>(
        d_col_scratch_f32, d_b_f32, d_y_f32, Co, Li, Lo, K, stride, pad);
}

__global__ void audio_add_scale_f32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
    float scale, int64_t n)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = a[idx] + (b ? b[idx] : 0.0f);
    out[idx] = v * scale;
}

void launch_audio_add_scale_f32(
    const float* d_a_f32, const float* d_b_f32, float* d_out_f32,
    float scale, int64_t n, cudaStream_t stream)
{
    audio_add_scale_f32_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        d_a_f32, d_b_f32, d_out_f32, scale, n);
}

} // namespace ominix::h3
