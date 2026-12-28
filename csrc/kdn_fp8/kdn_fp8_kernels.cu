// SM120 Native Polymorphic KDN Cache BF16 <-> FP8 (E4M3 + Block-64 FP32 Scale) Kernel & Microbenchmark
// Part of OminiX-Cuda-ops Phase 1 Step 1.1: Unified Polymorphic FP8 3-Tier / Distributed KDN Base.
// Zero framework dependency (pure CUDA C++17 + native cuda_fp8.h / cuda_bf16.h on Blackwell SM120).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ominix::kdn_fp8 {

constexpr int kBlockElems = 64;
constexpr float kFp8E4m3Max = 448.0f;

// 2 warps (64 threads) per CUDA block, 4 blocks of 64 elements per CTA (256 elems/CTA)
__global__ void pack_bf16_to_fp8_e4m3_block64_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_storage_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int64_t total_elems) {
    const int64_t group_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x; // 0..63 (2 warps)
    const int64_t idx = group_id * kBlockElems + lane;
    const int64_t num_groups = (total_elems + kBlockElems - 1) / kBlockElems;
    if (group_id >= num_groups) return;

    __shared__ float warp_max[4][2]; // [blockDim.y <= 4][2 warps]

    float val = (idx < total_elems) ? __bfloat162float(src[idx]) : 0.0f;
    float aval = fabsf(val);

    // Intra-warp reduction across 32 lanes
    const int sub_lane = lane & 31;
    const int warp_id = lane >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        aval = fmaxf(aval, __shfl_xor_sync(0xffffffffu, aval, offset));
    }
    if (sub_lane == 0) {
        warp_max[threadIdx.y][warp_id] = aval;
    }
    __syncthreads();

    const float amax = fmaxf(warp_max[threadIdx.y][0], warp_max[threadIdx.y][1]);
    const float scale = (amax > 0.0f) ? (amax / kFp8E4m3Max) : 1.0f;
    if (lane == 0) {
        dst_scales[group_id] = scale;
    }
    if (idx < total_elems) {
        const float scaled = fminf(fmaxf(val / scale, -kFp8E4m3Max), kFp8E4m3Max);
        dst_fp8[idx] = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void unpack_fp8_e4m3_block64_to_bf16_kernel(
    const __nv_fp8_storage_t* __restrict__ src_fp8,
    const float* __restrict__ src_scales,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const float scale = src_scales[idx / kBlockElems];
    const half h = __nv_cvt_fp8_to_halfraw(src_fp8[idx], __NV_E4M3);
    const float restored = __half2float(h) * scale;
    dst_bf16[idx] = __float2bfloat16(restored);
}

extern "C" cudaError_t ominix_kdn_pack_bf16_to_fp8_e4m3(
    const void* src_bf16,
    void* dst_fp8,
    float* dst_scales,
    int64_t total_elems,
    cudaStream_t stream) {
    const int64_t num_groups = (total_elems + kBlockElems - 1) / kBlockElems;
    dim3 block(64, 4, 1);
    dim3 grid(static_cast<unsigned int>((num_groups + 3) / 4), 1, 1);
    pack_bf16_to_fp8_e4m3_block64_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_fp8_storage_t*>(dst_fp8),
        dst_scales,
        total_elems);
    return cudaGetLastError();
}

extern "C" cudaError_t ominix_kdn_unpack_fp8_e4m3_to_bf16(
    const void* src_fp8,
    const float* src_scales,
    void* dst_bf16,
    int64_t total_elems,
    cudaStream_t stream) {
    const int threads = 256;
    const int blocks = static_cast<int>((total_elems + threads - 1) / threads);
    unpack_fp8_e4m3_block64_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_fp8_storage_t*>(src_fp8),
        src_scales,
        static_cast<__nv_bfloat16*>(dst_bf16),
        total_elems);
    return cudaGetLastError();
}

} // namespace ominix::kdn_fp8

#ifdef OMINIX_KDN_FP8_BENCH_MAIN
#define CHECK_CUDA(expr)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (expr);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

int main() {
    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("[kdn_fp8_sm120] visible_gpus=%d gpu0='%s' sm=%d.%d vram_gib=%.2f\n",
                dev_count, prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    // Benchmark 64M elements (128 MiB BF16 -> 64 MiB FP8 + 4 MiB scale, matching Image21/H3/DS4F KDN chunks)
    const int64_t n = 64LL * 1024LL * 1024LL;
    const int64_t n_groups = n / ominix::kdn_fp8::kBlockElems;
    std::vector<__nv_bfloat16> h_in(n), h_out(n);
    for (int64_t i = 0; i < n; ++i) {
        float v = std::sin(static_cast<float>(i % 4093) * 0.013f) * 9.5f +
                  std::cos(static_cast<float>(i % 1021) * 0.031f) * 2.4f;
        h_in[i] = __float2bfloat16(v);
    }

    __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
    __nv_fp8_storage_t* d_fp8 = nullptr;
    float* d_scales = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, n * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, n * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_fp8, n * sizeof(__nv_fp8_storage_t)));
    CHECK_CUDA(cudaMalloc(&d_scales, n_groups * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Warmup
    for (int i = 0; i < 5; ++i) {
        CHECK_CUDA(ominix::kdn_fp8::ominix_kdn_pack_bf16_to_fp8_e4m3(d_in, d_fp8, d_scales, n, 0));
        CHECK_CUDA(ominix::kdn_fp8::ominix_kdn_unpack_fp8_e4m3_to_bf16(d_fp8, d_scales, d_out, n, 0));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1, ev2;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventCreate(&ev2));

    const int iters = 40;
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(ominix::kdn_fp8::ominix_kdn_pack_bf16_to_fp8_e4m3(d_in, d_fp8, d_scales, n, 0));
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(ominix::kdn_fp8::ominix_kdn_unpack_fp8_e4m3_to_bf16(d_fp8, d_scales, d_out, n, 0));
    }
    CHECK_CUDA(cudaEventRecord(ev2));
    CHECK_CUDA(cudaEventSynchronize(ev2));

    float pack_ms = 0.0f, unpack_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&pack_ms, ev0, ev1));
    CHECK_CUDA(cudaEventElapsedTime(&unpack_ms, ev1, ev2));
    pack_ms /= iters;
    unpack_ms /= iters;

    const double pack_bytes = static_cast<double>(n) * (2.0 + 1.0) + static_cast<double>(n_groups) * 4.0;
    const double pack_gbps = (pack_bytes / 1e9) / (pack_ms / 1e3);
    const double unpack_gbps = (pack_bytes / 1e9) / (unpack_ms / 1e3);

    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int64_t i = 0; i < 1048576; ++i) {
        double a = __bfloat162float(h_in[i]);
        double b = __bfloat162float(h_out[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    std::printf("[kdn_fp8_sm120] pack=%.3f ms (%.1f GB/s) unpack=%.3f ms (%.1f GB/s) cosine=%.6f\n",
                pack_ms, pack_gbps, unpack_ms, unpack_gbps, cos_sim);
    if (cos_sim < 0.999) {
        std::fprintf(stderr, "FAIL: cosine %.6f < 0.999\n", cos_sim);
        return 2;
    }
    std::printf("[kdn_fp8_sm120] PASS\n");
    return 0;
}
#endif
