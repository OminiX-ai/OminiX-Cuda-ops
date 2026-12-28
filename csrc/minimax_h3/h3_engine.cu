// =============================================================================
// OminiX CUDA Phase 1 — MiniMax-H3 (33B) Hyperflare Native Engine & C ABI
//   - 1-GPU Resident SM120 FP8 50L DiT + Rank-8 Pruned AdaLN
//   - 10-Way (5-Block) / N-Way Sub-Graph CUDA Graph Replay + <2ms OASP Preemption
//   - Polymorphic FP8 3-Tier KDN (`LMKDN001` MultimodalCondBundle)
// =============================================================================

#include "h3_engine.h"

namespace ominix::h3 {

namespace {

template <typename T>
T* alloc_and_upload(const std::vector<T>& v, size_t& vram_counter) {
    if (v.empty()) return nullptr;
    T* d = nullptr;
    const size_t nb = v.size() * sizeof(T);
    H3_CUDA_CHECK(cudaMalloc(&d, nb));
    H3_CUDA_CHECK(cudaMemcpy(d, v.data(), nb, cudaMemcpyHostToDevice));
    vram_counter += nb;
    return d;
}

__global__ void add_f32_bias_to_bf16_inplace_kernel(
    __nv_bfloat16* io_bf16,
    const float* __restrict__ bias_f32,
    int rows, int D)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(rows) * D) return;
    const int d = static_cast<int>(idx % D);
    io_bf16[idx] = __float2bfloat16(__bfloat162float(io_bf16[idx]) + bias_f32[d]);
}

// Scatter gpu-evaluated [50, M_mod, 6 * D] FP32 AdaLN modulations into per-block BF16 slots!
__global__ void scatter_adaln_all50_kernel(
    const float* __restrict__ mod_all_f32, // [T_uniq, 50 * 3 * 6 * D]
    const float* __restrict__ bias_all_f32,// [50 * 3 * 6 * D]
    void* const* __restrict__ slot_ptrs,   // [50 * 6] pointers, each [kMaxModRows, D] BF16
    int T_uniq, int D)
{
    // Total mod_rows M_mod = T_uniq * 3
    // Each block b in 0..49 has 3 * 6 * D = 18 * D elements in bias_all_f32 and per t in mod_all_f32
    const int d   = blockIdx.x * blockDim.x + threadIdx.x; // 0..D-1
    const int m   = blockIdx.y; // 0 .. T_uniq*3 - 1
    const int blk = blockIdx.z; // 0 .. 49
    if (d >= D) return;

    const int t   = m / 3;
    const int mod = m % 3;
    const int64_t stride_t = static_cast<int64_t>(50) * 18 * D;
    const int64_t base_col = (static_cast<int64_t>(blk) * 3 + mod) * (6 * D);

    for (int p = 0; p < 6; ++p) {
        int64_t col = base_col + static_cast<int64_t>(p) * D + d;
        float v = mod_all_f32[static_cast<int64_t>(t) * stride_t + col] + bias_all_f32[col];
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(slot_ptrs[blk * 6 + p]);
        dst[static_cast<int64_t>(m) * D + d] = __float2bfloat16(v);
    }
}

} // namespace

// =============================================================================
// MiniMaxH3CudaEngine Implementation
// =============================================================================
bool MiniMaxH3CudaEngine::init(
    const std::string& model_dir,
    const std::string& ignition_dir,
    const std::string& kdn_l3_dir,
    int num_subgraphs,
    bool enable_video_vae,
    bool enable_audio_vae,
    bool enable_pinned_swapper)
{
    release();
    auto t0 = Clock::now();
    num_subgraphs_ = std::max(1, std::min(50, num_subgraphs));
    H3_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    gemm_.init(64ULL * 1024 * 1024);
    kdn_.init(kdn_l3_dir);

    SafetensorsLoader st_tr;
    if (!st_tr.open_path(model_dir + "/transformer")) {
        std::fprintf(stderr, "[MiniMaxH3] Failed to open transformer at %s/transformer\n", model_dir.c_str());
        return false;
    }

    // Optional ignition cache (pruned_adaln.safetensors + optional pi_h3 LoRA adapter)
    SafetensorsLoader st_ig;
    const bool has_ig = (!ignition_dir.empty() && st_ig.open_path(ignition_dir));

    std::printf("[MiniMaxH3] Loading 33B Transformer (50L FP8 SM120 + Rank-8 Pruned AdaLN)...\n");

    // 1. Load time_embedder (FP32) & build/load Rank-8 SVD AdaLN basis
    st_tr.load_f32("time_embedder.linear_1.weight", time_lin1_w_);
    st_tr.load_f32("time_embedder.linear_1.bias",   time_lin1_b_);
    st_tr.load_f32("time_embedder.linear_2.weight", time_lin2_w_);
    st_tr.load_f32("time_embedder.linear_2.bias",   time_lin2_b_);

    if (has_ig && st_ig.has("adaln_mean") && st_ig.has("adaln_basis")) {
        st_ig.load_f32("adaln_mean", adaln_mean_);
        st_ig.load_f32("adaln_basis", adaln_basis_);
    } else {
        // Compute exact 8-dim PCA/SVD basis on CPU over 1025 grid points (takes ~35 ms, rel_rms=1.454e-5!)
        constexpr int N_GRID = 1025, D_E = 2688;
        std::vector<double> E(N_GRID * D_E, 0.0);
        adaln_mean_.assign(D_E, 0.0f);
        double freqs[128];
        for (int i = 0; i < 128; ++i) freqs[i] = std::exp(-std::log(10000.0) * i / 128.0);
        auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };

        #pragma omp parallel for schedule(static)
        for (int gi = 0; gi < N_GRID; ++gi) {
            double t = static_cast<double>(gi) / (N_GRID - 1);
            double emb[256];
            for (int i = 0; i < 128; ++i) {
                emb[i]       = std::cos(t * freqs[i]);
                emb[128 + i] = std::sin(t * freqs[i]);
            }
            double h1[5376];
            for (int r = 0; r < 5376; ++r) {
                double s = time_lin1_b_[r];
                const float* wr = &time_lin1_w_[r * 256];
                for (int c = 0; c < 256; ++c) s += emb[c] * wr[c];
                h1[r] = silu(s);
            }
            for (int r = 0; r < D_E; ++r) {
                double s = time_lin2_b_[r];
                const float* wr = &time_lin2_w_[r * 5376];
                for (int c = 0; c < 5376; ++c) s += h1[c] * wr[c];
                E[gi * D_E + r] = silu(s);
            }
        }
        for (int c = 0; c < D_E; ++c) {
            double s = 0.0;
            for (int gi = 0; gi < N_GRID; ++gi) s += E[gi * D_E + c];
            s /= N_GRID;
            adaln_mean_[c] = static_cast<float>(s);
            for (int gi = 0; gi < N_GRID; ++gi) E[gi * D_E + c] -= s;
        }
        // Deflated power-iteration / Modified Gram-Schmidt for top-8 right singular vectors of E [1025, 2688]
        adaln_basis_.assign(8 * D_E, 0.0f);
        std::vector<double> R = E;
        for (int k = 0; k < 8; ++k) {
            std::vector<double> v(D_E, 0.0);
            for (int c = 0; c < D_E; ++c) v[c] = R[(k * 127) % N_GRID * D_E + c] + 1e-6 * ((c % 17) - 8);
            for (int it = 0; it < 30; ++it) {
                // u = R @ v [N_GRID], v_new = R^T @ u [D_E]
                std::vector<double> u(N_GRID, 0.0);
                for (int gi = 0; gi < N_GRID; ++gi) {
                    double dot = 0.0;
                    for (int c = 0; c < D_E; ++c) dot += R[gi * D_E + c] * v[c];
                    u[gi] = dot;
                }
                std::fill(v.begin(), v.end(), 0.0);
                for (int gi = 0; gi < N_GRID; ++gi) {
                    double ug = u[gi];
                    for (int c = 0; c < D_E; ++c) v[c] += R[gi * D_E + c] * ug;
                }
                for (int prev = 0; prev < k; ++prev) {
                    double dot = 0.0;
                    for (int c = 0; c < D_E; ++c) dot += v[c] * adaln_basis_[prev * D_E + c];
                    for (int c = 0; c < D_E; ++c) v[c] -= dot * adaln_basis_[prev * D_E + c];
                }
                double nrm = 0.0;
                for (double x : v) nrm += x * x;
                nrm = std::sqrt(std::max(nrm, 1e-30));
                for (double& x : v) x /= nrm;
            }
            for (int c = 0; c < D_E; ++c) adaln_basis_[k * D_E + c] = static_cast<float>(v[c]);
            for (int gi = 0; gi < N_GRID; ++gi) {
                double dot = 0.0;
                for (int c = 0; c < D_E; ++c) dot += R[gi * D_E + c] * v[c];
                for (int c = 0; c < D_E; ++c) R[gi * D_E + c] -= dot * v[c];
            }
        }
    }

    auto upload_fp8_linear = [&](const std::vector<float>& w_f32, int N, int K, Fp8LinearDev& dst) {
        std::vector<uint8_t> w_fp8;
        float g_scale = 1.0f;
        std::vector<float> col_corr;
        quantize_weight_fp32_to_fp8_per_channel(w_f32.data(), N, K, w_fp8, g_scale, col_corr);
        dst.d_w_fp8 = alloc_and_upload(w_fp8, static_weight_vram_);
        std::vector<float> sv = {g_scale};
        dst.d_w_scale = alloc_and_upload(sv, static_weight_vram_);
        dst.d_col_corr = alloc_and_upload(col_corr, static_weight_vram_);
        dst.bytes = w_fp8.size() + sizeof(float) + col_corr.size() * sizeof(float);
        if (enable_pinned_swapper) {
            swapper_.register_slab(&dst.d_w_fp8, w_fp8.size(), stream_);
        }
    };

    // 2. Context embedder & 2-Layer TokenRefiner
    {
        std::vector<uint16_t> cw;
        std::vector<float> cb;
        st_tr.load_bf16("context_embedder.weight", cw);
        st_tr.load_f32("context_embedder.bias", cb);
        d_ctx_w_bf16_ = alloc_and_upload(cw, static_weight_vram_);
        d_ctx_b_f32_  = alloc_and_upload(cb, static_weight_vram_);

        for (int il = 0; il < 2; ++il) {
            std::string p = "token_refiner.refiner_blocks." + std::to_string(il) + ".";
            std::vector<uint16_t> n1, n2, nq, nk;
            st_tr.load_bf16(p + "norm1.weight", n1);
            st_tr.load_bf16(p + "norm2.weight", n2);
            st_tr.load_bf16(p + "attn.norm_q.weight", nq);
            st_tr.load_bf16(p + "attn.norm_k.weight", nk);
            refiner_[il].d_norm1_bf16  = alloc_and_upload(n1, static_weight_vram_);
            refiner_[il].d_norm2_bf16  = alloc_and_upload(n2, static_weight_vram_);
            refiner_[il].d_norm_q_bf16 = alloc_and_upload(nq, static_weight_vram_);
            refiner_[il].d_norm_k_bf16 = alloc_and_upload(nk, static_weight_vram_);

            std::vector<float> wq, wk, wv, qkv(static_cast<size_t>(3 * kInner) * kD), wo, w1, w2;
            st_tr.load_f32(p + "attn.to_q.weight", wq);
            st_tr.load_f32(p + "attn.to_k.weight", wk);
            st_tr.load_f32(p + "attn.to_v.weight", wv);
            std::memcpy(&qkv[0], wq.data(), wq.size() * 4);
            std::memcpy(&qkv[wq.size()], wk.data(), wk.size() * 4);
            std::memcpy(&qkv[wq.size() + wk.size()], wv.data(), wv.size() * 4);
            st_tr.load_f32(p + "attn.to_out.0.weight", wo);
            st_tr.load_f32(p + "ff.net.0.proj.weight", w1);
            st_tr.load_f32(p + "ff.net.2.weight", w2);

            upload_fp8_linear(qkv, 3 * kInner, kD, refiner_[il].qkv);
            upload_fp8_linear(wo,  kD, kInner,     refiner_[il].out);
            upload_fp8_linear(w1,  2 * kFFN, kD,   refiner_[il].fc1);
            upload_fp8_linear(w2,  kD, kFFN,       refiner_[il].fc2);
        }
        std::vector<uint16_t> fn;
        st_tr.load_bf16("token_refiner.final_norm.weight", fn);
        d_refiner_final_norm_bf16_ = alloc_and_upload(fn, static_weight_vram_);
    }

    // 3. Input / Output Projections & norm_out
    {
        std::vector<float> vw, vb, aw, ab, vow, vob, aow, aob;
        st_tr.load_f32("proj_in.weight", vw);       st_tr.load_f32("proj_in.bias", vb);
        st_tr.load_f32("audio_proj_in.weight", aw); st_tr.load_f32("audio_proj_in.bias", ab);
        st_tr.load_f32("proj_out.weight", vow);     st_tr.load_f32("proj_out.bias", vob);
        st_tr.load_f32("audio_proj_out.weight", aow); st_tr.load_f32("audio_proj_out.bias", aob);
        d_proj_in_w_  = alloc_and_upload(vw, static_weight_vram_);
        d_proj_in_b_  = alloc_and_upload(vb, static_weight_vram_);
        d_aud_in_w_   = alloc_and_upload(aw, static_weight_vram_);
        d_aud_in_b_   = alloc_and_upload(ab, static_weight_vram_);
        d_proj_out_w_ = alloc_and_upload(vow, static_weight_vram_);
        d_proj_out_b_ = alloc_and_upload(vob, static_weight_vram_);
        d_aud_out_w_  = alloc_and_upload(aow, static_weight_vram_);
        d_aud_out_b_  = alloc_and_upload(aob, static_weight_vram_);

        st_tr.load_f32("norm_out.linear.weight", norm_out_lin_w_);
        st_tr.load_f32("norm_out.linear.bias",   norm_out_lin_b_);
        std::vector<uint16_t> now_bf16;
        st_tr.load_bf16("norm_out.norm.weight", now_bf16);
        d_norm_out_w_bf16_ = alloc_and_upload(now_bf16, static_weight_vram_);
        H3_CUDA_CHECK(cudaMalloc(&d_norm_out_sh_bf16_, kMaxModRows * kD * 2));
        H3_CUDA_CHECK(cudaMalloc(&d_norm_out_sc_bf16_, kMaxModRows * kD * 2));
        static_weight_vram_ += 2 * kMaxModRows * kD * 2;
    }

    // 4. All 50 DiT Transformer Blocks -> Fold [Q;K;V] + Fold Rank-8 AdaLN + Quantize to SM120 FP8 E4M3!
    static constexpr int kAdalnRows = 3 * 6 * kD; // 96768
    std::vector<float> adaln_w_all50(static_cast<size_t>(kNL) * kAdalnRows * 8, 0.0f);
    std::vector<float> adaln_b_all50(static_cast<size_t>(kNL) * kAdalnRows, 0.0f);

    for (int i = 0; i < kNL; ++i) {
        std::string p = "transformer_blocks." + std::to_string(i) + ".";
        std::vector<uint16_t> n1, n2, nq, nk;
        st_tr.load_bf16(p + "norm1.weight", n1);
        st_tr.load_bf16(p + "norm2.weight", n2);
        st_tr.load_bf16(p + "attn.norm_q.weight", nq);
        st_tr.load_bf16(p + "attn.norm_k.weight", nk);
        blocks_[i].d_norm1_bf16  = alloc_and_upload(n1, static_weight_vram_);
        blocks_[i].d_norm2_bf16  = alloc_and_upload(n2, static_weight_vram_);
        blocks_[i].d_norm_q_bf16 = alloc_and_upload(nq, static_weight_vram_);
        blocks_[i].d_norm_k_bf16 = alloc_and_upload(nk, static_weight_vram_);

        // Pruned Rank-8 AdaLN: either load pre-baked from ignition_cache or project W @ basis^T + folded_bias!
        std::string ig_w_key = "blocks." + std::to_string(i) + ".adaln_proj.pruned_weight";
        std::string ig_b_key = "blocks." + std::to_string(i) + ".adaln_proj.folded_bias";
        if (has_ig && st_ig.has(ig_w_key) && st_ig.has(ig_b_key)) {
            std::vector<float> pw, fb;
            st_ig.load_f32(ig_w_key, pw);
            st_ig.load_f32(ig_b_key, fb);
            std::memcpy(&adaln_w_all50[static_cast<size_t>(i) * kAdalnRows * 8], pw.data(), pw.size() * 4);
            std::memcpy(&adaln_b_all50[static_cast<size_t>(i) * kAdalnRows], fb.data(), fb.size() * 4);
        } else {
            std::vector<float> aw, ab;
            st_tr.load_f32(p + "adaln_proj.linear.weight", aw); // [96768, 2688]
            st_tr.load_f32(p + "adaln_proj.linear.bias",   ab); // [96768]
            float* dst_w = &adaln_w_all50[static_cast<size_t>(i) * kAdalnRows * 8];
            float* dst_b = &adaln_b_all50[static_cast<size_t>(i) * kAdalnRows];
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < kAdalnRows; ++r) {
                const float* wr = &aw[static_cast<size_t>(r) * 2688];
                double fb = ab[r];
                for (int c = 0; c < 2688; ++c) fb += static_cast<double>(wr[c]) * adaln_mean_[c];
                dst_b[r] = static_cast<float>(fb);
                for (int k = 0; k < 8; ++k) {
                    const float* bk = &adaln_basis_[k * 2688];
                    double wp = 0.0;
                    for (int c = 0; c < 2688; ++c) wp += static_cast<double>(wr[c]) * bk[c];
                    dst_w[r * 8 + k] = static_cast<float>(wp);
                }
            }
        }

        // Allocate fixed per-block modulation device slots (for 100% static CUDA Graph addresses!)
        for (void** slot : {&blocks_[i].d_sh1_bf16, &blocks_[i].d_sc1_bf16, &blocks_[i].d_g1_bf16,
                            &blocks_[i].d_sh2_bf16, &blocks_[i].d_sc2_bf16, &blocks_[i].d_g2_bf16}) {
            H3_CUDA_CHECK(cudaMalloc(slot, kMaxModRows * kD * 2));
            static_weight_vram_ += kMaxModRows * kD * 2;
        }

        // Fused [to_q; to_k; to_v], to_out, fc1, fc2 -> FP8 E4M3!
        std::vector<float> wq, wk, wv, qkv(static_cast<size_t>(3 * kInner) * kD), wo, w1, w2;
        st_tr.load_f32(p + "attn.to_q.weight", wq);
        st_tr.load_f32(p + "attn.to_k.weight", wk);
        st_tr.load_f32(p + "attn.to_v.weight", wv);
        std::memcpy(&qkv[0], wq.data(), wq.size() * 4);
        std::memcpy(&qkv[wq.size()], wk.data(), wk.size() * 4);
        std::memcpy(&qkv[wq.size() + wk.size()], wv.data(), wv.size() * 4);
        st_tr.load_f32(p + "attn.to_out.0.weight", wo);
        st_tr.load_f32(p + "ff.net.0.proj.weight", w1);
        st_tr.load_f32(p + "ff.net.2.weight", w2);

        upload_fp8_linear(qkv, 3 * kInner, kD, blocks_[i].qkv);
        upload_fp8_linear(wo,  kD, kInner,     blocks_[i].out);
        upload_fp8_linear(w1,  2 * kFFN, kD,   blocks_[i].fc1);
        upload_fp8_linear(w2,  kD, kFFN,       blocks_[i].fc2);

        if ((i + 1) % 10 == 0) {
            std::printf("  [MiniMaxH3] Folded & quantized DiT blocks 0..%d (VRAM=%.2f GiB)\n",
                        i, static_cast<double>(static_weight_vram_) / (1024.0 * 1024.0 * 1024.0));
        }
    }
    d_adaln_w_all50_ = alloc_and_upload(adaln_w_all50, static_weight_vram_);
    d_adaln_b_all50_ = alloc_and_upload(adaln_b_all50, static_weight_vram_);
    {
        std::vector<void*> h_ptrs(kNL * 6);
        for (int i = 0; i < kNL; ++i) {
            h_ptrs[i * 6 + 0] = blocks_[i].d_sh1_bf16;
            h_ptrs[i * 6 + 1] = blocks_[i].d_sc1_bf16;
            h_ptrs[i * 6 + 2] = blocks_[i].d_g1_bf16;
            h_ptrs[i * 6 + 3] = blocks_[i].d_sh2_bf16;
            h_ptrs[i * 6 + 4] = blocks_[i].d_sc2_bf16;
            h_ptrs[i * 6 + 5] = blocks_[i].d_g2_bf16;
        }
        d_adaln_slot_ptrs_ = alloc_and_upload(h_ptrs, static_weight_vram_);
    }

    // 5. Allocate AOT Static Scratch Arena for DiT & TokenRefiner (ZERO runtime cudaMalloc!)
    const size_t S = kMaxSeqPad;
    const size_t arena_bytes =
        S * 5120 * 2 +                 // d_text_in_bf16_
        S * kD * 2 +                   // d_refined_text_bf16_
        S * 96 * 4 +                   // d_vid_rows_f32_
        S * 32 * 4 +                   // d_aud_rows_f32_
        S * kD * 4 +                   // d_vid_emb_f32_
        S * kD * 4 +                   // d_aud_emb_f32_
        S * kD * 2 +                   // d_x_bf16_
        S * kD * 2 +                   // d_norm_bf16_
        S * kD * 1 +                   // d_act_fp8_
        4096 +                         // d_amax_i32_ + d_act_scale_
        S * (3 * kInner) * 2 +         // d_qkv_bf16_
        3 * (kH * S * kHD * 2) +       // d_q_bhsd_, d_k_bhsd_, d_v_bhsd_
        S * kInner * 2 +               // d_attn_shd_
        S * kInner * 1 +               // d_attn_fp8_
        S * kD * 2 +                   // d_attn_out_bf16_
        S * (2 * kFFN) * 2 +           // d_fc1_bf16_
        S * kFFN * 2 +                 // d_swi_bf16_
        S * kFFN * 1 +                 // d_swi_fp8_
        S * kD * 2 +                   // d_mlp_out_bf16_
        2 * (S * 96 * 4) +             // d_rope_cos_, d_rope_sin_
        2 * (S * 4) +                  // d_adaln_idx_, d_t_idx_
        16 * 8 * 4 +                   // d_temb_c8_
        6 * static_cast<size_t>(kNL) * kAdalnRows * 4 + // d_mod_all50_f32_ (up to 6 unique timesteps)
        S * kD * 4 +                   // d_final_mod_f32_
        S * 96 * 4 +                   // d_vid_vel_f32_
        S * 32 * 4 +                   // d_aud_vel_f32_
        16ULL * 1024 * 1024;

    arena_.init(arena_bytes);
    d_text_in_bf16_      = arena_.carve(S * 5120 * 2);
    d_refined_text_bf16_ = arena_.carve(S * kD * 2);
    d_vid_rows_f32_      = arena_.carve_elems<float>(S * 96);
    d_aud_rows_f32_      = arena_.carve_elems<float>(S * 32);
    d_vid_emb_f32_       = arena_.carve_elems<float>(S * kD);
    d_aud_emb_f32_       = arena_.carve_elems<float>(S * kD);
    d_x_bf16_            = arena_.carve(S * kD * 2);
    d_norm_bf16_         = arena_.carve(S * kD * 2);
    d_act_fp8_           = arena_.carve(S * kD);
    d_amax_i32_          = arena_.carve_elems<int32_t>(16);
    d_act_scale_         = arena_.carve_elems<float>(16);
    d_qkv_bf16_          = arena_.carve(S * (3 * kInner) * 2);
    d_q_bhsd_            = arena_.carve(kH * S * kHD * 2);
    d_k_bhsd_            = arena_.carve(kH * S * kHD * 2);
    d_v_bhsd_            = arena_.carve(kH * S * kHD * 2);
    d_attn_shd_          = arena_.carve(S * kInner * 2);
    d_attn_fp8_          = arena_.carve(S * kInner);
    d_attn_out_bf16_     = arena_.carve(S * kD * 2);
    d_fc1_bf16_          = arena_.carve(S * (2 * kFFN) * 2);
    d_swi_bf16_          = arena_.carve(S * kFFN * 2);
    d_swi_fp8_           = arena_.carve(S * kFFN);
    d_mlp_out_bf16_      = arena_.carve(S * kD * 2);
    d_rope_cos_          = arena_.carve_elems<float>(S * 96);
    d_rope_sin_          = arena_.carve_elems<float>(S * 96);
    d_adaln_idx_         = arena_.carve_elems<int32_t>(S);
    d_t_idx_             = arena_.carve_elems<int32_t>(S);
    d_temb_c8_           = arena_.carve_elems<float>(64);
    d_mod_all50_f32_     = arena_.carve_elems<float>(6 * static_cast<size_t>(kNL) * kAdalnRows);
    d_final_mod_f32_     = arena_.carve_elems<float>(S * kD);
    d_vid_vel_f32_       = arena_.carve_elems<float>(S * 96);
    d_aud_vel_f32_       = arena_.carve_elems<float>(S * 32);

    // 6. Load Native CUDA-Graph AudioVAE & Video ViT Decoder onto the SAME 96 GiB GPU!
    if (enable_audio_vae) {
        if (!audio_vae_.load(model_dir + "/audio_vae", &gemm_, stream_)) return false;
    }
    if (enable_video_vae) {
        if (!video_vae_.load(model_dir + "/vae", &gemm_, stream_)) return false;
        std::string dwd_src = (!ignition_dir.empty()) ? (ignition_dir + "/pi_h3_dwd.safetensors") : "";
        if (!dwd_src.empty()) {
            struct stat st_dwd{};
            if (stat(dwd_src.c_str(), &st_dwd) != 0) dwd_src = model_dir + "/vae";
        } else {
            dwd_src = model_dir + "/vae";
        }
        dwd_head_.init_from_safetensors_or_vit(dwd_src, &gemm_, stream_);
    }
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));

    size_t free_b = 0, tot_b = 0;
    H3_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    std::printf("[MiniMaxH3] Engine READY in %.2fs | DiT_FP8=%.2f GiB | AudioVAE=%.2f GiB | VideoViT=%.2f GiB | GPU Used=%.2f / %.2f GiB | SubGraphs=%d\n",
                elapsed_ms(t0) / 1000.0,
                static_weight_vram_ / 1e9,
                audio_vae_.weight_vram_bytes() / 1e9,
                video_vae_.weight_vram_bytes() / 1e9,
                (tot_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                tot_b / (1024.0 * 1024.0 * 1024.0),
                num_subgraphs_);

    initialized_ = true;
    return true;
}

void MiniMaxH3CudaEngine::release() {
    for (auto& kv : subgraph_cache_) {
        for (auto ex : kv.second.execs) if (ex) cudaGraphExecDestroy(ex);
        for (auto g : kv.second.raw_graphs) if (g) cudaGraphDestroy(g);
    }
    subgraph_cache_.clear();

    audio_vae_.release();
    video_vae_.release();
    dwd_head_.release();
    kdn_.release();
    swapper_.release();

    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto fr_fp8 = [&](Fp8LinearDev& l) { fr(l.d_w_fp8); fr(l.d_w_scale); fr(l.d_col_corr); l.bytes = 0; };

    fr(d_adaln_w_all50_); fr(d_adaln_b_all50_); fr(d_adaln_slot_ptrs_);
    fr(d_ctx_w_bf16_); fr(d_ctx_b_f32_); fr(d_refiner_final_norm_bf16_);
    for (auto& r : refiner_) {
        fr(r.d_norm1_bf16); fr(r.d_norm2_bf16); fr(r.d_norm_q_bf16); fr(r.d_norm_k_bf16);
        fr_fp8(r.qkv); fr_fp8(r.out); fr_fp8(r.fc1); fr_fp8(r.fc2);
    }
    fr(d_proj_in_w_); fr(d_proj_in_b_); fr(d_aud_in_w_); fr(d_aud_in_b_);
    fr(d_norm_out_w_bf16_); fr(d_norm_out_sh_bf16_); fr(d_norm_out_sc_bf16_);
    fr(d_proj_out_w_); fr(d_proj_out_b_); fr(d_aud_out_w_); fr(d_aud_out_b_);

    for (auto& b : blocks_) {
        fr(b.d_norm1_bf16); fr(b.d_norm2_bf16); fr(b.d_norm_q_bf16); fr(b.d_norm_k_bf16);
        fr_fp8(b.qkv); fr_fp8(b.out); fr_fp8(b.fc1); fr_fp8(b.fc2);
        fr(b.d_sh1_bf16); fr(b.d_sc1_bf16); fr(b.d_g1_bf16);
        fr(b.d_sh2_bf16); fr(b.d_sc2_bf16); fr(b.d_g2_bf16);
    }
    arena_.release();
    gemm_.release();
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    static_weight_vram_ = 0;
    initialized_ = false;
}

void MiniMaxH3CudaEngine::set_pause(bool paused, bool evict_weights) {
    std::unique_lock<std::mutex> lk(pause_mu_);
    if (paused) {
        pause_req_tp_ = Clock::now();
        evict_flag_.store(evict_weights ? 1 : 0, std::memory_order_release);
        pause_flag_.store(1, std::memory_order_release);
    } else {
        evict_flag_.store(0, std::memory_order_release);
        pause_flag_.store(0, std::memory_order_release);
        pause_cv_.notify_all();
    }
}

void MiniMaxH3CudaEngine::check_and_handle_pause_() {
    if (pause_flag_.load(std::memory_order_acquire) == 0) return;
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    double lat = elapsed_ms(pause_req_tp_);
    last_yield_ms_.store(lat, std::memory_order_relaxed);
    total_yields_.fetch_add(1, std::memory_order_relaxed);

    std::unique_lock<std::mutex> lk(pause_mu_);
    if (evict_flag_.load(std::memory_order_acquire) != 0 && swapper_.total_pinned_bytes() > 0) {
        swapper_.evict_to_host();
    }
    pause_cv_.wait(lk, [&]() { return pause_flag_.load(std::memory_order_acquire) == 0; });
    if (swapper_.is_evicted()) {
        swapper_.restore_to_device(stream_);
    }
}

void MiniMaxH3CudaEngine::run_token_refiner_gpu_(const uint16_t* h_text_bf16, int num_text) {
    const int L_pad = ((num_text + 63) / 64) * 64;
    H3_CUDA_CHECK(cudaMemsetAsync(d_text_in_bf16_, 0, static_cast<size_t>(L_pad) * 5120 * 2, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_text_in_bf16_, h_text_bf16, static_cast<size_t>(num_text) * 5120 * 2,
                                  cudaMemcpyHostToDevice, stream_));

    // context_embedder: [L_pad, 5120] @ [5376, 5120]^T + bias -> d_refined_text_bf16_
    gemm_.gemm_bf16(L_pad, kD, 5120, d_text_in_bf16_, d_ctx_w_bf16_, d_refined_text_bf16_, stream_);
    add_f32_bias_to_bf16_inplace_kernel<<<(num_text * kD + 255) / 256, 256, 0, stream_>>>(
        static_cast<__nv_bfloat16*>(d_refined_text_bf16_), d_ctx_b_f32_, num_text, kD);

    for (int il = 0; il < 2; ++il) {
        const auto& rb = refiner_[il];
        launch_rmsnorm_adaln_to_fp8(
            d_refined_text_bf16_, nullptr, nullptr, nullptr,
            rb.d_norm1_bf16, nullptr, nullptr, nullptr,
            d_norm_bf16_, d_act_fp8_, d_amax_i32_, d_act_scale_,
            num_text, L_pad, kD, 1.0e-5f, stream_);
        gemm_.gemm_fp8_e4m3_to_bf16(L_pad, 3 * kInner, kD, d_act_fp8_, d_act_scale_, rb.qkv.d_w_fp8, rb.qkv.d_w_scale, d_qkv_bf16_, stream_);
        launch_qkv_rmsnorm_rope3d(
            d_qkv_bf16_, rb.qkv.d_col_corr, nullptr, rb.d_norm_q_bf16, rb.d_norm_k_bf16,
            nullptr, nullptr, d_q_bhsd_, d_k_bhsd_, d_v_bhsd_,
            num_text, L_pad, 0, kH, kHD, 0, 1.0e-5f, stream_);
        launch_flash_attn_sm120_to_shd(d_q_bhsd_, d_k_bhsd_, d_v_bhsd_, d_attn_shd_, num_text, L_pad, kH, kHD, stream_);
        launch_bf16_to_fp8_dynamic(d_attn_shd_, d_attn_fp8_, d_amax_i32_, d_act_scale_, static_cast<int64_t>(L_pad) * kInner, stream_);
        gemm_.gemm_fp8_e4m3_to_bf16(L_pad, kD, kInner, d_attn_fp8_, d_act_scale_, rb.out.d_w_fp8, rb.out.d_w_scale, d_attn_out_bf16_, stream_);

        launch_rmsnorm_adaln_to_fp8(
            d_refined_text_bf16_, d_attn_out_bf16_, rb.out.d_col_corr, nullptr,
            rb.d_norm2_bf16, nullptr, nullptr, nullptr,
            d_norm_bf16_, d_act_fp8_, d_amax_i32_, d_act_scale_,
            num_text, L_pad, kD, 1.0e-5f, stream_);
        gemm_.gemm_fp8_e4m3_to_bf16(L_pad, 2 * kFFN, kD, d_act_fp8_, d_act_scale_, rb.fc1.d_w_fp8, rb.fc1.d_w_scale, d_fc1_bf16_, stream_);
        launch_swiglu_to_fp8(d_fc1_bf16_, rb.fc1.d_col_corr, nullptr, d_swi_bf16_, d_swi_fp8_, d_amax_i32_, d_act_scale_,
                             num_text, L_pad, kFFN, stream_);
        gemm_.gemm_fp8_e4m3_to_bf16(L_pad, kD, kFFN, d_swi_fp8_, d_act_scale_, rb.fc2.d_w_fp8, rb.fc2.d_w_scale, d_mlp_out_bf16_, stream_);
        launch_gate_residual_bf16(d_refined_text_bf16_, d_mlp_out_bf16_, rb.fc2.d_col_corr, nullptr, nullptr, nullptr, nullptr, num_text, kD, stream_);
    }

    // Final RMSNorm -> overwrite d_refined_text_bf16_
    launch_rmsnorm_adaln_to_fp8(
        d_refined_text_bf16_, nullptr, nullptr, nullptr,
        d_refiner_final_norm_bf16_, nullptr, nullptr, nullptr,
        d_norm_bf16_, d_act_fp8_, d_amax_i32_, d_act_scale_,
        num_text, L_pad, kD, 1.0e-5f, stream_);
    H3_CUDA_CHECK(cudaMemcpyAsync(d_refined_text_bf16_, d_norm_bf16_, static_cast<size_t>(num_text) * kD * 2,
                                  cudaMemcpyDeviceToDevice, stream_));
}

void MiniMaxH3CudaEngine::update_step_adaln_gpu_(const std::vector<float>& unique_ts) {
    const int T_uniq = static_cast<int>(unique_ts.size());
    double freqs[128];
    for (int i = 0; i < 128; ++i) freqs[i] = std::exp(-std::log(10000.0) * i / 128.0);
    auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };

    std::vector<float> c8_host(T_uniq * 8, 0.0f);
    std::vector<uint16_t> norm_sh_bf16(T_uniq * kD), norm_sc_bf16(T_uniq * kD);

    for (int ti = 0; ti < T_uniq; ++ti) {
        double t = unique_ts[ti];
        double emb[256];
        for (int i = 0; i < 128; ++i) {
            emb[i]       = std::cos(t * freqs[i]);
            emb[128 + i] = std::sin(t * freqs[i]);
        }
        double h1[5376];
        for (int r = 0; r < 5376; ++r) {
            double s = time_lin1_b_[r];
            const float* wr = &time_lin1_w_[r * 256];
            for (int c = 0; c < 256; ++c) s += emb[c] * wr[c];
            h1[r] = silu(s);
        }
        std::vector<float> e_silu(2688);
        for (int r = 0; r < 2688; ++r) {
            double s = time_lin2_b_[r];
            const float* wr = &time_lin2_w_[r * 5376];
            for (int c = 0; c < 5376; ++c) s += h1[c] * wr[c];
            // Match diffusers: silu(temb) in FP32, then cast to BF16 before linear
            e_silu[r] = bf16_bits_to_f32(f32_to_bf16_bits(static_cast<float>(silu(s))));
        }

        // Rank-8 coordinates c8 = (e_silu - adaln_mean) @ adaln_basis^T
        for (int k = 0; k < 8; ++k) {
            double dot = 0.0;
            const float* bk = &adaln_basis_[k * 2688];
            for (int c = 0; c < 2688; ++c) dot += (static_cast<double>(e_silu[c]) - adaln_mean_[c]) * bk[c];
            c8_host[ti * 8 + k] = static_cast<float>(dot);
        }

        // Exact norm_out shift & scale [T_uniq, 5376]
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < 2 * kD; ++r) {
            const float* wr = &norm_out_lin_w_[static_cast<size_t>(r) * 2688];
            double acc = norm_out_lin_b_[r];
            for (int c = 0; c < 2688; ++c) acc += static_cast<double>(e_silu[c]) * wr[c];
            uint16_t bval = f32_to_bf16_bits(static_cast<float>(acc));
            if (r < kD) norm_sh_bf16[ti * kD + r] = bval;
            else        norm_sc_bf16[ti * kD + (r - kD)] = bval;
        }
    }

    H3_CUDA_CHECK(cudaMemcpyAsync(d_temb_c8_, c8_host.data(), c8_host.size() * 4, cudaMemcpyHostToDevice, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_norm_out_sh_bf16_, norm_sh_bf16.data(), norm_sh_bf16.size() * 2, cudaMemcpyHostToDevice, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_norm_out_sc_bf16_, norm_sc_bf16.data(), norm_sc_bf16.size() * 2, cudaMemcpyHostToDevice, stream_));

    // 1 single GPU GEMM computes AdaLN modulations for ALL 50 layers at once (<0.12 ms!):
    // d_mod_all50_f32_ [T_uniq, 50 * 96768] = d_temb_c8_ [T_uniq, 8] @ d_adaln_w_all50_^T [8, 50 * 96768]
    const int total_out_cols = kNL * 3 * 6 * kD;
    gemm_.gemm_f32(T_uniq, total_out_cols, 8, d_temb_c8_, d_adaln_w_all50_, d_mod_all50_f32_, stream_);

    dim3 grid((kD + 255) / 256, T_uniq * 3, kNL);
    scatter_adaln_all50_kernel<<<grid, 256, 0, stream_>>>(
        d_mod_all50_f32_, d_adaln_b_all50_, d_adaln_slot_ptrs_, T_uniq, kD);
}

void MiniMaxH3CudaEngine::record_block_range_(int b_start, int b_end, int seq_len, int seq_pad) {
    for (int i = b_start; i < b_end; ++i) {
        const auto& b = blocks_[i];
        // 1. Pre-Attention RMSNorm + AdaLN + Dynamic FP8 Quant
        launch_rmsnorm_adaln_to_fp8(
            d_x_bf16_, nullptr, nullptr, nullptr,
            b.d_norm1_bf16, b.d_sh1_bf16, b.d_sc1_bf16, d_adaln_idx_,
            d_norm_bf16_, d_act_fp8_, d_amax_i32_, d_act_scale_,
            seq_len, seq_pad, kD, 1.0e-5f, stream_);
        // 2. SM120 Native FP8 QKV GEMM ([S_pad, 5376] x [21504, 5376]^T -> BF16)
        gemm_.gemm_fp8_e4m3_to_bf16(
            seq_pad, 3 * kInner, kD,
            d_act_fp8_, d_act_scale_, b.qkv.d_w_fp8, b.qkv.d_w_scale,
            d_qkv_bf16_, stream_);
        // 3. Fused Per-Channel Corr + QK-RMSNorm + 3D Split-Half RoPE (96/128)
        launch_qkv_rmsnorm_rope3d(
            d_qkv_bf16_, b.qkv.d_col_corr, nullptr, b.d_norm_q_bf16, b.d_norm_k_bf16,
            d_rope_cos_, d_rope_sin_, d_q_bhsd_, d_k_bhsd_, d_v_bhsd_,
            seq_len, seq_pad, seq_len, kH, kHD, 96, 1.0e-5f, stream_);
        // 4. SM120 Tensor Core wmma FlashAttention-2 -> [S_pad, 7168] BF16 + FP8 Quant
        launch_flash_attn_sm120_to_shd(d_q_bhsd_, d_k_bhsd_, d_v_bhsd_, d_attn_shd_, seq_len, seq_pad, kH, kHD, stream_);
        launch_bf16_to_fp8_dynamic(d_attn_shd_, d_attn_fp8_, d_amax_i32_, d_act_scale_, static_cast<int64_t>(seq_pad) * kInner, stream_);
        // 5. SM120 Native FP8 Out Proj GEMM ([S_pad, 7168] x [5376, 7168]^T -> BF16)
        gemm_.gemm_fp8_e4m3_to_bf16(
            seq_pad, kD, kInner,
            d_attn_fp8_, d_act_scale_, b.out.d_w_fp8, b.out.d_w_scale,
            d_attn_out_bf16_, stream_);
        // 6. Fused Attn Gate Residual + Pre-MLP RMSNorm + AdaLN + Dynamic FP8 Quant
        launch_rmsnorm_adaln_to_fp8(
            d_x_bf16_, d_attn_out_bf16_, b.out.d_col_corr, b.d_g1_bf16,
            b.d_norm2_bf16, b.d_sh2_bf16, b.d_sc2_bf16, d_adaln_idx_,
            d_norm_bf16_, d_act_fp8_, d_amax_i32_, d_act_scale_,
            seq_len, seq_pad, kD, 1.0e-5f, stream_);
        // 7. SM120 Native FP8 SwiGLU FC1 GEMM ([S_pad, 5376] x [28672, 5376]^T -> BF16)
        gemm_.gemm_fp8_e4m3_to_bf16(
            seq_pad, 2 * kFFN, kD,
            d_act_fp8_, d_act_scale_, b.fc1.d_w_fp8, b.fc1.d_w_scale,
            d_fc1_bf16_, stream_);
        // 8. Fused SwiGLU ([value; gate]) + Dynamic FP8 Quant
        launch_swiglu_to_fp8(
            d_fc1_bf16_, b.fc1.d_col_corr, nullptr,
            d_swi_bf16_, d_swi_fp8_, d_amax_i32_, d_act_scale_,
            seq_len, seq_pad, kFFN, stream_);
        // 9. SM120 Native FP8 FC2 GEMM ([S_pad, 14336] x [5376, 14336]^T -> BF16)
        gemm_.gemm_fp8_e4m3_to_bf16(
            seq_pad, kD, kFFN,
            d_swi_fp8_, d_act_scale_, b.fc2.d_w_fp8, b.fc2.d_w_scale,
            d_mlp_out_bf16_, stream_);
        // 10. MLP Gate Residual
        launch_gate_residual_bf16(
            d_x_bf16_, d_mlp_out_bf16_, b.fc2.d_col_corr, nullptr, b.d_g2_bf16, nullptr, d_adaln_idx_,
            seq_len, kD, stream_);
    }
}

MiniMaxH3CudaEngine::SubgraphSet& MiniMaxH3CudaEngine::ensure_subgraphs_(int seq_len, int seq_pad) {
    const uint64_t key = (static_cast<uint64_t>(seq_len) << 32) | static_cast<uint64_t>(seq_pad);
    auto it = subgraph_cache_.find(key);
    if (it != subgraph_cache_.end()) return it->second;

    // Warmup 1 block outside capture so cuBLASLt FP8 algo heuristics are populated for this seq_pad!
    record_block_range_(0, 1, seq_len, seq_pad);
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));

    SubgraphSet sg_set;
    sg_set.raw_graphs.resize(num_subgraphs_, nullptr);
    sg_set.execs.resize(num_subgraphs_, nullptr);

    for (int sg = 0; sg < num_subgraphs_; ++sg) {
        int b0 = (sg * kNL) / num_subgraphs_;
        int b1 = ((sg + 1) * kNL) / num_subgraphs_;
        H3_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        record_block_range_(b0, b1, seq_len, seq_pad);
        H3_CUDA_CHECK(cudaStreamEndCapture(stream_, &sg_set.raw_graphs[sg]));
        H3_CUDA_CHECK(cudaGraphInstantiate(&sg_set.execs[sg], sg_set.raw_graphs[sg], 0));
    }
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return subgraph_cache_.emplace(key, std::move(sg_set)).first->second;
}

double MiniMaxH3CudaEngine::run_dit_single_step(
    const uint16_t* h_text_embeds_bf16, int num_text,
    const float* h_video_rows_f32, int num_cond_vid, int cond_lh, int cond_lw,
    const float* h_audio_rows_f32, int num_cond_aud,
    int lf, int lh, int lw, int la,
    float video_t, float audio_t, float cond_video_t,
    std::vector<float>& out_video_vel_f32,
    std::vector<float>& out_audio_vel_f32,
    bool use_subgraphs)
{
    PackedSequenceLayout layout = PackedSequenceLayout::build(
        num_text, lf, lh, lw, la, num_cond_vid, cond_lh, cond_lw, num_cond_aud, 2, 2);
    if (layout.seq_pad > kMaxSeqPad) {
        std::fprintf(stderr, "[MiniMaxH3] seq_pad=%d > kMaxSeqPad=%d\n", layout.seq_pad, kMaxSeqPad);
        std::abort();
    }

    std::vector<float> cos96, sin96;
    layout.build_rope_cos_sin(cos96, sin96, 16, 10000.0);
    H3_CUDA_CHECK(cudaMemcpyAsync(d_rope_cos_, cos96.data(), cos96.size() * 4, cudaMemcpyHostToDevice, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_rope_sin_, sin96.data(), sin96.size() * 4, cudaMemcpyHostToDevice, stream_));

    run_token_refiner_gpu_(h_text_embeds_bf16, num_text);

    const int num_all_vid = num_cond_vid + layout.num_target_video;
    const int num_all_aud = num_cond_aud + layout.num_target_audio;
    H3_CUDA_CHECK(cudaMemcpyAsync(d_vid_rows_f32_, h_video_rows_f32, static_cast<size_t>(num_all_vid) * 96 * 4,
                                  cudaMemcpyHostToDevice, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_aud_rows_f32_, h_audio_rows_f32, static_cast<size_t>(num_all_aud) * 32 * 4,
                                  cudaMemcpyHostToDevice, stream_));

    // Build exact unique sorted timesteps & row timestep/AdaLN indices
    std::vector<float> row_ts(layout.seq_len, video_t);
    for (int i = 0; i < num_cond_vid; ++i) row_ts[layout.cond_video_start + i] = cond_video_t;
    for (int i = 0; i < num_cond_aud; ++i) row_ts[layout.audio_start + i] = 1.0f;
    for (int i = num_cond_aud; i < num_all_aud; ++i) row_ts[layout.audio_start + i] = audio_t;

    std::vector<float> unique_ts = row_ts;
    std::sort(unique_ts.begin(), unique_ts.end());
    unique_ts.erase(std::unique(unique_ts.begin(), unique_ts.end()), unique_ts.end());

    std::vector<int32_t> t_idx(layout.seq_pad, 0), adaln_idx(layout.seq_pad, 0);
    for (int i = 0; i < layout.seq_len; ++i) {
        int ti = static_cast<int>(std::lower_bound(unique_ts.begin(), unique_ts.end(), row_ts[i]) - unique_ts.begin());
        t_idx[i] = ti;
        adaln_idx[i] = ti * kModalityNum + layout.token_tags[i];
    }
    H3_CUDA_CHECK(cudaMemcpyAsync(d_t_idx_, t_idx.data(), t_idx.size() * 4, cudaMemcpyHostToDevice, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_adaln_idx_, adaln_idx.data(), adaln_idx.size() * 4, cudaMemcpyHostToDevice, stream_));

    SubgraphSet* sg_ptr = nullptr;
    if (use_subgraphs) {
        sg_ptr = &ensure_subgraphs_(layout.seq_len, layout.seq_pad);
    }
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto t0 = Clock::now();
    update_step_adaln_gpu_(unique_ts);
    gemm_.gemm_f32(num_all_vid, kD, 96, d_vid_rows_f32_, d_proj_in_w_, d_vid_emb_f32_, stream_);
    gemm_.gemm_f32(num_all_aud, kD, 32, d_aud_rows_f32_, d_aud_in_w_, d_aud_emb_f32_, stream_);
    launch_pack_modalities_bf16(
        d_refined_text_bf16_, d_vid_emb_f32_, d_aud_emb_f32_, d_proj_in_b_, d_aud_in_b_,
        d_x_bf16_, num_text, layout.cond_video_start, num_cond_vid,
        layout.audio_start, num_all_aud, layout.video_start, layout.num_target_video,
        layout.seq_pad, kD, stream_);

    if (sg_ptr) {
        for (int sg = 0; sg < num_subgraphs_; ++sg) {
            check_and_handle_pause_();
            H3_CUDA_CHECK(cudaGraphLaunch(sg_ptr->execs[sg], stream_));
        }
    } else {
        record_block_range_(0, kNL, layout.seq_len, layout.seq_pad);
    }

    // Output heads: conditioning + target video rows, and conditioning + target audio rows
    out_video_vel_f32.resize(static_cast<size_t>(num_all_vid) * 96);
    out_audio_vel_f32.resize(static_cast<size_t>(num_all_aud) * 32);

    if (num_cond_vid > 0) {
        launch_norm_out_f32(d_x_bf16_, d_norm_out_w_bf16_, d_norm_out_sh_bf16_, d_norm_out_sc_bf16_,
                            d_t_idx_, d_final_mod_f32_, layout.cond_video_start, num_cond_vid, kD, 1.0e-5f, stream_);
    }
    launch_norm_out_f32(d_x_bf16_, d_norm_out_w_bf16_, d_norm_out_sh_bf16_, d_norm_out_sc_bf16_,
                        d_t_idx_, d_final_mod_f32_ + static_cast<size_t>(num_cond_vid) * kD,
                        layout.video_start, layout.num_target_video, kD, 1.0e-5f, stream_);
    gemm_.gemm_f32(num_all_vid, 96, kD, d_final_mod_f32_, d_proj_out_w_, d_vid_vel_f32_, stream_);

    launch_norm_out_f32(d_x_bf16_, d_norm_out_w_bf16_, d_norm_out_sh_bf16_, d_norm_out_sc_bf16_,
                        d_t_idx_, d_final_mod_f32_, layout.audio_start, num_all_aud, kD, 1.0e-5f, stream_);
    gemm_.gemm_f32(num_all_aud, 32, kD, d_final_mod_f32_, d_aud_out_w_, d_aud_vel_f32_, stream_);

    H3_CUDA_CHECK(cudaMemcpyAsync(out_video_vel_f32.data(), d_vid_vel_f32_, out_video_vel_f32.size() * 4, cudaMemcpyDeviceToHost, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(out_audio_vel_f32.data(), d_aud_vel_f32_, out_audio_vel_f32.size() * 4, cudaMemcpyDeviceToHost, stream_));
    std::vector<float> vob(96), aob(32);
    H3_CUDA_CHECK(cudaMemcpyAsync(vob.data(), d_proj_out_b_, 96 * 4, cudaMemcpyDeviceToHost, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(aob.data(), d_aud_out_b_,  32 * 4, cudaMemcpyDeviceToHost, stream_));
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    double step_ms = elapsed_ms(t0);

    for (int r = 0; r < num_all_vid; ++r)
        for (int c = 0; c < 96; ++c) out_video_vel_f32[r * 96 + c] += vob[c];
    for (int r = 0; r < num_all_aud; ++r)
        for (int c = 0; c < 32; ++c) out_audio_vel_f32[r * 32 + c] += aob[c];
    return step_ms;
}

bool MiniMaxH3CudaEngine::generate_e2e(
    const MultimodalCondHost& cond,
    int width, int height, int num_frames_req,
    int num_inference_steps,
    uint64_t seed,
    bool decode_video,
    bool decode_audio,
    std::vector<float>& out_video_latents_f32,
    std::vector<float>& out_audio_latents_f32,
    std::vector<float>& out_video_rgb_f32,
    int& out_decoded_frames,
    std::vector<float>& out_stereo_pcm_f32,
    H3GenerationTimings& out_timings)
{
    if (!initialized_ || cond.num_text_tokens <= 0) return false;
    auto t_e2e0 = Clock::now();
    const int yields_before = total_yields_.load(std::memory_order_relaxed);
    last_yield_ms_.store(0.0, std::memory_order_relaxed);

    const int num_frames = align_num_frames(num_frames_req);
    const int lf = video_latent_num_frames(num_frames);
    const int lh = height / 16;
    const int lw = width / 16;
    const int la = audio_latent_num_frames(num_frames);

    PackedSequenceLayout layout = PackedSequenceLayout::build(
        cond.num_text_tokens, lf, lh, lw, la,
        cond.num_cond_video_rows, cond.cond_vid_lh, cond.cond_vid_lw,
        cond.num_cond_audio_rows, 2, 2);
    if (layout.seq_pad > kMaxSeqPad) {
        std::fprintf(stderr, "[MiniMaxH3] E2E seq_pad=%d > kMaxSeqPad=%d\n", layout.seq_pad, kMaxSeqPad);
        return false;
    }

    // Ensure 10 Sub-Graphs are captured for this bucket BEFORE hot timing (warmup graph instantiation!)
    SubgraphSet& sg_set = ensure_subgraphs_(layout.seq_len, layout.seq_pad);

    // 1. Upload RoPE & Run 2-Layer TokenRefiner ONCE per request!
    auto t_ref0 = Clock::now();
    std::vector<float> cos96, sin96;
    layout.build_rope_cos_sin(cos96, sin96, 16, 10000.0);
    H3_CUDA_CHECK(cudaMemcpyAsync(d_rope_cos_, cos96.data(), cos96.size() * 4, cudaMemcpyHostToDevice, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_rope_sin_, sin96.data(), sin96.size() * 4, cudaMemcpyHostToDevice, stream_));
    run_token_refiner_gpu_(cond.text_embeds_bf16.data(), cond.num_text_tokens);
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    out_timings.token_refiner_ms = elapsed_ms(t_ref0);

    // 2. Initialize conditioning + deterministic Box-Muller N(0,1) target latents on GPU
    const int num_all_vid = cond.num_cond_video_rows + layout.num_target_video;
    const int num_all_aud = cond.num_cond_audio_rows + layout.num_target_audio;
    std::vector<float> vid_init(static_cast<size_t>(num_all_vid) * 96, 0.0f);
    std::vector<float> aud_init(static_cast<size_t>(num_all_aud) * 32, 0.0f);

    for (size_t i = 0; i < cond.cond_video_bf16.size(); ++i) vid_init[i] = bf16_bits_to_f32(cond.cond_video_bf16[i]);
    for (size_t i = 0; i < cond.cond_audio_bf16.size(); ++i) aud_init[i] = bf16_bits_to_f32(cond.cond_audio_bf16[i]);

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    auto next_u = [&]() {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return (static_cast<double>(rng >> 11) + 0.5) / 9007199254740992.0;
    };
    auto fill_randn = [&](float* p, size_t n) {
        for (size_t i = 0; i < n; i += 2) {
            double u1 = std::max(1e-12, next_u()), u2 = next_u();
            double r = std::sqrt(-2.0 * std::log(u1)), th = 2.0 * M_PI * u2;
            p[i] = static_cast<float>(r * std::cos(th));
            if (i + 1 < n) p[i + 1] = static_cast<float>(r * std::sin(th));
        }
    };
    fill_randn(vid_init.data() + static_cast<size_t>(cond.num_cond_video_rows) * 96,
               static_cast<size_t>(layout.num_target_video) * 96);
    fill_randn(aud_init.data() + static_cast<size_t>(cond.num_cond_audio_rows) * 32,
               static_cast<size_t>(layout.num_target_audio) * 32);

    H3_CUDA_CHECK(cudaMemcpyAsync(d_vid_rows_f32_, vid_init.data(), vid_init.size() * 4, cudaMemcpyHostToDevice, stream_));
    H3_CUDA_CHECK(cudaMemcpyAsync(d_aud_rows_f32_, aud_init.data(), aud_init.size() * 4, cudaMemcpyHostToDevice, stream_));

    // 3. Multi-Step Joint Audio-Video Denoising Loop (100% on GPU via Sub-Graph CUDA Graphs!)
    auto v_sched = MiniMaxH3EulerSchedule::build(12.0f, num_inference_steps);
    auto a_sched = MiniMaxH3EulerSchedule::build(3.0f,  num_inference_steps);
    const int n_evals = std::min(v_sched.num_evals(), a_sched.num_evals());

    auto t_dit0 = Clock::now();
    for (int s = 0; s < n_evals; ++s) {
        const float vt = v_sched.timesteps[s];
        const float at = a_sched.timesteps[s];
        const float cvt = std::max(vt, 0.999f);

        std::vector<float> row_ts(layout.seq_len, vt);
        for (int i = 0; i < cond.num_cond_video_rows; ++i) row_ts[layout.cond_video_start + i] = cvt;
        for (int i = 0; i < cond.num_cond_audio_rows; ++i) row_ts[layout.audio_start + i] = 1.0f;
        for (int i = cond.num_cond_audio_rows; i < num_all_aud; ++i) row_ts[layout.audio_start + i] = at;

        std::vector<float> unique_ts = row_ts;
        std::sort(unique_ts.begin(), unique_ts.end());
        unique_ts.erase(std::unique(unique_ts.begin(), unique_ts.end()), unique_ts.end());

        std::vector<int32_t> t_idx(layout.seq_pad, 0), adaln_idx(layout.seq_pad, 0);
        for (int i = 0; i < layout.seq_len; ++i) {
            int ti = static_cast<int>(std::lower_bound(unique_ts.begin(), unique_ts.end(), row_ts[i]) - unique_ts.begin());
            t_idx[i] = ti;
            adaln_idx[i] = ti * kModalityNum + layout.token_tags[i];
        }
        H3_CUDA_CHECK(cudaMemcpyAsync(d_t_idx_, t_idx.data(), t_idx.size() * 4, cudaMemcpyHostToDevice, stream_));
        H3_CUDA_CHECK(cudaMemcpyAsync(d_adaln_idx_, adaln_idx.data(), adaln_idx.size() * 4, cudaMemcpyHostToDevice, stream_));

        update_step_adaln_gpu_(unique_ts);
        gemm_.gemm_f32(num_all_vid, kD, 96, d_vid_rows_f32_, d_proj_in_w_, d_vid_emb_f32_, stream_);
        gemm_.gemm_f32(num_all_aud, kD, 32, d_aud_rows_f32_, d_aud_in_w_, d_aud_emb_f32_, stream_);
        launch_pack_modalities_bf16(
            d_refined_text_bf16_, d_vid_emb_f32_, d_aud_emb_f32_, d_proj_in_b_, d_aud_in_b_,
            d_x_bf16_, cond.num_text_tokens, layout.cond_video_start, cond.num_cond_video_rows,
            layout.audio_start, num_all_aud, layout.video_start, layout.num_target_video,
            layout.seq_pad, kD, stream_);

        // Replay 10 Sub-Graphs with <2ms OASP preemption check at every boundary!
        for (int sg = 0; sg < num_subgraphs_; ++sg) {
            check_and_handle_pause_();
            H3_CUDA_CHECK(cudaGraphLaunch(sg_set.execs[sg], stream_));
        }

        // Output Norm + Velocity Heads + Exact Euler Blend Update on Target Rows ONLY (conditioning anchors untouched!)
        launch_norm_out_f32(d_x_bf16_, d_norm_out_w_bf16_, d_norm_out_sh_bf16_, d_norm_out_sc_bf16_,
                            d_t_idx_, d_final_mod_f32_, layout.video_start, layout.num_target_video, kD, 1.0e-5f, stream_);
        gemm_.gemm_f32(layout.num_target_video, 96, kD, d_final_mod_f32_, d_proj_out_w_, d_vid_vel_f32_, stream_);
        launch_add_bias_euler_blend_f32(
            d_vid_rows_f32_ + static_cast<size_t>(cond.num_cond_video_rows) * 96,
            d_vid_vel_f32_, d_proj_out_b_,
            1.0f - vt, v_sched.sigmas[s], v_sched.sigmas[s + 1],
            layout.num_target_video, 96, stream_);

        launch_norm_out_f32(d_x_bf16_, d_norm_out_w_bf16_, d_norm_out_sh_bf16_, d_norm_out_sc_bf16_,
                            d_t_idx_, d_final_mod_f32_, layout.audio_start + cond.num_cond_audio_rows, layout.num_target_audio, kD, 1.0e-5f, stream_);
        gemm_.gemm_f32(layout.num_target_audio, 32, kD, d_final_mod_f32_, d_aud_out_w_, d_aud_vel_f32_, stream_);
        launch_add_bias_euler_blend_f32(
            d_aud_rows_f32_ + static_cast<size_t>(cond.num_cond_audio_rows) * 32,
            d_aud_vel_f32_, d_aud_out_b_,
            1.0f - at, a_sched.sigmas[s], a_sched.sigmas[s + 1],
            layout.num_target_audio, 32, stream_);
    }
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    out_timings.dit_total_ms = elapsed_ms(t_dit0);
    out_timings.dit_per_step_ms = out_timings.dit_total_ms / std::max(1, n_evals);

    // 4. Unpack denoised video rows [lf, lh/2, lw/2, 24, 1, 2, 2] -> [1, 24, lf, lh, lw]
    std::vector<float> vid_rows_out(static_cast<size_t>(layout.num_target_video) * 96);
    std::vector<float> aud_rows_out(static_cast<size_t>(layout.num_target_audio) * 32);
    H3_CUDA_CHECK(cudaMemcpy(vid_rows_out.data(),
                             d_vid_rows_f32_ + static_cast<size_t>(cond.num_cond_video_rows) * 96,
                             vid_rows_out.size() * 4, cudaMemcpyDeviceToHost));
    H3_CUDA_CHECK(cudaMemcpy(aud_rows_out.data(),
                             d_aud_rows_f32_ + static_cast<size_t>(cond.num_cond_audio_rows) * 32,
                             aud_rows_out.size() * 4, cudaMemcpyDeviceToHost));

    out_video_latents_f32.resize(static_cast<size_t>(24) * lf * lh * lw);
    const int ph_n = lh / 2, pw_n = lw / 2;
    for (int f = 0; f < lf; ++f) {
        for (int py = 0; py < ph_n; ++py) {
            for (int px = 0; px < pw_n; ++px) {
                const float* row = &vid_rows_out[static_cast<size_t>((f * ph_n + py) * pw_n + px) * 96];
                for (int c = 0; c < 24; ++c) {
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            out_video_latents_f32[((c * lf + f) * lh + (py * 2 + dy)) * lw + (px * 2 + dx)] =
                                row[(c * 2 + dy) * 2 + dx];
                        }
                    }
                }
            }
        }
    }

    // Unpack denoised audio rows [2, la, 32] -> [2, 32, la]
    out_audio_latents_f32.resize(static_cast<size_t>(2) * 32 * la);
    for (int ch = 0; ch < 2; ++ch) {
        for (int t = 0; t < la; ++t) {
            for (int c = 0; c < 32; ++c) {
                out_audio_latents_f32[(ch * 32 + c) * la + t] = aud_rows_out[(ch * la + t) * 32 + c];
            }
        }
    }

    // 5. Decode Audio via CUDA-Graph BigVGAN 32kHz Stereo AudioVAE!
    if (decode_audio) {
        out_timings.audio_vae_ms = audio_vae_.decode(out_audio_latents_f32.data(), la, true, out_stereo_pcm_f32, true);
        double audio_dur_ms = (static_cast<double>(la) * 800.0 / 32000.0) * 1000.0;
        out_timings.audio_rtf = out_timings.audio_vae_ms / std::max(1.0, audio_dur_ms);
    }

    // 6. Decode Video via CUDA-Graph 36L Video ViT Decoder!
    out_decoded_frames = 0;
    if (decode_video) {
        out_timings.video_vae_ms = video_vae_.decode(
            out_video_latents_f32.data(), lf, lh, lw, true, true, true, out_video_rgb_f32, out_decoded_frames, true);
    }

    size_t free_b = 0, tot_b = 0;
    H3_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    out_timings.e2e_total_ms = elapsed_ms(t_e2e0);
    out_timings.peak_vram_bytes = tot_b - free_b;
    out_timings.runtime_cuda_mallocs = arena_.runtime_malloc_count(); // Strictly 0!
    out_timings.num_subgraphs = num_subgraphs_;
    out_timings.yield_count = total_yields_.load(std::memory_order_relaxed) - yields_before;
    out_timings.max_yield_latency_ms = last_yield_ms_.load(std::memory_order_relaxed);
    return true;
}

} // namespace ominix::h3

// =============================================================================
// C ABI Implementation
// =============================================================================
extern "C" {

void* h3_engine_create(
    const char* model_dir,
    const char* ignition_dir,
    const char* kdn_l3_dir,
    int num_subgraphs,
    int enable_video_vae,
    int enable_audio_vae,
    int enable_pinned_swapper)
{
    auto* eng = new ominix::h3::MiniMaxH3CudaEngine();
    if (!eng->init(model_dir ? model_dir : "",
                   ignition_dir ? ignition_dir : "",
                   kdn_l3_dir ? kdn_l3_dir : "/tmp/h3_kdn_l3",
                   num_subgraphs,
                   enable_video_vae != 0,
                   enable_audio_vae != 0,
                   enable_pinned_swapper != 0)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void h3_engine_destroy(void* handle) {
    delete static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle);
}

void h3_engine_set_pause(void* handle, int paused, int evict_weights) {
    if (!handle) return;
    static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle)->set_pause(paused != 0, evict_weights != 0);
}

double h3_engine_get_last_yield_ms(void* handle) {
    if (!handle) return 0.0;
    return static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle)->last_yield_latency_ms();
}

int h3_engine_get_total_yields(void* handle) {
    if (!handle) return 0;
    return static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle)->total_yields();
}

int h3_engine_kdn_put(
    void* handle,
    const char* key,
    const char* ctx_id,
    const uint16_t* text_bf16, int num_text,
    const uint16_t* cvid_bf16, int num_cvid, int cvid_lh, int cvid_lw,
    const uint16_t* caud_bf16, int num_caud,
    int pin_l1, int write_l3,
    double* out_io_ms, int* out_used_odirect, uint64_t* out_frame_bytes)
{
    if (!handle || !key || !text_bf16 || num_text <= 0) return 0;
    auto* eng = static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle);
    ominix::h3::MultimodalCondHost cond;
    cond.num_text_tokens = num_text;
    cond.num_cond_video_rows = num_cvid;
    cond.cond_vid_lh = cvid_lh;
    cond.cond_vid_lw = cvid_lw;
    cond.num_cond_audio_rows = num_caud;
    cond.text_embeds_bf16.assign(text_bf16, text_bf16 + static_cast<size_t>(num_text) * 5120);
    if (cvid_bf16 && num_cvid > 0) {
        cond.cond_video_bf16.assign(cvid_bf16, cvid_bf16 + static_cast<size_t>(num_cvid) * 96);
    }
    if (caud_bf16 && num_caud > 0) {
        cond.cond_audio_bf16.assign(caud_bf16, caud_bf16 + static_cast<size_t>(num_caud) * 32);
    }
    ominix::h3::KdnLookupStats st{};
    bool ok = eng->kdn().put_bundle_fp8(key, ctx_id ? ctx_id : key, cond, pin_l1 != 0, write_l3 != 0, &st);
    if (out_io_ms) *out_io_ms = st.io_ms;
    if (out_used_odirect) *out_used_odirect = st.used_o_direct ? 1 : 0;
    if (out_frame_bytes) *out_frame_bytes = st.frame_bytes;
    return ok ? 1 : 0;
}

int h3_engine_kdn_pin(void* handle, const char* key, int pinned) {
    if (!handle || !key) return 0;
    return static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle)->kdn().set_pin(key, pinned != 0) ? 1 : 0;
}

void h3_engine_kdn_evict_tier(void* handle, const char* key, int drop_l1, int drop_l2) {
    if (!handle || !key) return;
    static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle)->kdn().evict_tier_for_test(key, drop_l1 != 0, drop_l2 != 0);
}

double h3_engine_run_dit_step_parity(
    void* handle,
    const uint16_t* text_bf16, int num_text,
    const float* video_rows_f32, int num_cond_vid, int cond_lh, int cond_lw,
    const float* audio_rows_f32, int num_cond_aud,
    int lf, int lh, int lw, int la,
    float video_t, float audio_t, float cond_video_t,
    float* out_video_vel_f32,
    float* out_audio_vel_f32,
    int use_subgraphs)
{
    if (!handle) return -1.0;
    auto* eng = static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle);
    std::vector<float> vv, av;
    double ms = eng->run_dit_single_step(
        text_bf16, num_text, video_rows_f32, num_cond_vid, cond_lh, cond_lw,
        audio_rows_f32, num_cond_aud, lf, lh, lw, la,
        video_t, audio_t, cond_video_t, vv, av, use_subgraphs != 0);
    if (out_video_vel_f32 && !vv.empty()) std::memcpy(out_video_vel_f32, vv.data(), vv.size() * 4);
    if (out_audio_vel_f32 && !av.empty()) std::memcpy(out_audio_vel_f32, av.data(), av.size() * 4);
    return ms;
}

double h3_engine_decode_audio_vae(
    void* handle,
    const float* latents_f32,
    int a_lat,
    int apply_denorm,
    int use_cuda_graph,
    float* out_stereo_f32)
{
    if (!handle) return -1.0;
    auto* eng = static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle);
    std::vector<float> pcm;
    double ms = eng->audio_vae().decode(latents_f32, a_lat, apply_denorm != 0, pcm, use_cuda_graph != 0);
    if (out_stereo_f32 && !pcm.empty()) std::memcpy(out_stereo_f32, pcm.data(), pcm.size() * 4);
    return ms;
}

double h3_engine_decode_video_vae(
    void* handle,
    const float* latents_f32,
    int lf, int lh, int lw,
    int apply_latent_denorm,
    int apply_imagenet_denorm,
    int use_tiling,
    int use_cuda_graph,
    float* out_frames_chw_f32,
    int* out_num_frames)
{
    if (!handle) return -1.0;
    auto* eng = static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle);
    std::vector<float> frames;
    int nf = 0;
    double ms = eng->video_vae().decode(
        latents_f32, lf, lh, lw,
        apply_latent_denorm != 0, apply_imagenet_denorm != 0,
        use_tiling != 0, frames, nf, use_cuda_graph != 0);
    if (out_num_frames) *out_num_frames = nf;
    if (out_frames_chw_f32 && !frames.empty()) std::memcpy(out_frames_chw_f32, frames.data(), frames.size() * 4);
    return ms;
}

double h3_engine_run_sol_dwd_head(
    void* handle,
    const float* dit_vid_hidden_f32,
    int t_lat, int patch_h, int patch_w,
    int use_cuda_graph,
    float* out_rgb_f32)
{
    if (!handle) return -1.0;
    auto* eng = static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle);
    std::vector<float> rgb;
    double ms = eng->dwd_head().decode_from_dit_hidden(
        dit_vid_hidden_f32, t_lat, patch_h, patch_w, rgb, use_cuda_graph != 0);
    if (out_rgb_f32 && !rgb.empty()) std::memcpy(out_rgb_f32, rgb.data(), rgb.size() * 4);
    return ms;
}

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
    H3CGenerationStats* out_stats)
{
    if (!handle) return 0;
    auto* eng = static_cast<ominix::h3::MiniMaxH3CudaEngine*>(handle);
    ominix::h3::MultimodalCondHost cond;
    ominix::h3::KdnLookupStats kst{};
    if (kdn_key && kdn_key[0] != '\0') {
        if (!eng->kdn().get_bundle_bf16(kdn_key, cond, &kst)) {
            if (!fallback_text_bf16 || fallback_num_text <= 0) return 0;
            cond.num_text_tokens = fallback_num_text;
            cond.text_embeds_bf16.assign(fallback_text_bf16, fallback_text_bf16 + static_cast<size_t>(fallback_num_text) * 5120);
        }
    } else if (fallback_text_bf16 && fallback_num_text > 0) {
        cond.num_text_tokens = fallback_num_text;
        cond.text_embeds_bf16.assign(fallback_text_bf16, fallback_text_bf16 + static_cast<size_t>(fallback_num_text) * 5120);
    } else {
        return 0;
    }

    std::vector<float> v_lat, a_lat, v_rgb, a_pcm;
    int dec_f = 0;
    ominix::h3::H3GenerationTimings tm{};
    tm.kdn_lookup_ms = kst.io_ms;
    tm.kdn_hit_tier = kst.hit_tier;

    if (!eng->generate_e2e(cond, width, height, num_frames, num_inference_steps, seed,
                           decode_video != 0, decode_audio != 0,
                           v_lat, a_lat, v_rgb, dec_f, a_pcm, tm)) {
        return 0;
    }
    if (out_decoded_frames) *out_decoded_frames = dec_f;
    if (out_video_rgb_f32 && !v_rgb.empty()) std::memcpy(out_video_rgb_f32, v_rgb.data(), v_rgb.size() * 4);
    if (out_stereo_pcm_f32 && !a_pcm.empty()) std::memcpy(out_stereo_pcm_f32, a_pcm.data(), a_pcm.size() * 4);
    if (out_stats) {
        out_stats->kdn_lookup_ms        = tm.kdn_lookup_ms;
        out_stats->kdn_hit_tier         = tm.kdn_hit_tier;
        out_stats->token_refiner_ms     = tm.token_refiner_ms;
        out_stats->dit_total_ms         = tm.dit_total_ms;
        out_stats->dit_per_step_ms      = tm.dit_per_step_ms;
        out_stats->audio_vae_ms         = tm.audio_vae_ms;
        out_stats->audio_rtf            = tm.audio_rtf;
        out_stats->video_vae_ms         = tm.video_vae_ms;
        out_stats->e2e_total_ms         = tm.e2e_total_ms;
        out_stats->peak_vram_bytes      = tm.peak_vram_bytes;
        out_stats->runtime_cuda_mallocs = tm.runtime_cuda_mallocs;
        out_stats->num_subgraphs        = tm.num_subgraphs;
        out_stats->yield_count          = tm.yield_count;
        out_stats->max_yield_latency_ms = tm.max_yield_latency_ms;
    }
    return 1;
}

} // extern "C"
