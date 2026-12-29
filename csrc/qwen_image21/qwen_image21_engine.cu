// Hyperflare Native SM120 Single-Stream DiT Engine (`libqwen_image21_cuda.so`)
// Supports BOTH `Z-Image-Turbo` (`ZImageTransformer2DModel`) and `Qwen-Image-2.1` (`QwenImage21Transformer2DModel`).
// Pure C++17 + CUDA SM120 (`-arch=sm_120a`):
//  - Zero-Python serving hot path with mmap .safetensors loader
//  - AOT Static Scratch Arena (0 online cudaMalloc)
//  - cuBLASLt SM120 FP8 (E4M3) / BF16 GEMM + Tensor-Core WMMA Tiled Flash-SDPA
//  - N=4 Block Sub-Graph cudaGraphCapture / cudaGraphLaunch + <2ms cooperative step_yield + Pinned-Host Swapper
//  - Polymorphic 3-Tier SM120 FP8 KDN (`LMKDN001` `BlockCausalPrefixKv` L1 HBM <-> L2 RAM <-> L3 4K O_DIRECT NVMe)

#include "qwen_image21_cuda.h"
#include "qwen_image21_kernels.cuh"
#include "safetensors_mmap.h"
#include "kdn_img21_store.h"
#include "bpe_tokenizer.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace ominix::img21 {

enum ArchKind {
    ARCH_ZIMAGE = 0,       // ZImageTransformer2DModel (dim=3840, 30L + 2 context_refiner + 2 noise_refiner, patch=2, C=16)
    ARCH_QWEN_IMAGE21 = 1, // QwenImage21Transformer2DModel (dim=4096, 32L, causal_condition=true, patch=1, C=64)
};

struct LinearWeight {
    int N = 0;
    int K = 0;
    bool is_fp8 = false;
    void* d_w = nullptr;        // [N, K] FP8 E4M3 or BF16 (bound inside SwapperWeightSlab)
    float* d_scale_w = nullptr; // [N] F32 (when is_fp8)
    float* d_bias = nullptr;    // [N] F32 or nullptr
};

struct DiTBlockWeights {
    bool has_modulation = true;
    bool has_post_norms = true;
    LinearWeight adaln;         // [4*D, adaln_in_dim] (BF16 lossless)
    float* d_attn_norm1 = nullptr;
    float* d_attn_norm2 = nullptr;
    float* d_ffn_norm1 = nullptr;
    float* d_ffn_norm2 = nullptr;
    float* d_norm_q = nullptr;  // [128]
    float* d_norm_k = nullptr;  // [128]
    LinearWeight qkv;           // [3*D, D] (SM120 FP8 or BF16)
    LinearWeight o;             // [D, D]
    LinearWeight gu;            // [2*INTER, D] ([w1; w3] or [gate_layer; proj])
    LinearWeight dn;            // [D, INTER]
};

struct TextLayerWeights {
    float* d_in_ln = nullptr;
    float* d_post_ln = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    LinearWeight qkv;           // [(Hq + 2*Hkv)*128, D_te]
    LinearWeight o;             // [D_te, Hq*128]
    LinearWeight gu;            // [2*INTER_te, D_te]
    LinearWeight dn;            // [D_te, INTER_te]
};

struct VaeConvWeight {
    int ic = 0;
    int oc = 0;
    int k = 3;
    __nv_bfloat16* d_w = nullptr; // [oc, ic * k * k] BF16
    float* d_b = nullptr;         // [oc] F32 or nullptr
};

struct VaeResnetWeight {
    int ic = 0;
    int oc = 0;
    float* d_norm1_g = nullptr;
    float* d_norm1_b = nullptr;
    VaeConvWeight conv1;
    float* d_norm2_g = nullptr;
    float* d_norm2_b = nullptr;
    VaeConvWeight conv2;
    bool has_shortcut = false;
    VaeConvWeight shortcut;
};

struct VaeStageWeight {
    std::vector<VaeResnetWeight> resnets;
    bool has_resample = false;
    VaeConvWeight resample_conv;
};

class StaticScratchArena {
public:
    ~StaticScratchArena() { release(); }

    bool init(size_t capacity_bytes) {
        release();
        cap_ = (capacity_bytes + 4095ULL) & ~4095ULL;
        if (cudaMalloc(&base_, cap_) != cudaSuccess) {
            std::fprintf(stderr, "[arena] cudaMalloc(%zu MiB) failed\n", cap_ >> 20);
            cap_ = 0;
            return false;
        }
        cudaMemset(base_, 0, cap_);
        off_ = 0;
        return true;
    }

    void release() {
        if (base_) { cudaFree(base_); base_ = nullptr; }
        cap_ = 0;
        off_ = 0;
    }

    void* carve(size_t nbytes, size_t align = 256) {
        size_t a = (off_ + align - 1) & ~(align - 1);
        if (a + nbytes > cap_) {
            std::fprintf(stderr, "[arena] OVERFLOW: need %zu at %zu, cap=%zu\n", nbytes, a, cap_);
            return nullptr;
        }
        void* p = static_cast<uint8_t*>(base_) + a;
        off_ = a + nbytes;
        return p;
    }

    size_t capacity() const { return cap_; }
    size_t used() const { return off_; }

private:
    void* base_ = nullptr;
    size_t cap_ = 0;
    size_t off_ = 0;
};

static bool file_exists_str(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

static bool extract_tok_json_if_needed(const std::string& tok_json, const std::string& vocab_out, const std::string& merges_out) {
    std::ifstream ifs(tok_json);
    if (!ifs) return false;
    auto j = nlohmann::json::parse(ifs);
    if (!j.contains("model")) return false;
    const auto& m = j["model"];
    if (!m.contains("vocab") || !m.contains("merges")) return false;
    {
        std::ofstream vo(vocab_out);
        if (!vo) return false;
        vo << m["vocab"].dump();
    }
    {
        std::ofstream mo(merges_out);
        if (!mo) return false;
        mo << "#version: 0.2\n";
        for (const auto& e : m["merges"]) {
            if (e.is_string()) mo << e.get<std::string>() << "\n";
            else if (e.is_array() && e.size() == 2) mo << e[0].get<std::string>() << " " << e[1].get<std::string>() << "\n";
        }
    }
    return true;
}

// GPU kernel to finalize precomputed modulation projections into (1 + scale) and tanh(gate)
__global__ void finalize_mod_block_table_kernel(
    const __nv_bfloat16* __restrict__ mod_proj, // [rows, 4 * D]
    float* __restrict__ mod_table,              // [max_steps, row_stride]
    float* __restrict__ clean_row,              // [row_stride]
    int steps, int D, int row_stride, int col_offset) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int rows = steps + 1;
    const int cols = 4 * D;
    if (idx >= rows * cols) return;
    const int r = idx / cols;
    const int c = idx - r * cols;
    float v = __bfloat162float(mod_proj[idx]);
    // Chunks: [0..D-1]=scale_msa, [D..2D-1]=gate_msa, [2D..3D-1]=scale_mlp, [3D..4D-1]=gate_mlp
    const int chunk = c / D;
    if (chunk == 0 || chunk == 2) {
        v = 1.0f + v;
    } else {
        v = tanhf(v);
    }
    if (r < steps) {
        mod_table[static_cast<int64_t>(r) * row_stride + col_offset + c] = v;
    } else if (clean_row) {
        clean_row[col_offset + c] = v;
    }
}

__global__ void finalize_mod_final_layer_kernel(
    const __nv_bfloat16* __restrict__ mod_proj, // [rows, D]
    float* __restrict__ mod_table,
    float* __restrict__ clean_row,
    int steps, int D, int row_stride, int col_offset) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int rows = steps + 1;
    if (idx >= rows * D) return;
    const int r = idx / D;
    const int c = idx - r * D;
    float v = 1.0f + __bfloat162float(mod_proj[idx]);
    if (r < steps) {
        mod_table[static_cast<int64_t>(r) * row_stride + col_offset + c] = v;
    } else if (clean_row) {
        clean_row[col_offset + c] = v;
    }
}

__global__ void add_bias_1d_nchw_bf16_kernel(__nv_bfloat16* __restrict__ y, const float* __restrict__ bias, int C, int HW) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(C) * HW) return;
    const int c = static_cast<int>(idx / HW);
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + bias[c]);
}

} // namespace ominix::img21

struct QImg21EngineHandle {
    using clock_t_hr = std::chrono::high_resolution_clock;

    ominix::img21::ArchKind arch = ominix::img21::ARCH_ZIMAGE;
    std::string arch_name_str = "ZImageTransformer2DModel";
    std::string canonical_model_id = "Tongyi-MAI/Z-Image-Turbo";
    std::string model_dir;
    int device_id = 0;
    bool use_fp8 = true;
    bool use_cuda_graph = true;
    int subgraph_blocks = 4;
    bool enable_swapper = true;
    bool has_te = false;
    bool has_vae = false;

    // DiT Hyperparameters
    int D = 3840;
    int n_heads = 30;
    int n_kv_heads = 30;
    int head_dim = 128;
    int INTER = 10240;
    int n_layers = 30;
    int n_refiner_layers = 2;
    int in_channels = 16;
    int patch_size = 2;
    int patch_dim = 64;
    int cap_feat_dim = 2560;
    int adaln_dim = 256;
    float norm_eps = 1.0e-5f;
    float rope_theta = 256.0f;
    float t_scale = 1000.0f;
    int axes_dims[3] = {32, 48, 48};

    // Scheduler config
    float sched_shift = 3.0f;
    bool sched_dynamic = false;
    float sched_base_seq = 256.0f;
    float sched_max_seq = 8192.0f;
    float sched_base_shift = 0.5f;
    float sched_max_shift = 0.9f;
    float sched_shift_terminal = -1.0f;

    // Text Encoder Hyperparameters
    int te_D = 2560;
    int te_Hq = 32;
    int te_Hkv = 8;
    int te_INTER = 9728;
    int te_layers_total = 36;
    int te_layers_run = 35;
    float te_eps = 1.0e-6f;
    double te_rope_theta = 1000000.0;
    int te_drop_idx = 0;
    int tok_im_start = 151644;
    int tok_im_end = 151645;
    BpeTokenizer tokenizer;
    ominix::img21::SafetensorsMmapDir te_st_mmap;
    std::string te_embed_tensor_name = "model.embed_tokens.weight";

    // VAE Hyperparameters
    float vae_scaling_factor = 0.3611f;
    float vae_shift_factor = 0.1159f;
    int vae_num_groups = 32;
    bool vae_has_encoder = false;

    cudaStream_t stream = nullptr;
    ominix::img21::SwapperWeightSlab weight_slab;
    ominix::img21::StaticScratchArena arena;
    ominix::img21::CublasLtRunner gemm;
    ominix::img21::Img21ThreeTierKdnStore kdn;

    // DiT Weights
    ominix::img21::LinearWeight w_x_embed;
    __nv_bfloat16* d_x_pad_tok = nullptr;
    float* d_cap_norm_w = nullptr;
    ominix::img21::LinearWeight w_cap_in1;
    ominix::img21::LinearWeight w_cap_in2;
    __nv_bfloat16* d_cap_pad_tok = nullptr;
    ominix::img21::LinearWeight w_t_mlp0;
    ominix::img21::LinearWeight w_t_mlp2;
    ominix::img21::LinearWeight w_global_mod;
    std::vector<ominix::img21::DiTBlockWeights> context_refiners;
    std::vector<ominix::img21::DiTBlockWeights> noise_refiners;
    std::vector<ominix::img21::DiTBlockWeights> main_layers;
    ominix::img21::LinearWeight w_final_adaln;
    ominix::img21::LinearWeight w_final_proj;

    // Text Encoder Weights
    std::vector<ominix::img21::TextLayerWeights> te_layers;

    // VAE Decoder & Encoder Weights
    bool vae_has_post_quant = false;
    ominix::img21::VaeConvWeight vae_post_quant;
    ominix::img21::VaeConvWeight vae_dec_conv_in;
    ominix::img21::VaeResnetWeight vae_dec_mid0, vae_dec_mid1;
    float* d_vae_mid_attn_g = nullptr;
    float* d_vae_mid_attn_b = nullptr;
    bool vae_mid_fused_qkv = false;
    ominix::img21::LinearWeight vae_mid_qkv;
    ominix::img21::LinearWeight vae_mid_q, vae_mid_k, vae_mid_v, vae_mid_out;
    std::vector<ominix::img21::VaeStageWeight> vae_dec_up;
    float* d_vae_dec_norm_g = nullptr;
    float* d_vae_dec_norm_b = nullptr;
    ominix::img21::VaeConvWeight vae_dec_conv_out;
    float* d_vae_lat_mean = nullptr;
    float* d_vae_lat_std = nullptr;

    ominix::img21::VaeConvWeight vae_enc_conv_in;
    std::vector<ominix::img21::VaeStageWeight> vae_enc_down;
    ominix::img21::VaeResnetWeight vae_enc_mid0, vae_enc_mid1;
    float* d_vae_enc_mid_g = nullptr;
    float* d_vae_enc_mid_b = nullptr;
    ominix::img21::LinearWeight vae_enc_mid_q, vae_enc_mid_k, vae_enc_mid_v, vae_enc_mid_out;
    float* d_vae_enc_norm_g = nullptr;
    float* d_vae_enc_norm_b = nullptr;
    ominix::img21::VaeConvWeight vae_enc_conv_out;

    // Static Scratch Arena Constants & Buffers
    static constexpr int kMaxSeq = 11264;       // Up to 4096 target + 7168 prefix tokens
    static constexpr int kMaxSteps = 64;
    static constexpr int kMaxTeSeq = 512;
    static constexpr int kMaxKdnPrefix = 6656;  // Up to 6 x 512x512 ref images (6144) + 512 text tokens

    void* d_cublas_ws = nullptr;
    float* d_one_f32 = nullptr;
    int* d_step_idx = nullptr;
    int* h_pinned_steps = nullptr;

    float* d_latents_f32 = nullptr;
    float* d_ref_latents_f32 = nullptr;
    __nv_bfloat16* d_patches_bf16 = nullptr;
    __nv_bfloat16* d_x_seq = nullptr;
    __nv_bfloat16* d_cap_in = nullptr;
    __nv_bfloat16* d_cap_seq = nullptr;
    __nv_bfloat16* d_unified = nullptr;
    __nv_bfloat16* d_norm_buf = nullptr;
    void* d_act_fp8 = nullptr;
    float* d_act_scales = nullptr;
    float* d_gemm_f32 = nullptr;
    __nv_bfloat16* d_qkv_buf = nullptr;
    __nv_bfloat16* d_q_hm = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_delta_buf = nullptr;
    __nv_bfloat16* d_gu_buf = nullptr;
    __nv_bfloat16* d_ffn_mid = nullptr;
    __nv_bfloat16* d_final_out = nullptr;

    std::vector<__nv_bfloat16*> d_k_cache;
    std::vector<__nv_bfloat16*> d_v_cache;
    __nv_bfloat16* d_kdn_kv_contig = nullptr;

    float* d_rope_cap_cos = nullptr;
    float* d_rope_cap_sin = nullptr;
    float* d_rope_img_cos = nullptr;
    float* d_rope_img_sin = nullptr;
    float* d_rope_uni_cos = nullptr;
    float* d_rope_uni_sin = nullptr;
    float* d_te_rope_cos = nullptr;
    float* d_te_rope_sin = nullptr;

    int mod_row_stride = 0;
    float* d_mod_table = nullptr;
    float* d_clean_mod_row = nullptr;
    __nv_bfloat16* d_temb_in = nullptr;
    __nv_bfloat16* d_temb_mid = nullptr;
    __nv_bfloat16* d_temb_out = nullptr;
    __nv_bfloat16* d_mod_proj = nullptr;

    __nv_bfloat16* d_vae_a = nullptr;
    __nv_bfloat16* d_vae_b = nullptr;
    __nv_bfloat16* d_vae_res = nullptr;
    __nv_bfloat16* d_vae_col = nullptr;
    __nv_bfloat16* d_vae_gemm = nullptr;
    uint8_t* d_vae_rgb = nullptr;

    struct SubGraphSetKey {
        int s_q = 0;
        int s_kv = 0;
        int kv_write_off = 0;
        int q_global_off = 0;
        int s_prefix = 0;
        int mask_mode = 0;
        int prefix_clean_toks = 0;
        bool operator==(const SubGraphSetKey& o) const {
            return s_q == o.s_q && s_kv == o.s_kv && kv_write_off == o.kv_write_off &&
                   q_global_off == o.q_global_off && s_prefix == o.s_prefix &&
                   mask_mode == o.mask_mode && prefix_clean_toks == o.prefix_clean_toks;
        }
    };
    SubGraphSetKey active_graph_key{};
    bool subgraphs_ready = false;
    std::vector<cudaGraph_t> subgraphs;
    std::vector<cudaGraphExec_t> subgraph_execs;

    std::atomic<int> pause_action{0};
    std::atomic<int64_t> pause_req_ns{0};
    std::atomic<double> last_pause_lat_ms{0.0};
    std::atomic<int> in_subgraph_loop{0};
    std::atomic<int> parked_at_yield{0};
    std::mutex yield_mu;
    std::condition_variable yield_cv;
    std::condition_variable yield_ack_cv;
    std::mutex engine_mu;

    void destroy_subgraphs() {
        for (auto ex : subgraph_execs) { if (ex) cudaGraphExecDestroy(ex); }
        for (auto g : subgraphs) { if (g) cudaGraphDestroy(g); }
        subgraph_execs.clear();
        subgraphs.clear();
        subgraphs_ready = false;
    }

    ~QImg21EngineHandle() {
        destroy_subgraphs();
        gemm.destroy();
        kdn.release();
        arena.release();
        weight_slab.release();
        te_st_mmap.close();
        if (h_pinned_steps) { cudaFreeHost(h_pinned_steps); h_pinned_steps = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    bool stage_f32_vec(const ominix::img21::SafetensorsMmapDir& st, const std::string& name, float*& dst_ptr,
                       float add_b = 0.0f, float mul_s = 1.0f) {
        std::vector<float> h;
        if (!st.read_f32(name, h, add_b, mul_s)) return false;
        weight_slab.stage_blob(h.data(), h.size() * sizeof(float), reinterpret_cast<void**>(&dst_ptr));
        return true;
    }

    bool stage_bf16_vec(const ominix::img21::SafetensorsMmapDir& st, const std::string& name, __nv_bfloat16*& dst_ptr) {
        std::vector<uint16_t> h;
        if (!st.read_bf16(name, h)) return false;
        weight_slab.stage_blob(h.data(), h.size() * sizeof(uint16_t), reinterpret_cast<void**>(&dst_ptr));
        return true;
    }

    bool stage_linear_concat(
        const ominix::img21::SafetensorsMmapDir& st,
        const std::vector<std::string>& w_names,
        const std::string& bias_name,
        bool quant_fp8,
        ominix::img21::LinearWeight& lw) {
        int64_t K_dim = -1;
        int64_t N_tot = 0;
        for (const auto& nm : w_names) {
            const auto* ti = st.info(nm);
            if (!ti || ti->shape.size() < 2) {
                std::fprintf(stderr, "[loader] bad linear weight %s\n", nm.c_str());
                return false;
            }
            int64_t n_cur = ti->shape[0];
            int64_t k_cur = 1;
            for (size_t ax = 1; ax < ti->shape.size(); ++ax) k_cur *= ti->shape[ax];
            if (K_dim < 0) K_dim = k_cur;
            else if (K_dim != k_cur) return false;
            N_tot += n_cur;
        }
        lw.N = static_cast<int>(N_tot);
        lw.K = static_cast<int>(K_dim);
        lw.is_fp8 = quant_fp8 && ((lw.K % 16) == 0) && ((lw.N % 16) == 0);

        if (lw.is_fp8) {
            std::vector<uint8_t> w_fp8(static_cast<size_t>(N_tot) * K_dim);
            std::vector<float> sc(static_cast<size_t>(N_tot), 1.0f);
            int64_t row_off = 0;
            for (const auto& nm : w_names) {
                std::vector<float> wf;
                if (!st.read_f32(nm, wf)) return false;
                int64_t ni = static_cast<int64_t>(wf.size()) / K_dim;
                #pragma omp parallel for schedule(static)
                for (int64_t r = 0; r < ni; ++r) {
                    const float* sr = wf.data() + r * K_dim;
                    float amax = 0.0f;
                    for (int64_t c = 0; c < K_dim; ++c) amax = std::max(amax, std::fabs(sr[c]));
                    float s = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                    float inv_s = 1.0f / s;
                    sc[row_off + r] = s;
                    uint8_t* dr = w_fp8.data() + (row_off + r) * K_dim;
                    for (int64_t c = 0; c < K_dim; ++c) {
                        dr[c] = ominix::img21::host_f32_to_fp8_e4m3(sr[c] * inv_s);
                    }
                }
                row_off += ni;
            }
            weight_slab.stage_blob(w_fp8.data(), w_fp8.size(), &lw.d_w);
            weight_slab.stage_blob(sc.data(), sc.size() * sizeof(float), reinterpret_cast<void**>(&lw.d_scale_w));
        } else {
            std::vector<uint16_t> w_bf16(static_cast<size_t>(N_tot) * K_dim);
            int64_t elem_off = 0;
            for (const auto& nm : w_names) {
                std::vector<uint16_t> part;
                if (!st.read_bf16(nm, part)) return false;
                std::memcpy(w_bf16.data() + elem_off, part.data(), part.size() * sizeof(uint16_t));
                elem_off += static_cast<int64_t>(part.size());
            }
            weight_slab.stage_blob(w_bf16.data(), w_bf16.size() * sizeof(uint16_t), &lw.d_w);
        }

        if (!bias_name.empty() && st.has(bias_name)) {
            if (!stage_f32_vec(st, bias_name, lw.d_bias)) return false;
        }
        return true;
    }

    bool stage_vae_conv(const ominix::img21::SafetensorsMmapDir& st, const std::string& prefix, int ic, int oc, int k,
                        ominix::img21::VaeConvWeight& cw) {
        cw.ic = ic; cw.oc = oc; cw.k = k;
        std::vector<uint16_t> wbf;
        if (!st.read_bf16(prefix + ".weight", wbf)) return false;
        if (static_cast<int64_t>(wbf.size()) != static_cast<int64_t>(oc) * ic * k * k) {
            std::fprintf(stderr, "[vae] shape mismatch on %s.weight: got %zu expected %lld\n",
                         prefix.c_str(), wbf.size(), static_cast<long long>(oc) * ic * k * k);
            return false;
        }
        weight_slab.stage_blob(wbf.data(), wbf.size() * sizeof(uint16_t), reinterpret_cast<void**>(&cw.d_w));
        if (st.has(prefix + ".bias")) {
            if (!stage_f32_vec(st, prefix + ".bias", cw.d_b)) return false;
        }
        return true;
    }

    bool stage_vae_resnet(const ominix::img21::SafetensorsMmapDir& st, const std::string& prefix, int ic, int oc,
                          bool pixel_rmsnorm, ominix::img21::VaeResnetWeight& rw) {
        rw.ic = ic; rw.oc = oc; rw.has_shortcut = (ic != oc);
        if (pixel_rmsnorm) {
            if (!stage_f32_vec(st, prefix + ".norm1.gamma", rw.d_norm1_g, 0.0f, std::sqrt(static_cast<float>(ic))) ||
                !stage_f32_vec(st, prefix + ".norm2.gamma", rw.d_norm2_g, 0.0f, std::sqrt(static_cast<float>(oc))))
                return false;
        } else {
            if (!stage_f32_vec(st, prefix + ".norm1.weight", rw.d_norm1_g) ||
                !stage_f32_vec(st, prefix + ".norm1.bias", rw.d_norm1_b) ||
                !stage_f32_vec(st, prefix + ".norm2.weight", rw.d_norm2_g) ||
                !stage_f32_vec(st, prefix + ".norm2.bias", rw.d_norm2_b))
                return false;
        }
        if (!stage_vae_conv(st, prefix + ".conv1", ic, oc, 3, rw.conv1) ||
            !stage_vae_conv(st, prefix + ".conv2", oc, oc, 3, rw.conv2))
            return false;
        if (rw.has_shortcut) {
            if (!stage_vae_conv(st, prefix + ".conv_shortcut", ic, oc, 1, rw.shortcut)) return false;
        }
        return true;
    }

    bool load_all_weights(const QImg21Config* cfg) {
        // 1. Parse transformer/config.json to auto-detect ZImageTransformer2DModel vs QwenImage21Transformer2DModel
        std::ifstream tcfg_fs(model_dir + "/transformer/config.json");
        if (!tcfg_fs) {
            std::fprintf(stderr, "[qimg21] cannot open %s/transformer/config.json\n", model_dir.c_str());
            return false;
        }
        auto tcfg = nlohmann::json::parse(tcfg_fs);
        arch_name_str = tcfg.value("_class_name", "ZImageTransformer2DModel");
        if (arch_name_str.find("QwenImage21") != std::string::npos) {
            arch = ominix::img21::ARCH_QWEN_IMAGE21;
            canonical_model_id = "Qwen/Qwen-Image-2.1";
            n_heads = tcfg.value("num_attention_heads", 32);
            n_kv_heads = n_heads;
            head_dim = tcfg.value("attention_head_dim", 128);
            D = n_heads * head_dim;
            int mlp_ratio = tcfg.value("mlp_ratio", 3);
            INTER = D * mlp_ratio;
            n_layers = tcfg.value("num_layers", 32);
            n_refiner_layers = 0;
            in_channels = tcfg.value("in_channels", 64);
            patch_size = tcfg.value("patch_size", 1);
            patch_dim = patch_size * patch_size * in_channels;
            cap_feat_dim = tcfg.value("context_in_dim", 4096);
            adaln_dim = D;
            norm_eps = tcfg.value("eps", 1.0e-6f);
            rope_theta = 10000.0f;
            t_scale = 1000.0f;
            if (tcfg.contains("axes_dims_rope") && tcfg["axes_dims_rope"].size() == 3) {
                for (int i = 0; i < 3; ++i) axes_dims[i] = tcfg["axes_dims_rope"][i].get<int>();
            } else {
                axes_dims[0] = 16; axes_dims[1] = 56; axes_dims[2] = 56;
            }
        } else {
            arch = ominix::img21::ARCH_ZIMAGE;
            canonical_model_id = "Tongyi-MAI/Z-Image-Turbo";
            D = tcfg.value("dim", 3840);
            n_heads = tcfg.value("n_heads", 30);
            n_kv_heads = tcfg.value("n_kv_heads", 30);
            head_dim = D / n_heads;
            INTER = static_cast<int>((static_cast<int64_t>(D) * 8) / 3); // 10240
            n_layers = tcfg.value("n_layers", 30);
            n_refiner_layers = tcfg.value("n_refiner_layers", 2);
            in_channels = tcfg.value("in_channels", 16);
            patch_size = (tcfg.contains("all_patch_size") && !tcfg["all_patch_size"].empty())
                         ? tcfg["all_patch_size"][0].get<int>() : 2;
            patch_dim = patch_size * patch_size * in_channels; // 64
            cap_feat_dim = tcfg.value("cap_feat_dim", 2560);
            adaln_dim = std::min(D, 256);
            norm_eps = tcfg.value("norm_eps", 1.0e-5f);
            rope_theta = tcfg.value("rope_theta", 256.0f);
            t_scale = tcfg.value("t_scale", 1000.0f);
            if (tcfg.contains("axes_dims") && tcfg["axes_dims"].size() == 3) {
                for (int i = 0; i < 3; ++i) axes_dims[i] = tcfg["axes_dims"][i].get<int>();
            }
        }

        // Parse scheduler/scheduler_config.json
        std::ifstream scfg_fs(model_dir + "/scheduler/scheduler_config.json");
        if (scfg_fs) {
            auto scfg = nlohmann::json::parse(scfg_fs);
            sched_shift = scfg.value("shift", (arch == ominix::img21::ARCH_ZIMAGE) ? 3.0f : 1.0f);
            sched_dynamic = scfg.value("use_dynamic_shifting", false);
            sched_base_seq = scfg.value("base_image_seq_len", 256.0f);
            sched_max_seq = scfg.value("max_image_seq_len", 8192.0f);
            sched_base_shift = scfg.value("base_shift", 0.5f);
            sched_max_shift = scfg.value("max_shift", 0.9f);
            if (scfg.contains("shift_terminal") && !scfg["shift_terminal"].is_null()) {
                sched_shift_terminal = scfg["shift_terminal"].get<float>();
            }
        }

        // 2. Stage DiT weights from transformer/*.safetensors
        ominix::img21::SafetensorsMmapDir dit_st;
        if (!dit_st.open_dir(model_dir + "/transformer")) return false;

        if (arch == ominix::img21::ARCH_ZIMAGE) {
            std::string pk = std::to_string(patch_size) + "-1";
            if (!stage_linear_concat(dit_st, {"all_x_embedder." + pk + ".weight"}, "all_x_embedder." + pk + ".bias", false, w_x_embed) ||
                !stage_bf16_vec(dit_st, "x_pad_token", d_x_pad_tok) ||
                !stage_f32_vec(dit_st, "cap_embedder.0.weight", d_cap_norm_w) ||
                !stage_linear_concat(dit_st, {"cap_embedder.1.weight"}, "cap_embedder.1.bias", false, w_cap_in1) ||
                !stage_bf16_vec(dit_st, "cap_pad_token", d_cap_pad_tok) ||
                !stage_linear_concat(dit_st, {"t_embedder.mlp.0.weight"}, "t_embedder.mlp.0.bias", false, w_t_mlp0) ||
                !stage_linear_concat(dit_st, {"t_embedder.mlp.2.weight"}, "t_embedder.mlp.2.bias", false, w_t_mlp2) ||
                !stage_linear_concat(dit_st, {"all_final_layer." + pk + ".adaLN_modulation.1.weight"},
                                     "all_final_layer." + pk + ".adaLN_modulation.1.bias", false, w_final_adaln) ||
                !stage_linear_concat(dit_st, {"all_final_layer." + pk + ".linear.weight"},
                                     "all_final_layer." + pk + ".linear.bias", false, w_final_proj)) {
                std::fprintf(stderr, "[qimg21] failed loading Z-Image shared weights\n");
                return false;
            }

            auto load_zblock = [&](const std::string& p, bool modulated, ominix::img21::DiTBlockWeights& b) -> bool {
                b.has_modulation = modulated;
                b.has_post_norms = true;
                if (modulated) {
                    if (!stage_linear_concat(dit_st, {p + "adaLN_modulation.0.weight"}, p + "adaLN_modulation.0.bias", false, b.adaln))
                        return false;
                }
                return stage_f32_vec(dit_st, p + "attention_norm1.weight", b.d_attn_norm1) &&
                       stage_f32_vec(dit_st, p + "attention_norm2.weight", b.d_attn_norm2) &&
                       stage_f32_vec(dit_st, p + "ffn_norm1.weight", b.d_ffn_norm1) &&
                       stage_f32_vec(dit_st, p + "ffn_norm2.weight", b.d_ffn_norm2) &&
                       stage_f32_vec(dit_st, p + "attention.norm_q.weight", b.d_norm_q) &&
                       stage_f32_vec(dit_st, p + "attention.norm_k.weight", b.d_norm_k) &&
                       stage_linear_concat(dit_st,
                           {p + "attention.to_q.weight", p + "attention.to_k.weight", p + "attention.to_v.weight"},
                           "", use_fp8, b.qkv) &&
                       stage_linear_concat(dit_st, {p + "attention.to_out.0.weight"}, "", use_fp8, b.o) &&
                       stage_linear_concat(dit_st,
                           {p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"},
                           "", use_fp8, b.gu) &&
                       stage_linear_concat(dit_st, {p + "feed_forward.w2.weight"}, "", use_fp8, b.dn);
            };

            context_refiners.resize(n_refiner_layers);
            noise_refiners.resize(n_refiner_layers);
            for (int i = 0; i < n_refiner_layers; ++i) {
                if (!load_zblock("context_refiner." + std::to_string(i) + ".", false, context_refiners[i])) return false;
                if (!load_zblock("noise_refiner." + std::to_string(i) + ".", true, noise_refiners[i])) return false;
            }
            main_layers.resize(n_layers);
            for (int i = 0; i < n_layers; ++i) {
                if (!load_zblock("layers." + std::to_string(i) + ".", true, main_layers[i])) return false;
            }
        } else {
            // Qwen-Image-2.1 (QwenImage21Transformer2DModel)
            if (!stage_linear_concat(dit_st, {"img_in.weight"}, "img_in.bias", false, w_x_embed) ||
                !stage_f32_vec(dit_st, "txt_in.text_norm.weight", d_cap_norm_w, /*add_b=*/1.0f) ||
                !stage_linear_concat(dit_st, {"txt_in.in_layer.weight"}, "txt_in.in_layer.bias", false, w_cap_in1) ||
                !stage_linear_concat(dit_st, {"txt_in.out_layer.weight"}, "txt_in.out_layer.bias", false, w_cap_in2) ||
                !stage_linear_concat(dit_st, {"time_text_embed.timestep_embedder.linear_1.weight"},
                                     "time_text_embed.timestep_embedder.linear_1.bias", false, w_t_mlp0) ||
                !stage_linear_concat(dit_st, {"time_text_embed.timestep_embedder.linear_2.weight"},
                                     "time_text_embed.timestep_embedder.linear_2.bias", false, w_t_mlp2) ||
                !stage_linear_concat(dit_st, {"modulation.1.weight"}, "modulation.1.bias", false, w_global_mod) ||
                !stage_linear_concat(dit_st, {"norm_out.linear.weight"}, "norm_out.linear.bias", false, w_final_adaln) ||
                !stage_linear_concat(dit_st, {"proj_out.weight"}, "proj_out.bias", false, w_final_proj)) {
                std::fprintf(stderr, "[qimg21] failed loading Qwen-Image-2.1 shared weights\n");
                return false;
            }
            main_layers.resize(n_layers);
            for (int i = 0; i < n_layers; ++i) {
                auto& b = main_layers[i];
                b.has_modulation = true;
                b.has_post_norms = false;
                std::string p = "transformer_blocks." + std::to_string(i) + ".";
                if (!stage_f32_vec(dit_st, p + "attn.norm_q.weight", b.d_norm_q) ||
                    !stage_f32_vec(dit_st, p + "attn.norm_k.weight", b.d_norm_k) ||
                    !stage_linear_concat(dit_st,
                        {p + "attn.to_q.weight", p + "attn.to_k.weight", p + "attn.to_v.weight"},
                        "", use_fp8, b.qkv) ||
                    !stage_linear_concat(dit_st, {p + "attn.to_out.0.weight"}, "", use_fp8, b.o) ||
                    !stage_linear_concat(dit_st,
                        {p + "img_mlp.gate_layer.weight", p + "img_mlp.proj.weight"},
                        "", use_fp8, b.gu) ||
                    !stage_linear_concat(dit_st, {p + "img_mlp.out.weight"}, "", use_fp8, b.dn)) {
                    std::fprintf(stderr, "[qimg21] failed loading Qwen-Image-2.1 layer %d\n", i);
                    return false;
                }
            }
        }
        dit_st.close();

        // 3. Stage Native C++17 Text Encoder (`Qwen3Model` or `Qwen3VLForConditionalGeneration`)
        if (cfg->load_text_encoder && ominix::img21::file_exists_str(model_dir + "/text_encoder/config.json")) {
            std::ifstream te_fs(model_dir + "/text_encoder/config.json");
            auto jte = nlohmann::json::parse(te_fs);
            nlohmann::json sub = jte.contains("text_config") ? jte["text_config"] : jte;
            te_D = sub.value("hidden_size", 2560);
            te_Hq = sub.value("num_attention_heads", 32);
            te_Hkv = sub.value("num_key_value_heads", 8);
            te_INTER = sub.value("intermediate_size", 9728);
            te_layers_total = sub.value("num_hidden_layers", 36);
            te_eps = sub.value("rms_norm_eps", 1.0e-6f);
            te_rope_theta = sub.value("rope_theta", (arch == ominix::img21::ARCH_QWEN_IMAGE21) ? 5000000.0 : 1000000.0);
            te_layers_run = (arch == ominix::img21::ARCH_ZIMAGE) ? (te_layers_total - 1) : te_layers_total;

            std::string tok_dir = ominix::img21::file_exists_str(model_dir + "/tokenizer/vocab.json")
                                  ? (model_dir + "/tokenizer")
                                  : (model_dir + "/processor");
            std::string vp = tok_dir + "/vocab.json";
            std::string mp = tok_dir + "/merges.txt";
            if (!ominix::img21::file_exists_str(mp) && ominix::img21::file_exists_str(tok_dir + "/tokenizer.json")) {
                vp = "/tmp/qimg21_vocab_extracted.json";
                mp = "/tmp/qimg21_merges_extracted.txt";
                ominix::img21::extract_tok_json_if_needed(tok_dir + "/tokenizer.json", vp, mp);
            }
            if (!tokenizer.load(vp, mp)) {
                std::fprintf(stderr, "[qimg21_te] failed loading BPE tokenizer from %s\n", tok_dir.c_str());
                return false;
            }
            if (!te_st_mmap.open_dir(model_dir + "/text_encoder")) return false;
            std::string lp_base = te_st_mmap.has("model.language_model.layers.0.input_layernorm.weight")
                                  ? "model.language_model.layers."
                                  : (te_st_mmap.has("model.layers.0.input_layernorm.weight") ? "model.layers." : "layers.");
            te_embed_tensor_name = te_st_mmap.has("model.language_model.embed_tokens.weight")
                                   ? "model.language_model.embed_tokens.weight"
                                   : (te_st_mmap.has("model.embed_tokens.weight") ? "model.embed_tokens.weight" : "embed_tokens.weight");

            if (arch == ominix::img21::ARCH_QWEN_IMAGE21) {
                // Compute system drop_idx matching QwenImage21Pipeline:
                // "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
                auto sys_body = tokenizer.encode("system\nComprehend and analyze the provided prompt.");
                auto nl_tok = tokenizer.encode("\n");
                te_drop_idx = 1 + static_cast<int>(sys_body.size()) + 1 + static_cast<int>(nl_tok.size());
            } else {
                te_drop_idx = 0;
            }

            te_layers.resize(te_layers_run);
            for (int il = 0; il < te_layers_run; ++il) {
                auto& L = te_layers[il];
                std::string p = lp_base + std::to_string(il) + ".";
                if (!stage_f32_vec(te_st_mmap, p + "input_layernorm.weight", L.d_in_ln) ||
                    !stage_f32_vec(te_st_mmap, p + "post_attention_layernorm.weight", L.d_post_ln) ||
                    !stage_f32_vec(te_st_mmap, p + "self_attn.q_norm.weight", L.d_q_norm) ||
                    !stage_f32_vec(te_st_mmap, p + "self_attn.k_norm.weight", L.d_k_norm) ||
                    !stage_linear_concat(te_st_mmap,
                        {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                        "", use_fp8, L.qkv) ||
                    !stage_linear_concat(te_st_mmap, {p + "self_attn.o_proj.weight"}, "", use_fp8, L.o) ||
                    !stage_linear_concat(te_st_mmap,
                        {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
                        "", use_fp8, L.gu) ||
                    !stage_linear_concat(te_st_mmap, {p + "mlp.down_proj.weight"}, "", use_fp8, L.dn)) {
                    std::fprintf(stderr, "[qimg21_te] failed loading text encoder layer %d\n", il);
                    return false;
                }
            }
            has_te = true;
        }

        // 4. Stage Native CUDA VAE (AutoencoderKL or AutoencoderKLQwenImage21)
        if (cfg->load_vae && ominix::img21::file_exists_str(model_dir + "/vae/config.json")) {
            std::ifstream vfs(model_dir + "/vae/config.json");
            auto jv = nlohmann::json::parse(vfs);
            std::string vcls = jv.value("_class_name", "AutoencoderKL");
            ominix::img21::SafetensorsMmapDir vst;
            if (!vst.open_dir(model_dir + "/vae")) return false;

            if (vcls.find("QwenImage21") != std::string::npos) {
                vae_num_groups = 0; // Pixel-channel RMSNorm
                auto lmean = jv.at("latents_mean").get<std::vector<float>>();
                auto lstd = jv.at("latents_std").get<std::vector<float>>();
                weight_slab.stage_blob(lmean.data(), lmean.size() * sizeof(float), reinterpret_cast<void**>(&d_vae_lat_mean));
                weight_slab.stage_blob(lstd.data(), lstd.size() * sizeof(float), reinterpret_cast<void**>(&d_vae_lat_std));

                vae_has_post_quant = vst.has("post_quant_conv.weight");
                if (vae_has_post_quant && !stage_vae_conv(vst, "post_quant_conv", 64, 64, 1, vae_post_quant)) return false;
                if (!stage_vae_conv(vst, "decoder.conv_in", 64, 1152, 3, vae_dec_conv_in) ||
                    !stage_vae_resnet(vst, "decoder.mid_block.resnets.0", 1152, 1152, true, vae_dec_mid0) ||
                    !stage_f32_vec(vst, "decoder.mid_block.attentions.0.norm.gamma", d_vae_mid_attn_g, 0.0f, std::sqrt(1152.0f)) ||
                    !stage_linear_concat(vst, {"decoder.mid_block.attentions.0.to_qkv.weight"},
                                         "decoder.mid_block.attentions.0.to_qkv.bias", false, vae_mid_qkv) ||
                    !stage_linear_concat(vst, {"decoder.mid_block.attentions.0.proj.weight"},
                                         "decoder.mid_block.attentions.0.proj.bias", false, vae_mid_out) ||
                    !stage_vae_resnet(vst, "decoder.mid_block.resnets.1", 1152, 1152, true, vae_dec_mid1) ||
                    !stage_f32_vec(vst, "decoder.norm_out.gamma", d_vae_dec_norm_g, 0.0f, std::sqrt(144.0f)) ||
                    !stage_vae_conv(vst, "decoder.conv_out", 144, 4, 3, vae_dec_conv_out)) {
                    std::fprintf(stderr, "[qimg21_vae] failed loading QwenImage21VAE decoder\n");
                    return false;
                }
                vae_mid_fused_qkv = true;
                const int dims[6] = {1152, 1152, 1152, 576, 288, 144};
                vae_dec_up.resize(5);
                for (int i = 0; i < 5; ++i) {
                    vae_dec_up[i].resnets.resize(3);
                    std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
                    if (!stage_vae_resnet(vst, p + "resnets.0", dims[i], dims[i + 1], true, vae_dec_up[i].resnets[0]) ||
                        !stage_vae_resnet(vst, p + "resnets.1", dims[i + 1], dims[i + 1], true, vae_dec_up[i].resnets[1]) ||
                        !stage_vae_resnet(vst, p + "resnets.2", dims[i + 1], dims[i + 1], true, vae_dec_up[i].resnets[2]))
                        return false;
                    if (i < 4) {
                        vae_dec_up[i].has_resample = true;
                        if (!stage_vae_conv(vst, p + "upsampler.resample.1", dims[i + 1], dims[i + 1], 3, vae_dec_up[i].resample_conv))
                            return false;
                    }
                }
            } else {
                // Flux-style AutoencoderKL (Z-Image-Turbo)
                vae_num_groups = jv.value("norm_num_groups", 32);
                vae_scaling_factor = jv.value("scaling_factor", 0.3611f);
                vae_shift_factor = jv.value("shift_factor", 0.1159f);
                if (!stage_vae_conv(vst, "decoder.conv_in", 16, 512, 3, vae_dec_conv_in) ||
                    !stage_vae_resnet(vst, "decoder.mid_block.resnets.0", 512, 512, false, vae_dec_mid0) ||
                    !stage_f32_vec(vst, "decoder.mid_block.attentions.0.group_norm.weight", d_vae_mid_attn_g) ||
                    !stage_f32_vec(vst, "decoder.mid_block.attentions.0.group_norm.bias", d_vae_mid_attn_b) ||
                    !stage_linear_concat(vst, {"decoder.mid_block.attentions.0.to_q.weight"},
                                         "decoder.mid_block.attentions.0.to_q.bias", false, vae_mid_q) ||
                    !stage_linear_concat(vst, {"decoder.mid_block.attentions.0.to_k.weight"},
                                         "decoder.mid_block.attentions.0.to_k.bias", false, vae_mid_k) ||
                    !stage_linear_concat(vst, {"decoder.mid_block.attentions.0.to_v.weight"},
                                         "decoder.mid_block.attentions.0.to_v.bias", false, vae_mid_v) ||
                    !stage_linear_concat(vst, {"decoder.mid_block.attentions.0.to_out.0.weight"},
                                         "decoder.mid_block.attentions.0.to_out.0.bias", false, vae_mid_out) ||
                    !stage_vae_resnet(vst, "decoder.mid_block.resnets.1", 512, 512, false, vae_dec_mid1) ||
                    !stage_f32_vec(vst, "decoder.conv_norm_out.weight", d_vae_dec_norm_g) ||
                    !stage_f32_vec(vst, "decoder.conv_norm_out.bias", d_vae_dec_norm_b) ||
                    !stage_vae_conv(vst, "decoder.conv_out", 128, 3, 3, vae_dec_conv_out)) {
                    std::fprintf(stderr, "[qimg21_vae] failed loading AutoencoderKL decoder\n");
                    return false;
                }
                const int up_dims[5] = {512, 512, 512, 256, 128};
                vae_dec_up.resize(4);
                for (int i = 0; i < 4; ++i) {
                    vae_dec_up[i].resnets.resize(3);
                    std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
                    if (!stage_vae_resnet(vst, p + "resnets.0", up_dims[i], up_dims[i + 1], false, vae_dec_up[i].resnets[0]) ||
                        !stage_vae_resnet(vst, p + "resnets.1", up_dims[i + 1], up_dims[i + 1], false, vae_dec_up[i].resnets[1]) ||
                        !stage_vae_resnet(vst, p + "resnets.2", up_dims[i + 1], up_dims[i + 1], false, vae_dec_up[i].resnets[2]))
                        return false;
                    if (i < 3) {
                        vae_dec_up[i].has_resample = true;
                        if (!stage_vae_conv(vst, p + "upsamplers.0.conv", up_dims[i + 1], up_dims[i + 1], 3, vae_dec_up[i].resample_conv))
                            return false;
                    }
                }

                // Also load AutoencoderKL Encoder for Native Multi-Reference Image Encoding!
                if (vst.has("encoder.conv_in.weight")) {
                    if (!stage_vae_conv(vst, "encoder.conv_in", 3, 128, 3, vae_enc_conv_in) ||
                        !stage_vae_resnet(vst, "encoder.mid_block.resnets.0", 512, 512, false, vae_enc_mid0) ||
                        !stage_f32_vec(vst, "encoder.mid_block.attentions.0.group_norm.weight", d_vae_enc_mid_g) ||
                        !stage_f32_vec(vst, "encoder.mid_block.attentions.0.group_norm.bias", d_vae_enc_mid_b) ||
                        !stage_linear_concat(vst, {"encoder.mid_block.attentions.0.to_q.weight"},
                                             "encoder.mid_block.attentions.0.to_q.bias", false, vae_enc_mid_q) ||
                        !stage_linear_concat(vst, {"encoder.mid_block.attentions.0.to_k.weight"},
                                             "encoder.mid_block.attentions.0.to_k.bias", false, vae_enc_mid_k) ||
                        !stage_linear_concat(vst, {"encoder.mid_block.attentions.0.to_v.weight"},
                                             "encoder.mid_block.attentions.0.to_v.bias", false, vae_enc_mid_v) ||
                        !stage_linear_concat(vst, {"encoder.mid_block.attentions.0.to_out.0.weight"},
                                             "encoder.mid_block.attentions.0.to_out.0.bias", false, vae_enc_mid_out) ||
                        !stage_vae_resnet(vst, "encoder.mid_block.resnets.1", 512, 512, false, vae_enc_mid1) ||
                        !stage_f32_vec(vst, "encoder.conv_norm_out.weight", d_vae_enc_norm_g) ||
                        !stage_f32_vec(vst, "encoder.conv_norm_out.bias", d_vae_enc_norm_b) ||
                        !stage_vae_conv(vst, "encoder.conv_out", 512, 32, 3, vae_enc_conv_out)) {
                        std::fprintf(stderr, "[qimg21_vae] failed loading AutoencoderKL encoder\n");
                        return false;
                    }
                    const int dn_dims[5] = {128, 128, 256, 512, 512};
                    vae_enc_down.resize(4);
                    for (int i = 0; i < 4; ++i) {
                        vae_enc_down[i].resnets.resize(2);
                        std::string p = "encoder.down_blocks." + std::to_string(i) + ".";
                        if (!stage_vae_resnet(vst, p + "resnets.0", dn_dims[i], dn_dims[i + 1], false, vae_enc_down[i].resnets[0]) ||
                            !stage_vae_resnet(vst, p + "resnets.1", dn_dims[i + 1], dn_dims[i + 1], false, vae_enc_down[i].resnets[1]))
                            return false;
                        if (i < 3) {
                            vae_enc_down[i].has_resample = true;
                            if (!stage_vae_conv(vst, p + "downsamplers.0.conv", dn_dims[i + 1], dn_dims[i + 1], 3, vae_enc_down[i].resample_conv))
                                return false;
                        }
                    }
                    vae_has_encoder = true;
                }
            }
            vst.close();
            has_vae = true;
        }

        // Commit entire SwapperWeightSlab to GPU HBM (+ pinned host mirror if enable_swapper)
        if (!weight_slab.commit_to_gpu(enable_swapper, stream)) return false;
        std::fprintf(stderr, "[qimg21] Loaded %s (%s): weight_slab=%.2f GiB (swapper=%d, te=%d, vae=%d)\n",
                     arch_name_str.c_str(), use_fp8 ? "SM120-FP8-E4M3" : "BF16",
                     static_cast<double>(weight_slab.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                     enable_swapper ? 1 : 0, has_te ? 1 : 0, has_vae ? 1 : 0);
        return true;
    }

    bool init_static_arena_and_kdn(const QImg21Config* cfg) {
        mod_row_stride = (n_refiner_layers + n_layers) * 4 * D + D;

        // Compute exact static arena capacity (~8.2 GiB on 96 GiB GPU -> zero online cudaMalloc!)
        const size_t kv_per_layer_bytes = static_cast<size_t>(n_kv_heads) * kMaxSeq * head_dim * sizeof(__nv_bfloat16);
        const int total_kv_layers = std::max(n_layers, 1);
        const size_t kdn_contig_bytes = static_cast<size_t>(n_layers) * 2 * n_kv_heads * kMaxKdnPrefix * head_dim * sizeof(__nv_bfloat16);

        // Max VAE feature map: [256, 1024, 1024] BF16 (or [576, 512, 512] in QwenImage21VAE) = 536,870,912 bytes (512 MiB)
        const size_t vae_feat_bytes = 288ULL * 1024ULL * 1024ULL * sizeof(__nv_bfloat16); // 576 MiB
        const size_t vae_col_bytes = 32ULL * 1024ULL * 512ULL * 9ULL * sizeof(__nv_bfloat16); // 288 MiB
        const size_t vae_gemm_bytes = 16384ULL * 16384ULL * sizeof(__nv_bfloat16); // 512 MiB

        const size_t arena_cap =
            (64ULL << 20) + // cublasLt workspace
            (static_cast<size_t>(total_kv_layers) * 2 * kv_per_layer_bytes) +
            kdn_contig_bytes +
            (3 * vae_feat_bytes + vae_col_bytes + vae_gemm_bytes) +
            (8192ULL << 20); // DiT activation + FP32 GEMM accumulator + modulation + RoPE tables (8 GiB headroom on 96 GiB GPU)

        if (!arena.init(arena_cap)) return false;

        auto carve_t = [&](auto*& ptr, size_t count) -> bool {
            using ElemT = std::remove_pointer_t<std::decay_t<decltype(ptr)>>;
            ptr = static_cast<ElemT*>(arena.carve(count * sizeof(ElemT), 256));
            return ptr != nullptr;
        };

        d_cublas_ws = arena.carve(64ULL << 20, 256);
        if (!d_cublas_ws) return false;
        if (!carve_t(d_one_f32, 4) || !carve_t(d_step_idx, 4)) return false;
        float one_h = 1.0f;
        cudaMemcpyAsync(d_one_f32, &one_h, sizeof(float), cudaMemcpyHostToDevice, stream);
        if (cudaHostAlloc(&h_pinned_steps, kMaxSteps * sizeof(int), cudaHostAllocPortable) != cudaSuccess) return false;
        for (int i = 0; i < kMaxSteps; ++i) h_pinned_steps[i] = i;

        if (!gemm.init(d_cublas_ws, 64ULL << 20, d_one_f32)) return false;

        const size_t max_D = 4096;
        const size_t max_I = 12288;
        if (!carve_t(d_latents_f32, 64ULL * 128 * 128) ||
            !carve_t(d_ref_latents_f32, 64ULL * 128 * 128) ||
            !carve_t(d_patches_bf16, static_cast<size_t>(kMaxSeq) * 64) ||
            !carve_t(d_x_seq, static_cast<size_t>(kMaxSeq) * max_D) ||
            !carve_t(d_cap_in, static_cast<size_t>(kMaxTeSeq) * max_D) ||
            !carve_t(d_cap_seq, static_cast<size_t>(kMaxTeSeq) * max_D) ||
            !carve_t(d_unified, static_cast<size_t>(kMaxSeq) * max_D) ||
            !carve_t(d_norm_buf, static_cast<size_t>(kMaxSeq) * max_D))
            return false;

        d_act_fp8 = arena.carve(static_cast<size_t>(kMaxSeq) * max_I, 256);
        if (!d_act_fp8) return false;
        if (!carve_t(d_act_scales, kMaxSeq) ||
            !carve_t(d_gemm_f32, static_cast<size_t>(kMaxSeq) * (2 * max_I)) ||
            !carve_t(d_qkv_buf, static_cast<size_t>(kMaxSeq) * (3 * max_D)) ||
            !carve_t(d_q_hm, 32ULL * kMaxSeq * 128) ||
            !carve_t(d_attn_out, static_cast<size_t>(kMaxSeq) * max_D) ||
            !carve_t(d_delta_buf, static_cast<size_t>(kMaxSeq) * max_D) ||
            !carve_t(d_gu_buf, static_cast<size_t>(kMaxSeq) * (2 * max_I)) ||
            !carve_t(d_ffn_mid, static_cast<size_t>(kMaxSeq) * max_I) ||
            !carve_t(d_final_out, static_cast<size_t>(kMaxSeq) * 64))
            return false;

        d_k_cache.resize(total_kv_layers, nullptr);
        d_v_cache.resize(total_kv_layers, nullptr);
        for (int il = 0; il < total_kv_layers; ++il) {
            if (!carve_t(d_k_cache[il], static_cast<size_t>(n_kv_heads) * kMaxSeq * head_dim) ||
                !carve_t(d_v_cache[il], static_cast<size_t>(n_kv_heads) * kMaxSeq * head_dim))
                return false;
        }
        if (!carve_t(d_kdn_kv_contig, static_cast<size_t>(n_layers) * 2 * n_kv_heads * kMaxKdnPrefix * head_dim))
            return false;

        if (!carve_t(d_rope_cap_cos, static_cast<size_t>(kMaxTeSeq) * 64) ||
            !carve_t(d_rope_cap_sin, static_cast<size_t>(kMaxTeSeq) * 64) ||
            !carve_t(d_rope_img_cos, static_cast<size_t>(kMaxSeq) * 64) ||
            !carve_t(d_rope_img_sin, static_cast<size_t>(kMaxSeq) * 64) ||
            !carve_t(d_rope_uni_cos, static_cast<size_t>(kMaxSeq) * 64) ||
            !carve_t(d_rope_uni_sin, static_cast<size_t>(kMaxSeq) * 64) ||
            !carve_t(d_te_rope_cos, static_cast<size_t>(kMaxTeSeq) * 64) ||
            !carve_t(d_te_rope_sin, static_cast<size_t>(kMaxTeSeq) * 64))
            return false;

        if (!carve_t(d_mod_table, static_cast<size_t>(kMaxSteps) * mod_row_stride) ||
            !carve_t(d_clean_mod_row, static_cast<size_t>(mod_row_stride)) ||
            !carve_t(d_temb_in, static_cast<size_t>(kMaxSteps + 1) * 256) ||
            !carve_t(d_temb_mid, static_cast<size_t>(kMaxSteps + 1) * 4096) ||
            !carve_t(d_temb_out, static_cast<size_t>(kMaxSteps + 1) * 4096) ||
            !carve_t(d_mod_proj, static_cast<size_t>(kMaxSteps + 1) * (4 * 4096)))
            return false;

        d_vae_a = static_cast<__nv_bfloat16*>(arena.carve(vae_feat_bytes, 256));
        d_vae_b = static_cast<__nv_bfloat16*>(arena.carve(vae_feat_bytes, 256));
        d_vae_res = static_cast<__nv_bfloat16*>(arena.carve(vae_feat_bytes, 256));
        d_vae_col = static_cast<__nv_bfloat16*>(arena.carve(vae_col_bytes, 256));
        d_vae_gemm = static_cast<__nv_bfloat16*>(arena.carve(vae_gemm_bytes, 256));
        d_vae_rgb = static_cast<uint8_t*>(arena.carve(1024ULL * 1024ULL * 3ULL, 256));
        if (!d_vae_a || !d_vae_b || !d_vae_res || !d_vae_col || !d_vae_gemm || !d_vae_rgb) return false;

        // Precompute 1D split-half RoPE table for Qwen3 / Qwen3-VL Text Encoder
        {
            std::vector<float> tcos(kMaxTeSeq * 64), tsin(kMaxTeSeq * 64);
            for (int pos = 0; pos < kMaxTeSeq; ++pos) {
                for (int k = 0; k < 64; ++k) {
                    double inv_f = 1.0 / std::pow(te_rope_theta, (2.0 * k) / 128.0);
                    double ang = static_cast<double>(pos) * inv_f;
                    tcos[pos * 64 + k] = static_cast<float>(std::cos(ang));
                    tsin[pos * 64 + k] = static_cast<float>(std::sin(ang));
                }
            }
            cudaMemcpyAsync(d_te_rope_cos, tcos.data(), tcos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_te_rope_sin, tsin.data(), tsin.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        }

        // Initialize 3-Tier SM120 FP8 KDN Store
        std::string l3_dir = (cfg->kdn_l3_dir && cfg->kdn_l3_dir[0])
                             ? std::string(cfg->kdn_l3_dir)
                             : "/mnt/arena/nvme/gaac-multimodal/kdn-l3/img21";
        size_t l1_b = (cfg->kdn_l1_max_bytes > 0) ? cfg->kdn_l1_max_bytes : (2ULL << 30);
        size_t l2_b = (cfg->kdn_l2_max_bytes > 0) ? cfg->kdn_l2_max_bytes : (8ULL << 30);
        size_t max_fp8_elems = static_cast<size_t>(n_layers) * 2 * n_kv_heads * kMaxKdnPrefix * head_dim;
        if (!kdn.init(l3_dir, l1_b, l2_b, max_fp8_elems)) return false;

        cudaStreamSynchronize(stream);
        std::fprintf(stderr, "[qimg21] AOT Static Scratch Arena ready: %.2f GiB used / %.2f GiB cap (0 online cudaMalloc)\n",
                     static_cast<double>(arena.used()) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(arena.capacity()) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    bool run_linear(
        const ominix::img21::LinearWeight& lw,
        const __nv_bfloat16* x_bf16,
        const void* x_fp8_opt,
        const float* x_scales_opt,
        __nv_bfloat16* y_bf16,
        int M) {
        if (lw.is_fp8) {
            const void* x_q = x_fp8_opt;
            const float* x_s = x_scales_opt;
            if (!x_q || !x_s) {
                ominix::img21::launch_quantize_bf16_to_fp8_rowwise(x_bf16, d_act_fp8, d_act_scales, M, lw.K, stream);
                x_q = d_act_fp8;
                x_s = d_act_scales;
            }
            if (gemm.gemm_fp8_per_tok_chan(lw.d_w, lw.d_scale_w, x_q, x_s, lw.d_bias, d_gemm_f32, y_bf16, M, lw.N, lw.K, stream)) {
                return true;
            }
        }
        return gemm.gemm_bf16(static_cast<const __nv_bfloat16*>(lw.d_w), x_bf16, lw.d_bias, y_bf16, M, lw.N, lw.K, stream);
    }

    // Native C++17 BPE + 36-Layer Qwen3 / Qwen3-VL Text Encoder -> writes [L_cap, te_D] BF16 into d_cap_in
    bool encode_prompt_native(const std::string& prompt, int& L_cap_out) {
        if (!has_te) return false;
        std::vector<int> ids;
        auto nl = tokenizer.encode("\n");
        if (arch == ominix::img21::ARCH_ZIMAGE) {
            // Exact match to ZImagePipeline:
            // "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            auto u_part = tokenizer.encode("user\n" + prompt);
            auto a_part = tokenizer.encode("assistant\n");
            ids.push_back(tok_im_start);
            ids.insert(ids.end(), u_part.begin(), u_part.end());
            ids.push_back(tok_im_end);
            ids.insert(ids.end(), nl.begin(), nl.end());
            ids.push_back(tok_im_start);
            ids.insert(ids.end(), a_part.begin(), a_part.end());
        } else {
            // Qwen-Image-2.1 chat template
            auto s_part = tokenizer.encode("system\nComprehend and analyze the provided prompt.");
            auto u_part = tokenizer.encode("user\n" + prompt);
            auto a_part = tokenizer.encode("assistant\n");
            ids.push_back(tok_im_start);
            ids.insert(ids.end(), s_part.begin(), s_part.end());
            ids.push_back(tok_im_end);
            ids.insert(ids.end(), nl.begin(), nl.end());
            ids.push_back(tok_im_start);
            ids.insert(ids.end(), u_part.begin(), u_part.end());
            ids.push_back(tok_im_end);
            ids.insert(ids.end(), nl.begin(), nl.end());
            ids.push_back(tok_im_start);
            ids.insert(ids.end(), a_part.begin(), a_part.end());
        }
        if (static_cast<int>(ids.size()) > kMaxTeSeq) ids.resize(kMaxTeSeq);
        const int S = static_cast<int>(ids.size());

        // Zero-VRAM mmap embed_tokens gather on CPU
        const auto* emb_ti = te_st_mmap.info(te_embed_tensor_name);
        const uint8_t* emb_raw = te_st_mmap.raw_ptr(te_embed_tensor_name);
        if (!emb_ti || !emb_raw) return false;
        std::vector<uint16_t> h_emb(static_cast<size_t>(S) * te_D);
        if (emb_ti->dtype == "BF16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(emb_raw);
            for (int i = 0; i < S; ++i) {
                std::memcpy(h_emb.data() + static_cast<size_t>(i) * te_D,
                            src + static_cast<size_t>(ids[i]) * te_D,
                            te_D * sizeof(uint16_t));
            }
        } else {
            const float* src = reinterpret_cast<const float*>(emb_raw);
            for (int i = 0; i < S; ++i) {
                for (int c = 0; c < te_D; ++c) {
                    h_emb[static_cast<size_t>(i) * te_D + c] =
                        ominix::img21::f32_to_bf16_word(src[static_cast<size_t>(ids[i]) * te_D + c]);
                }
            }
        }
        // Use d_x_seq [S, te_D] as TE hidden state scratch, d_k_cache[0] / d_v_cache[0] as TE KV scratch
        cudaMemcpyAsync(d_x_seq, h_emb.data(), h_emb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);

        for (int il = 0; il < te_layers_run; ++il) {
            const auto& L = te_layers[il];
            const bool q_fp8 = L.qkv.is_fp8;
            ominix::img21::launch_rmsnorm_adaln_quant(
                d_x_seq, L.d_in_ln, nullptr, nullptr, 0, 0, 0, nullptr,
                d_norm_buf, q_fp8 ? d_act_fp8 : nullptr, q_fp8 ? d_act_scales : nullptr,
                S, te_D, te_eps, false, stream);

            run_linear(L.qkv, d_norm_buf, q_fp8 ? d_act_fp8 : nullptr, q_fp8 ? d_act_scales : nullptr, d_qkv_buf, S);

            ominix::img21::launch_qk_rmsnorm_rope_scatter(
                d_qkv_buf, L.d_q_norm, L.d_k_norm, d_te_rope_cos, d_te_rope_sin,
                d_q_hm, d_k_cache[0], d_v_cache[0],
                S, te_Hq, te_Hkv, kMaxSeq, /*kv_write_offset=*/0, te_eps, /*split_half_rope=*/true, stream);

            ominix::img21::launch_flash_sdpa_wmma_bf16(
                d_q_hm, d_k_cache[0], d_v_cache[0], d_attn_out,
                S, S, kMaxSeq, te_Hq, te_Hkv, 0, 0, ominix::img21::ATTN_MASK_CAUSAL, true, stream);

            run_linear(L.o, d_attn_out, nullptr, nullptr, d_delta_buf, S);
            ominix::img21::launch_rmsnorm_gated_residual(
                d_x_seq, d_delta_buf, nullptr, nullptr, nullptr, 0, 0, 0, nullptr, S, te_D, te_eps, stream);

            const bool gu_fp8 = L.gu.is_fp8;
            ominix::img21::launch_rmsnorm_adaln_quant(
                d_x_seq, L.d_post_ln, nullptr, nullptr, 0, 0, 0, nullptr,
                d_norm_buf, gu_fp8 ? d_act_fp8 : nullptr, gu_fp8 ? d_act_scales : nullptr,
                S, te_D, te_eps, false, stream);

            run_linear(L.gu, d_norm_buf, gu_fp8 ? d_act_fp8 : nullptr, gu_fp8 ? d_act_scales : nullptr, d_gu_buf, S);

            const bool dn_fp8 = L.dn.is_fp8;
            ominix::img21::launch_swiglu_quant(
                d_gu_buf, d_ffn_mid, dn_fp8 ? d_act_fp8 : nullptr, dn_fp8 ? d_act_scales : nullptr, S, te_INTER, stream);

            run_linear(L.dn, d_ffn_mid, dn_fp8 ? d_act_fp8 : nullptr, dn_fp8 ? d_act_scales : nullptr, d_delta_buf, S);
            ominix::img21::launch_rmsnorm_gated_residual(
                d_x_seq, d_delta_buf, nullptr, nullptr, nullptr, 0, 0, 0, nullptr, S, te_D, te_eps, stream);
        }

        const int drop = std::min(te_drop_idx, S - 1);
        L_cap_out = S - drop;
        cudaMemcpyAsync(d_cap_in, d_x_seq + static_cast<size_t>(drop) * te_D,
                        static_cast<size_t>(L_cap_out) * te_D * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
        return true;
    }

    // Build FlowMatchEulerDiscreteScheduler sigmas[0..steps]
    std::vector<float> build_sigmas(int steps, int img_seq_len) const {
        std::vector<double> s(steps);
        for (int i = 0; i < steps; ++i) {
            if (arch == ominix::img21::ARCH_ZIMAGE) {
                // diffusers ZImagePipeline sets scheduler.sigma_min = 0.0 -> linspace(1.0, 0.0, steps) then shift!
                double raw = (steps > 1) ? (1.0 - static_cast<double>(i) / static_cast<double>(steps - 1)) : 1.0;
                if (sched_dynamic) {
                    double m = (sched_max_shift - sched_base_shift) / (sched_max_seq - sched_base_seq);
                    double b = sched_base_shift - m * sched_base_seq;
                    double emu = std::exp(img_seq_len * m + b);
                    s[i] = (raw <= 0.0) ? 0.0 : (emu / (emu + (1.0 / raw - 1.0)));
                } else {
                    double sh = static_cast<double>(sched_shift);
                    s[i] = (sh * raw) / (1.0 + (sh - 1.0) * raw);
                }
            } else {
                // Qwen-Image-2.1 dynamic exponential shifting
                double frac = (steps > 1) ? static_cast<double>(i) / static_cast<double>(steps - 1) : 0.0;
                double raw = 1.0 + frac * ((1.0 / static_cast<double>(steps)) - 1.0);
                double m = (sched_max_shift - sched_base_shift) / (sched_max_seq - sched_base_seq);
                double b = sched_base_shift - m * sched_base_seq;
                double emu = std::exp(img_seq_len * m + b);
                s[i] = (raw >= 1.0) ? 1.0 : (emu / (emu + (1.0 / raw - 1.0)));
            }
        }
        if (arch == ominix::img21::ARCH_QWEN_IMAGE21 && sched_shift_terminal > 0.0f && steps > 1) {
            double one_minus_last = 1.0 - s.back();
            double scale_f = one_minus_last / (1.0 - static_cast<double>(sched_shift_terminal));
            for (int i = 0; i < steps; ++i) s[i] = 1.0 - (1.0 - s[i]) / scale_f;
        }
        std::vector<float> out(steps + 1, 0.0f);
        for (int i = 0; i < steps; ++i) out[i] = static_cast<float>(s[i]);
        return out;
    }

    // Precompute all steps' AdaLN modulation scales & gates on GPU into d_mod_table & d_clean_mod_row (<0.15 ms!)
    void precompute_modulation_table(const std::vector<float>& sigmas, int steps) {
        const int rows = steps + 1; // row `steps` = clean conditioning timestep!
        std::vector<uint16_t> h_t256(static_cast<size_t>(rows) * 256);
        for (int r = 0; r < rows; ++r) {
            double t_val;
            if (arch == ominix::img21::ARCH_ZIMAGE) {
                // ZImagePipeline: timestep = (1000 - sigma*1000)/1000 = 1 - sigma; t_embedder(timestep * t_scale)
                // Clean omni token: t_clean = 1.0 * t_scale = 1000.0
                t_val = (r < steps) ? ((1.0 - static_cast<double>(sigmas[r])) * t_scale) : static_cast<double>(t_scale);
            } else {
                // Qwen-Image-2.1: t = sigma * 1000.0; clean text token: t = 0.0
                t_val = (r < steps) ? (static_cast<double>(sigmas[r]) * 1000.0) : 0.0;
            }
            for (int k = 0; k < 128; ++k) {
                double freq = std::exp(-std::log(10000.0) * static_cast<double>(k) / 128.0);
                double arg = t_val * freq;
                h_t256[r * 256 + k]       = ominix::img21::f32_to_bf16_word(static_cast<float>(std::cos(arg)));
                h_t256[r * 256 + 128 + k] = ominix::img21::f32_to_bf16_word(static_cast<float>(std::sin(arg)));
            }
        }
        cudaMemcpyAsync(d_temb_in, h_t256.data(), h_t256.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);

        // t_embedder MLP: Linear -> SiLU -> Linear
        run_linear(w_t_mlp0, d_temb_in, nullptr, nullptr, d_temb_mid, rows);
        ominix::img21::launch_silu_bf16(d_temb_mid, d_temb_mid, static_cast<int64_t>(rows) * w_t_mlp0.N, stream);
        run_linear(w_t_mlp2, d_temb_mid, nullptr, nullptr, d_temb_out, rows);

        if (arch == ominix::img21::ARCH_ZIMAGE) {
            for (int i = 0; i < n_refiner_layers; ++i) {
                run_linear(noise_refiners[i].adaln, d_temb_out, nullptr, nullptr, d_mod_proj, rows);
                int tot = rows * 4 * D;
                ominix::img21::finalize_mod_block_table_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    d_mod_proj, d_mod_table, d_clean_mod_row, steps, D, mod_row_stride, i * 4 * D);
            }
            for (int i = 0; i < n_layers; ++i) {
                run_linear(main_layers[i].adaln, d_temb_out, nullptr, nullptr, d_mod_proj, rows);
                int tot = rows * 4 * D;
                ominix::img21::finalize_mod_block_table_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    d_mod_proj, d_mod_table, d_clean_mod_row, steps, D, mod_row_stride, (n_refiner_layers + i) * 4 * D);
            }
            // FinalLayer: SiLU(adaln_input) -> Linear -> 1 + scale
            ominix::img21::launch_silu_bf16(d_temb_out, d_temb_mid, static_cast<int64_t>(rows) * adaln_dim, stream);
            run_linear(w_final_adaln, d_temb_mid, nullptr, nullptr, d_mod_proj, rows);
            int ftot = rows * D;
            ominix::img21::finalize_mod_final_layer_kernel<<<(ftot + 255) / 256, 256, 0, stream>>>(
                d_mod_proj, d_mod_table, d_clean_mod_row, steps, D, mod_row_stride, (n_refiner_layers + n_layers) * 4 * D);
        } else {
            // Qwen-Image-2.1: SiLU(temb) -> shared modulation.1 [rows, 4*D] replicated across all 32 layer slots + norm_out.linear
            ominix::img21::launch_silu_bf16(d_temb_out, d_temb_mid, static_cast<int64_t>(rows) * D, stream);
            run_linear(w_global_mod, d_temb_mid, nullptr, nullptr, d_mod_proj, rows);
            int tot = rows * 4 * D;
            for (int i = 0; i < n_layers; ++i) {
                ominix::img21::finalize_mod_block_table_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                    d_mod_proj, d_mod_table, d_clean_mod_row, steps, D, mod_row_stride, i * 4 * D);
            }
            run_linear(w_final_adaln, d_temb_mid, nullptr, nullptr, d_mod_proj, rows);
            int ftot = rows * D;
            ominix::img21::finalize_mod_final_layer_kernel<<<(ftot + 255) / 256, 256, 0, stream>>>(
                d_mod_proj, d_mod_table, d_clean_mod_row, steps, D, mod_row_stride, n_layers * 4 * D);
        }
    }

    // Build 3D Axial Complex-Pair RoPE (cos, sin) [len, 64] on host from integer 3D coordinates [len][3]
    void build_rope_3d_host(const std::vector<int>& pos3_flat, std::vector<float>& cos_out, std::vector<float>& sin_out) const {
        const int S = static_cast<int>(pos3_flat.size() / 3);
        cos_out.resize(static_cast<size_t>(S) * 64);
        sin_out.resize(static_cast<size_t>(S) * 64);

        double inv_f[3][32];
        for (int a = 0; a < 3; ++a) {
            int half_a = axes_dims[a] / 2;
            for (int k = 0; k < half_a; ++k) {
                inv_f[a][k] = 1.0 / std::pow(static_cast<double>(rope_theta), (2.0 * k) / static_cast<double>(axes_dims[a]));
            }
        }
        for (int s = 0; s < S; ++s) {
            int p_idx = 0;
            for (int a = 0; a < 3; ++a) {
                int coord = pos3_flat[s * 3 + a];
                int half_a = axes_dims[a] / 2;
                for (int k = 0; k < half_a; ++k) {
                    double ang = static_cast<double>(coord) * inv_f[a][k];
                    cos_out[static_cast<size_t>(s) * 64 + p_idx] = static_cast<float>(std::cos(ang));
                    sin_out[static_cast<size_t>(s) * 64 + p_idx] = static_cast<float>(std::sin(ang));
                    p_idx++;
                }
            }
        }
    }

    void run_dit_block(
        const ominix::img21::DiTBlockWeights& blk,
        __nv_bfloat16* seq_buf,
        const float* rope_cos,
        const float* rope_sin,
        __nv_bfloat16* k_cache_layer,
        __nv_bfloat16* v_cache_layer,
        int S_q,
        int S_kv,
        int kv_write_off,
        int q_global_off,
        int s_prefix,
        ominix::img21::AttnMaskMode mask_mode,
        bool causal_within_prefix,
        int mod_block_idx,
        int prefix_clean_tokens) {
        const bool emit_fp8 = blk.qkv.is_fp8;
        const float* mod_tbl = (mod_block_idx >= 0) ? d_mod_table : nullptr;
        const float* clean_mod = (mod_block_idx >= 0 && prefix_clean_tokens > 0) ? d_clean_mod_row : nullptr;
        const int base_col = (mod_block_idx >= 0) ? (mod_block_idx * 4 * D) : 0;

        ominix::img21::launch_rmsnorm_adaln_quant(
            seq_buf, blk.d_attn_norm1, mod_tbl, d_step_idx, mod_row_stride, base_col + 0 * D,
            prefix_clean_tokens, clean_mod,
            d_norm_buf, emit_fp8 ? d_act_fp8 : nullptr, emit_fp8 ? d_act_scales : nullptr,
            S_q, D, norm_eps, /*is_layernorm=*/(blk.d_attn_norm1 == nullptr), stream);

        run_linear(blk.qkv, d_norm_buf, emit_fp8 ? d_act_fp8 : nullptr, emit_fp8 ? d_act_scales : nullptr, d_qkv_buf, S_q);

        ominix::img21::launch_qk_rmsnorm_rope_scatter(
            d_qkv_buf, blk.d_norm_q, blk.d_norm_k, rope_cos, rope_sin,
            d_q_hm, k_cache_layer, v_cache_layer,
            S_q, n_heads, n_kv_heads, kMaxSeq, kv_write_off, norm_eps, /*split_half_rope=*/false, stream);

        ominix::img21::launch_flash_sdpa_wmma_bf16(
            d_q_hm, k_cache_layer, v_cache_layer, d_attn_out,
            S_q, S_kv, kMaxSeq, n_heads, n_kv_heads,
            q_global_off, s_prefix, mask_mode, causal_within_prefix, stream);

        run_linear(blk.o, d_attn_out, nullptr, nullptr, d_delta_buf, S_q);
        ominix::img21::launch_rmsnorm_gated_residual(
            seq_buf, d_delta_buf, blk.has_post_norms ? blk.d_attn_norm2 : nullptr,
            mod_tbl, d_step_idx, mod_row_stride, base_col + 1 * D,
            prefix_clean_tokens, clean_mod, S_q, D, norm_eps, stream);

        const bool ffn_fp8 = blk.gu.is_fp8;
        ominix::img21::launch_rmsnorm_adaln_quant(
            seq_buf, blk.d_ffn_norm1, mod_tbl, d_step_idx, mod_row_stride, base_col + 2 * D,
            prefix_clean_tokens, clean_mod,
            d_norm_buf, ffn_fp8 ? d_act_fp8 : nullptr, ffn_fp8 ? d_act_scales : nullptr,
            S_q, D, norm_eps, /*is_layernorm=*/(blk.d_ffn_norm1 == nullptr), stream);

        run_linear(blk.gu, d_norm_buf, ffn_fp8 ? d_act_fp8 : nullptr, ffn_fp8 ? d_act_scales : nullptr, d_gu_buf, S_q);

        const bool dn_fp8 = blk.dn.is_fp8;
        ominix::img21::launch_swiglu_quant(
            d_gu_buf, d_ffn_mid, dn_fp8 ? d_act_fp8 : nullptr, dn_fp8 ? d_act_scales : nullptr, S_q, INTER, stream);

        run_linear(blk.dn, d_ffn_mid, dn_fp8 ? d_act_fp8 : nullptr, dn_fp8 ? d_act_scales : nullptr, d_delta_buf, S_q);

        ominix::img21::launch_rmsnorm_gated_residual(
            seq_buf, d_delta_buf, blk.has_post_norms ? blk.d_ffn_norm2 : nullptr,
            mod_tbl, d_step_idx, mod_row_stride, base_col + 3 * D,
            prefix_clean_tokens, clean_mod, S_q, D, norm_eps, stream);
    }

    void check_yield_boundary(double& yield_wait_ms_acc, int& yield_cnt_acc) {
        int act = pause_action.load(std::memory_order_acquire);
        if (act == 0) return;

        auto t0 = clock_t_hr::now();
        cudaStreamSynchronize(stream);
        int64_t req_ns = pause_req_ns.load(std::memory_order_acquire);
        auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            clock_t_hr::now().time_since_epoch()).count();
        if (req_ns > 0 && now_ns >= req_ns) {
            last_pause_lat_ms.store(static_cast<double>(now_ns - req_ns) / 1.0e6, std::memory_order_release);
            pause_req_ns.store(0, std::memory_order_release);
        }
        yield_cnt_acc++;

        std::unique_lock<std::mutex> lk(yield_mu);
        parked_at_yield.store(1, std::memory_order_release);
        yield_ack_cv.notify_all();
        while ((act = pause_action.load(std::memory_order_acquire)) != 0) {
            if (act == 2 && !weight_slab.is_swapped_out()) {
                destroy_subgraphs();
                weight_slab.swap_out(stream);
            }
            yield_cv.wait_for(lk, std::chrono::milliseconds(2));
        }
        parked_at_yield.store(0, std::memory_order_release);
        if (weight_slab.is_swapped_out()) {
            weight_slab.swap_in(stream);
        }
        yield_wait_ms_acc += std::chrono::duration<double, std::milli>(clock_t_hr::now() - t0).count();
    }

    bool run_main_layers_subgraphs(
        __nv_bfloat16* seq_buf,
        const float* rope_cos,
        const float* rope_sin,
        int S_q, int S_kv, int kv_write_off, int q_global_off, int s_prefix,
        ominix::img21::AttnMaskMode mask_mode, bool causal_within_prefix,
        int prefix_clean_tokens,
        double& yield_wait_ms_acc, int& yield_cnt_acc, int& subgraphs_launched_acc) {
        const int blk_mod_base = n_refiner_layers;
        const int num_sg = (n_layers + subgraph_blocks - 1) / subgraph_blocks;

        const bool can_graph = use_cuda_graph && (seq_buf == d_unified) && (rope_cos == d_rope_uni_cos);
        SubGraphSetKey gkey{S_q, S_kv, kv_write_off, q_global_off, s_prefix, static_cast<int>(mask_mode), prefix_clean_tokens};

        if (can_graph && (!subgraphs_ready || !(active_graph_key == gkey))) {
            destroy_subgraphs();
            // Warmup 1 pass using temporary scratch copy so seq_buf is NOT mutated twice!
            cudaMemcpyAsync(d_x_seq, seq_buf, static_cast<size_t>(S_q) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            for (int il = 0; il < n_layers; ++il) {
                run_dit_block(main_layers[il], seq_buf, rope_cos, rope_sin,
                              d_k_cache[il], d_v_cache[il],
                              S_q, S_kv, kv_write_off, q_global_off, s_prefix,
                              mask_mode, causal_within_prefix, blk_mod_base + il, prefix_clean_tokens);
            }
            cudaMemcpyAsync(seq_buf, d_x_seq, static_cast<size_t>(S_q) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            cudaStreamSynchronize(stream);

            subgraphs.resize(num_sg, nullptr);
            subgraph_execs.resize(num_sg, nullptr);
            bool cap_ok = true;
            for (int sg = 0; sg < num_sg; ++sg) {
                int l0 = sg * subgraph_blocks;
                int l1 = std::min(n_layers, l0 + subgraph_blocks);
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cap_ok = false; break;
                }
                for (int il = l0; il < l1; ++il) {
                    run_dit_block(main_layers[il], seq_buf, rope_cos, rope_sin,
                                  d_k_cache[il], d_v_cache[il],
                                  S_q, S_kv, kv_write_off, q_global_off, s_prefix,
                                  mask_mode, causal_within_prefix, blk_mod_base + il, prefix_clean_tokens);
                }
                if (cudaStreamEndCapture(stream, &subgraphs[sg]) != cudaSuccess || !subgraphs[sg]) {
                    cap_ok = false; break;
                }
                if (cudaGraphInstantiate(&subgraph_execs[sg], subgraphs[sg], nullptr, nullptr, 0) != cudaSuccess) {
                    cap_ok = false; break;
                }
            }
            if (cap_ok) {
                active_graph_key = gkey;
                subgraphs_ready = true;
            } else {
                destroy_subgraphs();
            }
        }

        struct LoopScopeGuard {
            std::atomic<int>& cnt;
            std::condition_variable& ack_cv;
            LoopScopeGuard(std::atomic<int>& c, std::condition_variable& cv) : cnt(c), ack_cv(cv) {
                cnt.fetch_add(1, std::memory_order_acq_rel);
            }
            ~LoopScopeGuard() {
                cnt.fetch_sub(1, std::memory_order_acq_rel);
                ack_cv.notify_all();
            }
        } _loop_guard(in_subgraph_loop, yield_ack_cv);

        if (can_graph && subgraphs_ready) {
            for (int sg = 0; sg < num_sg; ++sg) {
                check_yield_boundary(yield_wait_ms_acc, yield_cnt_acc);
                if (!subgraphs_ready) {
                    for (int il = sg * subgraph_blocks; il < n_layers; ++il) {
                        check_yield_boundary(yield_wait_ms_acc, yield_cnt_acc);
                        run_dit_block(main_layers[il], seq_buf, rope_cos, rope_sin,
                                      d_k_cache[il], d_v_cache[il],
                                      S_q, S_kv, kv_write_off, q_global_off, s_prefix,
                                      mask_mode, causal_within_prefix, blk_mod_base + il, prefix_clean_tokens);
                        cudaStreamSynchronize(stream);
                    }
                    return true;
                }
                cudaGraphLaunch(subgraph_execs[sg], stream);
                cudaStreamSynchronize(stream);
                subgraphs_launched_acc++;
            }
            check_yield_boundary(yield_wait_ms_acc, yield_cnt_acc);
            return true;
        }

        for (int sg = 0; sg < num_sg; ++sg) {
            check_yield_boundary(yield_wait_ms_acc, yield_cnt_acc);
            int l0 = sg * subgraph_blocks;
            int l1 = std::min(n_layers, l0 + subgraph_blocks);
            for (int il = l0; il < l1; ++il) {
                run_dit_block(main_layers[il], seq_buf, rope_cos, rope_sin,
                              d_k_cache[il], d_v_cache[il],
                              S_q, S_kv, kv_write_off, q_global_off, s_prefix,
                              mask_mode, causal_within_prefix, blk_mod_base + il, prefix_clean_tokens);
            }
            cudaStreamSynchronize(stream);
        }
        check_yield_boundary(yield_wait_ms_acc, yield_cnt_acc);
        return true;
    }

    // ========================================================================
    // Native CUDA VAE Conv2d / Resnet / Mid-Attn / Decode / Encode
    // ========================================================================
    void run_vae_conv2d(const ominix::img21::VaeConvWeight& cw, const __nv_bfloat16* x_in, __nv_bfloat16* y_out,
                        int H_in, int W_in, int stride = 1, int pad_tl = -1) {
        if (pad_tl < 0) pad_tl = (cw.k == 3) ? 1 : 0;
        const int H_out = (cw.k == 3 && stride == 2 && pad_tl == 0) ? (H_in / 2) : ((H_in + 2 * pad_tl - cw.k) / stride + 1);
        const int W_out = (cw.k == 3 && stride == 2 && pad_tl == 0) ? (W_in / 2) : ((W_in + 2 * pad_tl - cw.k) / stride + 1);

        if (cw.k == 1 && stride == 1 && pad_tl == 0) {
            // Zero-im2col direct NCHW cuBLAS GEMM: Y_col[HW, oc] = X_col[HW, ic] * W_col[ic, oc]
            const int HW = H_in * W_in;
            cublasSetStream(gemm.blas(), stream);
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(gemm.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                         HW, cw.oc, cw.ic,
                         &alpha,
                         x_in, CUDA_R_16BF, HW,
                         cw.d_w, CUDA_R_16BF, cw.ic,
                         &beta,
                         y_out, CUDA_R_16BF, HW,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (cw.d_b) {
                int64_t tot = static_cast<int64_t>(cw.oc) * HW;
                ominix::img21::add_bias_1d_nchw_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
                    y_out, cw.d_b, cw.oc, HW);
            }
            return;
        }

        // Strip-tiled im2col + BF16 Tensor Core GEMM (fits inside 288 MiB d_vae_col at any spatial size up to 1024x1024!)
        const size_t k_col = static_cast<size_t>(cw.ic) * cw.k * cw.k;
        const size_t max_col_elems = 32ULL * 1024ULL * 512ULL * 9ULL;
        const int max_rows = std::max(1, static_cast<int>(max_col_elems / (static_cast<size_t>(W_out) * k_col)));

        for (int y0 = 0; y0 < H_out; y0 += max_rows) {
            int sh = std::min(max_rows, H_out - y0);
            int M_strip = sh * W_out;
            ominix::img21::launch_im2col_strip_bf16(x_in, d_vae_col, cw.ic, H_in, W_in, cw.k, stride, pad_tl, y0, sh, W_out, stream);
            gemm.gemm_bf16(cw.d_w, d_vae_col, nullptr, d_vae_gemm, M_strip, cw.oc, static_cast<int>(k_col), stream);
            ominix::img21::launch_col2nchw_strip_bias_bf16(d_vae_gemm, cw.d_b, y_out, cw.oc, H_out, W_out, y0, sh, stream);
        }
    }

    void run_vae_resnet(const ominix::img21::VaeResnetWeight& rw, __nv_bfloat16*& x_cur, __nv_bfloat16*& x_alt, int H, int W) {
        // d_vae_res holds activated/conv intermediate while x_cur holds residual input
        ominix::img21::launch_groupnorm_act_nchw_bf16(
            x_cur, rw.d_norm1_g, rw.d_norm1_b, d_vae_res, rw.ic, H, W, vae_num_groups, 1.0e-6f, true, stream);
        run_vae_conv2d(rw.conv1, d_vae_res, x_alt, H, W);

        ominix::img21::launch_groupnorm_act_nchw_bf16(
            x_alt, rw.d_norm2_g, rw.d_norm2_b, d_vae_res, rw.oc, H, W, vae_num_groups, 1.0e-6f, true, stream);
        run_vae_conv2d(rw.conv2, d_vae_res, x_alt, H, W);

        if (rw.has_shortcut) {
            run_vae_conv2d(rw.shortcut, x_cur, d_vae_res, H, W);
            ominix::img21::launch_add_inplace_bf16(x_alt, d_vae_res, static_cast<int64_t>(rw.oc) * H * W, stream);
        } else {
            ominix::img21::launch_add_inplace_bf16(x_alt, x_cur, static_cast<int64_t>(rw.oc) * H * W, stream);
        }
        std::swap(x_cur, x_alt);
    }

    void run_vae_mid_attn(
        __nv_bfloat16* x_cur, int C, int H, int W,
        const float* norm_g, const float* norm_b,
        bool fused_qkv,
        const ominix::img21::LinearWeight& l_qkv,
        const ominix::img21::LinearWeight& l_q,
        const ominix::img21::LinearWeight& l_k,
        const ominix::img21::LinearWeight& l_v,
        const ominix::img21::LinearWeight& l_out) {
        const int HW = H * W; // e.g. 128*128 = 16384
        ominix::img21::launch_groupnorm_act_nchw_bf16(x_cur, norm_g, norm_b, d_vae_res, C, H, W, vae_num_groups, 1.0e-6f, false, stream);
        ominix::img21::launch_nchw_to_hwc_bf16(d_vae_res, d_vae_col, C, HW, stream); // d_vae_col: [HW, C]

        __nv_bfloat16* q_ptr = d_vae_b;
        __nv_bfloat16* k_ptr = d_vae_b + static_cast<size_t>(HW) * C;
        __nv_bfloat16* v_ptr = d_vae_b + static_cast<size_t>(2 * HW) * C;
        if (fused_qkv) {
            // QwenImage21VAE: [HW, 3*C] -> de-interleave or use 1x1 conv
            run_linear(l_qkv, d_vae_col, nullptr, nullptr, d_vae_res, HW);
            // Transpose [HW, 3, C] -> 3 x [HW, C] via 2D strided copy
            cudaMemcpy2DAsync(q_ptr, C * 2, d_vae_res + 0 * C, 3 * C * 2, C * 2, HW, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpy2DAsync(k_ptr, C * 2, d_vae_res + 1 * C, 3 * C * 2, C * 2, HW, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpy2DAsync(v_ptr, C * 2, d_vae_res + 2 * C, 3 * C * 2, C * 2, HW, cudaMemcpyDeviceToDevice, stream);
        } else {
            run_linear(l_q, d_vae_col, nullptr, nullptr, q_ptr, HW);
            run_linear(l_k, d_vae_col, nullptr, nullptr, k_ptr, HW);
            run_linear(l_v, d_vae_col, nullptr, nullptr, v_ptr, HW);
        }

        // Scores [HW, HW] = Q [HW, C] @ K^T [C, HW] -> in col-major: Scores_col[HW, HW] = K_col^T[HW, C] * Q_col[C, HW]
        cublasSetStream(gemm.blas(), stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(gemm.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                     HW, HW, C,
                     &alpha,
                     k_ptr, CUDA_R_16BF, C,
                     q_ptr, CUDA_R_16BF, C,
                     &beta,
                     d_vae_gemm, CUDA_R_16BF, HW,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

        ominix::img21::launch_row_softmax_scale_bf16(d_vae_gemm, HW, HW, 1.0f / std::sqrt(static_cast<float>(C)), stream);

        // Attn [HW, C] = Scores [HW, HW] @ V [HW, C] -> col-major: Attn_col[C, HW] = V_col[C, HW] * Scores_col[HW, HW]
        cublasGemmEx(gemm.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                     C, HW, HW,
                     &alpha,
                     v_ptr, CUDA_R_16BF, C,
                     d_vae_gemm, CUDA_R_16BF, HW,
                     &beta,
                     d_vae_col, CUDA_R_16BF, C,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

        run_linear(l_out, d_vae_col, nullptr, nullptr, d_vae_res, HW);
        ominix::img21::launch_hwc_to_nchw_add_bf16(d_vae_res, x_cur, C, HW, stream);
    }

    bool decode_vae_to_rgb(const float* d_lat_f32, int H_lat, int W_lat, uint8_t* h_rgb_out) {
        if (!has_vae) return false;
        ominix::img21::launch_vae_pre_decode_latents(
            d_lat_f32, d_vae_lat_mean, d_vae_lat_std, vae_scaling_factor, vae_shift_factor,
            d_vae_b, in_channels, H_lat * W_lat, stream);

        __nv_bfloat16* x_cur = d_vae_a;
        __nv_bfloat16* x_alt = d_vae_b;
        if (vae_has_post_quant) {
            run_vae_conv2d(vae_post_quant, d_vae_b, d_vae_a, H_lat, W_lat);
            run_vae_conv2d(vae_dec_conv_in, d_vae_a, d_vae_b, H_lat, W_lat);
            std::swap(x_cur, x_alt);
        } else {
            run_vae_conv2d(vae_dec_conv_in, d_vae_b, d_vae_a, H_lat, W_lat);
        }

        int H = H_lat, W = W_lat;
        int mid_c = vae_dec_conv_in.oc;
        run_vae_resnet(vae_dec_mid0, x_cur, x_alt, H, W);
        run_vae_mid_attn(x_cur, mid_c, H, W, d_vae_mid_attn_g, d_vae_mid_attn_b,
                         vae_mid_fused_qkv, vae_mid_qkv, vae_mid_q, vae_mid_k, vae_mid_v, vae_mid_out);
        run_vae_resnet(vae_dec_mid1, x_cur, x_alt, H, W);

        double dummy_yw = 0.0;
        int dummy_yc = 0;
        for (size_t st = 0; st < vae_dec_up.size(); ++st) {
            for (const auto& rn : vae_dec_up[st].resnets) {
                if (pause_action.load(std::memory_order_acquire) != 0) {
                    check_yield_boundary(dummy_yw, dummy_yc);
                }
                run_vae_resnet(rn, x_cur, x_alt, H, W);
            }
            if (vae_dec_up[st].has_resample) {
                int out_c = vae_dec_up[st].resnets.back().oc;
                ominix::img21::launch_upsample_nearest2x_nchw_bf16(x_cur, x_alt, out_c, H, W, stream);
                H *= 2;
                W *= 2;
                run_vae_conv2d(vae_dec_up[st].resample_conv, x_alt, x_cur, H, W);
            }
        }

        int final_c = vae_dec_up.back().resnets.back().oc;
        ominix::img21::launch_groupnorm_act_nchw_bf16(
            x_cur, d_vae_dec_norm_g, d_vae_dec_norm_b, x_alt, final_c, H, W, vae_num_groups, 1.0e-6f, true, stream);
        run_vae_conv2d(vae_dec_conv_out, x_alt, x_cur, H, W);

        ominix::img21::launch_vae_post_decode_rgb_u8(x_cur, d_vae_rgb, H, W, stream);
        if (h_rgb_out) {
            cudaMemcpyAsync(h_rgb_out, d_vae_rgb, static_cast<size_t>(H) * W * 3, cudaMemcpyDeviceToHost, stream);
        }
        return true;
    }

    // Native CUDA VAE Encode RGB [H, W, 3] -> d_ref_latents_f32 [16, H/8, W/8]
    bool encode_rgb_to_latents(const uint8_t* h_rgb, int H, int W, float* d_lat_out) {
        if (!vae_has_encoder) return false;
        cudaMemcpyAsync(d_vae_rgb, h_rgb, static_cast<size_t>(H) * W * 3, cudaMemcpyHostToDevice, stream);
        ominix::img21::launch_vae_pre_encode_rgb_u8(d_vae_rgb, d_vae_b, H, W, stream);

        __nv_bfloat16* x_cur = d_vae_a;
        __nv_bfloat16* x_alt = d_vae_b;
        run_vae_conv2d(vae_enc_conv_in, d_vae_b, d_vae_a, H, W);

        int ch_h = H, ch_w = W;
        for (size_t st = 0; st < vae_enc_down.size(); ++st) {
            for (const auto& rn : vae_enc_down[st].resnets) {
                run_vae_resnet(rn, x_cur, x_alt, ch_h, ch_w);
            }
            if (vae_enc_down[st].has_resample) {
                // Downsample2D: asymmetric pad (0,1,0,1) + 3x3 stride-2 conv
                run_vae_conv2d(vae_enc_down[st].resample_conv, x_cur, x_alt, ch_h, ch_w, /*stride=*/2, /*pad_tl=*/0);
                std::swap(x_cur, x_alt);
                ch_h /= 2;
                ch_w /= 2;
            }
        }

        run_vae_resnet(vae_enc_mid0, x_cur, x_alt, ch_h, ch_w);
        run_vae_mid_attn(x_cur, 512, ch_h, ch_w, d_vae_enc_mid_g, d_vae_enc_mid_b,
                         false, vae_mid_qkv, vae_enc_mid_q, vae_enc_mid_k, vae_enc_mid_v, vae_enc_mid_out);
        run_vae_resnet(vae_enc_mid1, x_cur, x_alt, ch_h, ch_w);

        ominix::img21::launch_groupnorm_act_nchw_bf16(
            x_cur, d_vae_enc_norm_g, d_vae_enc_norm_b, x_alt, 512, ch_h, ch_w, vae_num_groups, 1.0e-6f, true, stream);
        run_vae_conv2d(vae_enc_conv_out, x_alt, x_cur, ch_h, ch_w);
        ominix::img21::launch_vae_post_encode_latents(x_cur, d_lat_out, vae_scaling_factor, vae_shift_factor,
                                                      in_channels, ch_h * ch_w, stream);
        return true;
    }

    // Prepare caption projection + context_refiner (if Z-Image) -> writes d_cap_seq [L_cap_pad, D] and d_rope_cap_{cos,sin}
    bool prepare_caption_branch(int L_cap, int& L_cap_pad_out) {
        if (arch == ominix::img21::ARCH_ZIMAGE) {
            L_cap_pad_out = ((L_cap + 31) / 32) * 32;
            if (L_cap < L_cap_pad_out) {
                // Repeat last valid caption row before RMSNorm+Linear, then overwrite with cap_pad_token
                for (int r = L_cap; r < L_cap_pad_out; ++r) {
                    cudaMemcpyAsync(d_cap_in + static_cast<size_t>(r) * cap_feat_dim,
                                    d_cap_in + static_cast<size_t>(L_cap - 1) * cap_feat_dim,
                                    cap_feat_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
                }
            }
            ominix::img21::launch_rmsnorm_adaln_quant(
                d_cap_in, d_cap_norm_w, nullptr, nullptr, 0, 0, 0, nullptr,
                d_norm_buf, nullptr, nullptr, L_cap_pad_out, cap_feat_dim, norm_eps, false, stream);
            run_linear(w_cap_in1, d_norm_buf, nullptr, nullptr, d_cap_seq, L_cap_pad_out);
            ominix::img21::launch_overwrite_pad_tokens_bf16(d_cap_seq, d_cap_pad_tok, L_cap, L_cap_pad_out, D, stream);

            std::vector<int> cpos(static_cast<size_t>(L_cap_pad_out) * 3, 0);
            for (int i = 0; i < L_cap; ++i) { cpos[i * 3 + 0] = 1 + i; }
            std::vector<float> ccos, csin;
            build_rope_3d_host(cpos, ccos, csin);
            cudaMemcpyAsync(d_rope_cap_cos, ccos.data(), ccos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_rope_cap_sin, csin.data(), csin.size() * sizeof(float), cudaMemcpyHostToDevice, stream);

            for (int i = 0; i < n_refiner_layers; ++i) {
                run_dit_block(context_refiners[i], d_cap_seq, d_rope_cap_cos, d_rope_cap_sin,
                              d_k_cache[0], d_v_cache[0],
                              L_cap_pad_out, L_cap_pad_out, 0, 0, 0,
                              ominix::img21::ATTN_MASK_NONE, false, /*mod_block_idx=*/-1, 0);
            }
        } else {
            // Qwen-Image-2.1: txt_in = out_layer(GELU_tanh(in_layer(ZeroCenterRMSNorm(txt))))
            L_cap_pad_out = L_cap;
            ominix::img21::launch_rmsnorm_adaln_quant(
                d_cap_in, d_cap_norm_w, nullptr, nullptr, 0, 0, 0, nullptr,
                d_norm_buf, nullptr, nullptr, L_cap, cap_feat_dim, norm_eps, false, stream);
            run_linear(w_cap_in1, d_norm_buf, nullptr, nullptr, d_delta_buf, L_cap);
            ominix::img21::launch_gelu_tanh_bf16(d_delta_buf, static_cast<int64_t>(L_cap) * D, stream);
            run_linear(w_cap_in2, d_delta_buf, nullptr, nullptr, d_cap_seq, L_cap);

            std::vector<int> cpos(static_cast<size_t>(L_cap) * 3, 0);
            for (int i = 0; i < L_cap; ++i) {
                cpos[i * 3 + 0] = i; cpos[i * 3 + 1] = i; cpos[i * 3 + 2] = i;
            }
            std::vector<float> ccos, csin;
            build_rope_3d_host(cpos, ccos, csin);
            cudaMemcpyAsync(d_rope_cap_cos, ccos.data(), ccos.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_rope_cap_sin, csin.data(), csin.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        }
        return true;
    }
};

// ============================================================================
// Public C ABI Implementation
// ============================================================================
extern "C" {

QImg21EngineHandle* qimg21_engine_create(const QImg21Config* cfg) {
    if (!cfg || !cfg->model_dir) return nullptr;
    cudaSetDevice(cfg->device_id);
    auto eng = std::make_unique<QImg21EngineHandle>();
    eng->model_dir = cfg->model_dir;
    eng->device_id = cfg->device_id;
    eng->use_fp8 = (cfg->use_fp8_gemm != 0);
    eng->use_cuda_graph = (cfg->use_cuda_graph != 0);
    eng->subgraph_blocks = (cfg->subgraph_blocks > 0) ? cfg->subgraph_blocks : 4;
    eng->enable_swapper = (cfg->enable_swapper != 0);

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    if (!eng->load_all_weights(cfg)) return nullptr;
    if (!eng->init_static_arena_and_kdn(cfg)) return nullptr;
    return eng.release();
}

void qimg21_engine_destroy(QImg21EngineHandle* eng) {
    delete eng;
}

const char* qimg21_engine_arch_name(const QImg21EngineHandle* eng) {
    return eng ? eng->arch_name_str.c_str() : "";
}

int qimg21_engine_set_yield(QImg21EngineHandle* eng, int pause_action) {
    if (!eng) return -1;
    if (pause_action > 0) {
        auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        eng->pause_req_ns.store(now_ns, std::memory_order_release);
        eng->pause_action.store(pause_action, std::memory_order_release);
        if (eng->in_subgraph_loop.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(eng->yield_mu);
            eng->yield_ack_cv.wait_for(lk, std::chrono::milliseconds(30), [&]() {
                return eng->parked_at_yield.load(std::memory_order_acquire) != 0 ||
                       eng->in_subgraph_loop.load(std::memory_order_acquire) == 0;
            });
        } else if (pause_action == 2 && eng->engine_mu.try_lock()) {
            cudaSetDevice(eng->device_id);
            if (!eng->weight_slab.is_swapped_out()) {
                eng->destroy_subgraphs();
                eng->weight_slab.swap_out(eng->stream);
            }
            eng->engine_mu.unlock();
        }
    } else {
        {
            std::lock_guard<std::mutex> lk(eng->yield_mu);
            eng->pause_action.store(0, std::memory_order_release);
        }
        eng->yield_cv.notify_all();
    }
    return 0;
}

double qimg21_engine_last_pause_latency_ms(const QImg21EngineHandle* eng) {
    return eng ? eng->last_pause_lat_ms.load(std::memory_order_acquire) : 0.0;
}

int qimg21_engine_swap_out(QImg21EngineHandle* eng, double* elapsed_ms_out) {
    if (!eng) return -1;
    std::lock_guard<std::mutex> lk(eng->engine_mu);
    cudaSetDevice(eng->device_id);
    auto t0 = std::chrono::high_resolution_clock::now();
    eng->destroy_subgraphs();
    bool ok = eng->weight_slab.swap_out(eng->stream);
    if (elapsed_ms_out) {
        *elapsed_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
    }
    return ok ? 0 : -1;
}

int qimg21_engine_swap_in(QImg21EngineHandle* eng, double* elapsed_ms_out) {
    if (!eng) return -1;
    std::lock_guard<std::mutex> lk(eng->engine_mu);
    cudaSetDevice(eng->device_id);
    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = eng->weight_slab.swap_in(eng->stream);
    if (elapsed_ms_out) {
        *elapsed_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
    }
    return ok ? 0 : -1;
}

int qimg21_engine_is_swapped_out(const QImg21EngineHandle* eng) {
    return (eng && eng->weight_slab.is_swapped_out()) ? 1 : 0;
}

int qimg21_generate_t2i(
    QImg21EngineHandle* eng,
    const char* prompt,
    int width,
    int height,
    int steps,
    uint64_t seed,
    const float* external_init_latents_f32,
    const float* external_cap_feats_f32,
    int external_cap_len,
    uint8_t* rgb_out,
    float* final_latents_f32_out,
    QImg21RunMetrics* metrics_out) {
    if (!eng || steps <= 0 || steps > QImg21EngineHandle::kMaxSteps) return -1;
    std::lock_guard<std::mutex> lk(eng->engine_mu);
    cudaSetDevice(eng->device_id);
    if (eng->weight_slab.is_swapped_out()) {
        if (!eng->weight_slab.swap_in(eng->stream)) return -2;
    }

    QImg21RunMetrics m{};
    m.l3_bypassed = 1; // Smart KDN policy: isolated one-shot prompt-only T2I automatically bypasses L3 SSD!
    m.runtime_cuda_mallocs = 0;

    const int vae_scale = (eng->arch == ominix::img21::ARCH_ZIMAGE) ? 8 : 16;
    width = (width / (vae_scale * eng->patch_size)) * (vae_scale * eng->patch_size);
    height = (height / (vae_scale * eng->patch_size)) * (vae_scale * eng->patch_size);
    const int H_lat = height / vae_scale;
    const int W_lat = width / vae_scale;
    const int H_t = H_lat / eng->patch_size;
    const int W_t = W_lat / eng->patch_size;
    const int ori_img_toks = H_t * W_t;
    const int S_img_pad = (eng->arch == ominix::img21::ARCH_ZIMAGE)
                          ? (((ori_img_toks + 31) / 32) * 32)
                          : ori_img_toks;
    const size_t lat_elems = static_cast<size_t>(eng->in_channels) * H_lat * W_lat;

    auto t_e2e0 = std::chrono::high_resolution_clock::now();

    // 1. Initialize noisy latents N(0, 1)
    if (external_init_latents_f32) {
        cudaMemcpyAsync(eng->d_latents_f32, external_init_latents_f32, lat_elems * sizeof(float),
                        cudaMemcpyHostToDevice, eng->stream);
    } else {
        std::vector<float> h_lat(lat_elems);
        std::mt19937 rng(static_cast<uint32_t>(seed));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < lat_elems; ++i) h_lat[i] = dist(rng);
        cudaMemcpyAsync(eng->d_latents_f32, h_lat.data(), lat_elems * sizeof(float),
                        cudaMemcpyHostToDevice, eng->stream);
    }

    // 2. Text Encoding (Native C++17 Qwen3/Qwen3-VL or external cap_feats for golden test)
    auto t_te0 = std::chrono::high_resolution_clock::now();
    int L_cap = 0;
    if (external_cap_feats_f32 && external_cap_len > 0) {
        L_cap = std::min(external_cap_len, QImg21EngineHandle::kMaxTeSeq);
        std::vector<uint16_t> h_cap_bf(static_cast<size_t>(L_cap) * eng->cap_feat_dim);
        for (size_t i = 0; i < h_cap_bf.size(); ++i) {
            h_cap_bf[i] = ominix::img21::f32_to_bf16_word(external_cap_feats_f32[i]);
        }
        cudaMemcpyAsync(eng->d_cap_in, h_cap_bf.data(), h_cap_bf.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, eng->stream);
    } else {
        if (!eng->encode_prompt_native(prompt ? prompt : "", L_cap)) return -3;
    }
    cudaStreamSynchronize(eng->stream);
    m.text_encode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t_te0).count();

    // 3. Caption refine + RoPE + Modulation Table precompute
    auto t_dit0 = std::chrono::high_resolution_clock::now();
    int L_cap_pad = 0;
    if (!eng->prepare_caption_branch(L_cap, L_cap_pad)) return -4;

    const int S_tot = S_img_pad + L_cap_pad;
    if (S_tot > QImg21EngineHandle::kMaxSeq) return -5;

    auto sigmas = eng->build_sigmas(steps, ori_img_toks);
    eng->precompute_modulation_table(sigmas, steps);

    // Image & Unified 3D Axial RoPE
    {
        std::vector<int> ipos(static_cast<size_t>(S_img_pad) * 3, 0);
        if (eng->arch == ominix::img21::ARCH_ZIMAGE) {
            for (int p = 0; p < ori_img_toks; ++p) {
                ipos[p * 3 + 0] = L_cap_pad + 1;
                ipos[p * 3 + 1] = p / W_t;
                ipos[p * 3 + 2] = p % W_t;
            }
        } else {
            int h_start = -(H_lat - H_lat / 2);
            int w_start = -(W_lat - W_lat / 2);
            for (int p = 0; p < ori_img_toks; ++p) {
                ipos[p * 3 + 0] = L_cap_pad;
                ipos[p * 3 + 1] = h_start + (p / W_t);
                ipos[p * 3 + 2] = w_start + (p % W_t);
            }
        }
        std::vector<float> icos, isin;
        eng->build_rope_3d_host(ipos, icos, isin);
        cudaMemcpyAsync(eng->d_rope_img_cos, icos.data(), icos.size() * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
        cudaMemcpyAsync(eng->d_rope_img_sin, isin.data(), isin.size() * sizeof(float), cudaMemcpyHostToDevice, eng->stream);

        if (eng->arch == ominix::img21::ARCH_ZIMAGE) {
            // Basic Z-Image unified order: [x (S_img_pad), cap (L_cap_pad)]
            cudaMemcpyAsync(eng->d_rope_uni_cos, eng->d_rope_img_cos,
                            static_cast<size_t>(S_img_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(eng->d_rope_uni_cos + static_cast<size_t>(S_img_pad) * 64, eng->d_rope_cap_cos,
                            static_cast<size_t>(L_cap_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(eng->d_rope_uni_sin, eng->d_rope_img_sin,
                            static_cast<size_t>(S_img_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(eng->d_rope_uni_sin + static_cast<size_t>(S_img_pad) * 64, eng->d_rope_cap_sin,
                            static_cast<size_t>(L_cap_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        } else {
            // Qwen-Image-2.1 unified order: [txt (L_cap_pad), img (S_img_pad)]
            cudaMemcpyAsync(eng->d_rope_uni_cos, eng->d_rope_cap_cos,
                            static_cast<size_t>(L_cap_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(eng->d_rope_uni_cos + static_cast<size_t>(L_cap_pad) * 64, eng->d_rope_img_cos,
                            static_cast<size_t>(S_img_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(eng->d_rope_uni_sin, eng->d_rope_cap_sin,
                            static_cast<size_t>(L_cap_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(eng->d_rope_uni_sin + static_cast<size_t>(L_cap_pad) * 64, eng->d_rope_img_sin,
                            static_cast<size_t>(S_img_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        }
    }

    // 4. Denoising Loop with N=4 Block Sub-Graph CUDA Graph Replay + step_yield!
    const int final_mod_col = (eng->n_refiner_layers + eng->n_layers) * 4 * eng->D;
    for (int step = 0; step < steps; ++step) {
        const float dt = sigmas[step + 1] - sigmas[step];
        // Z-Image terminal step can have dt == 0 (e.g. steps=9 last sigma 0.0 -> 0.0); still run exact step count for benchmark fairness!
        cudaMemcpyAsync(eng->d_step_idx, &eng->h_pinned_steps[step], sizeof(int), cudaMemcpyHostToDevice, eng->stream);

        ominix::img21::launch_patchify_nchw_to_seq_bf16(
            eng->d_latents_f32, eng->d_patches_bf16,
            eng->in_channels, H_lat, W_lat, eng->patch_size, S_img_pad, eng->stream);

        if (eng->arch == ominix::img21::ARCH_ZIMAGE) {
            eng->run_linear(eng->w_x_embed, eng->d_patches_bf16, nullptr, nullptr, eng->d_x_seq, S_img_pad);
            ominix::img21::launch_overwrite_pad_tokens_bf16(
                eng->d_x_seq, eng->d_x_pad_tok, ori_img_toks, S_img_pad, eng->D, eng->stream);

            for (int i = 0; i < eng->n_refiner_layers; ++i) {
                eng->run_dit_block(eng->noise_refiners[i], eng->d_x_seq, eng->d_rope_img_cos, eng->d_rope_img_sin,
                                   eng->d_k_cache[0], eng->d_v_cache[0],
                                   S_img_pad, S_img_pad, 0, 0, 0,
                                   ominix::img21::ATTN_MASK_NONE, false, /*mod_block_idx=*/i, 0);
            }

            cudaMemcpyAsync(eng->d_unified, eng->d_x_seq,
                            static_cast<size_t>(S_img_pad) * eng->D * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(eng->d_unified + static_cast<size_t>(S_img_pad) * eng->D, eng->d_cap_seq,
                            static_cast<size_t>(L_cap_pad) * eng->D * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, eng->stream);

            eng->run_main_layers_subgraphs(
                eng->d_unified, eng->d_rope_uni_cos, eng->d_rope_uni_sin,
                S_tot, S_tot, /*kv_write_off=*/0, /*q_global_off=*/0, /*s_prefix=*/0,
                ominix::img21::ATTN_MASK_NONE, false, /*prefix_clean_tokens=*/0,
                m.yield_wait_ms, m.yield_count, m.subgraphs_launched);

            // FinalLayer: LayerNorm(affine=false, eps=1e-6) * scale -> Linear(D -> patch_dim)
            ominix::img21::launch_rmsnorm_adaln_quant(
                eng->d_unified, nullptr, eng->d_mod_table, eng->d_step_idx, eng->mod_row_stride, final_mod_col,
                0, nullptr, eng->d_norm_buf, nullptr, nullptr, S_img_pad, eng->D, 1.0e-6f, /*is_layernorm=*/true, eng->stream);
            eng->run_linear(eng->w_final_proj, eng->d_norm_buf, nullptr, nullptr, eng->d_final_out, S_img_pad);

            ominix::img21::launch_unpatchify_and_euler_step(
                eng->d_final_out, eng->d_latents_f32, /*row_offset=*/0,
                eng->in_channels, H_lat, W_lat, eng->patch_size, dt, /*negate_model_out=*/true, eng->stream);
        } else {
            // Qwen-Image-2.1: Step 0 prefills [txt (clean) | img] with Block-Causal Prefix KV; Steps 1..N-1 run img-only Sub-Graph!
            if (step == 0) {
                cudaMemcpyAsync(eng->d_unified, eng->d_cap_seq,
                                static_cast<size_t>(L_cap_pad) * eng->D * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, eng->stream);
                eng->run_linear(eng->w_x_embed, eng->d_patches_bf16, nullptr, nullptr,
                                eng->d_unified + static_cast<size_t>(L_cap_pad) * eng->D, S_img_pad);

                for (int il = 0; il < eng->n_layers; ++il) {
                    eng->run_dit_block(eng->main_layers[il], eng->d_unified, eng->d_rope_uni_cos, eng->d_rope_uni_sin,
                                       eng->d_k_cache[il], eng->d_v_cache[il],
                                       S_tot, S_tot, 0, 0, L_cap_pad,
                                       ominix::img21::ATTN_MASK_BLOCK_CAUSAL, /*causal_within_prefix=*/true,
                                       il, /*prefix_clean_tokens=*/L_cap_pad);
                }
                ominix::img21::launch_rmsnorm_adaln_quant(
                    eng->d_unified + static_cast<size_t>(L_cap_pad) * eng->D, nullptr,
                    eng->d_mod_table, eng->d_step_idx, eng->mod_row_stride, final_mod_col,
                    0, nullptr, eng->d_norm_buf, nullptr, nullptr, S_img_pad, eng->D, 1.0e-6f, true, eng->stream);
                eng->run_linear(eng->w_final_proj, eng->d_norm_buf, nullptr, nullptr, eng->d_final_out, S_img_pad);
            } else {
                // Steps 1..N-1: Image-only Q [S_img_pad] attending to cached Prefix KV [0..L_cap_pad-1] + target KV [L_cap_pad..S_tot-1]!
                eng->run_linear(eng->w_x_embed, eng->d_patches_bf16, nullptr, nullptr, eng->d_unified, S_img_pad);
                if (step == 1) {
                    cudaMemcpyAsync(eng->d_rope_uni_cos, eng->d_rope_img_cos,
                                    static_cast<size_t>(S_img_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
                    cudaMemcpyAsync(eng->d_rope_uni_sin, eng->d_rope_img_sin,
                                    static_cast<size_t>(S_img_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
                }
                eng->run_main_layers_subgraphs(
                    eng->d_unified, eng->d_rope_uni_cos, eng->d_rope_uni_sin,
                    S_img_pad, S_tot, /*kv_write_off=*/L_cap_pad, /*q_global_off=*/L_cap_pad, /*s_prefix=*/L_cap_pad,
                    ominix::img21::ATTN_MASK_NONE, false, /*prefix_clean_tokens=*/0,
                    m.yield_wait_ms, m.yield_count, m.subgraphs_launched);

                ominix::img21::launch_rmsnorm_adaln_quant(
                    eng->d_unified, nullptr, eng->d_mod_table, eng->d_step_idx, eng->mod_row_stride, final_mod_col,
                    0, nullptr, eng->d_norm_buf, nullptr, nullptr, S_img_pad, eng->D, 1.0e-6f, true, eng->stream);
                eng->run_linear(eng->w_final_proj, eng->d_norm_buf, nullptr, nullptr, eng->d_final_out, S_img_pad);
            }
            ominix::img21::launch_unpatchify_and_euler_step(
                eng->d_final_out, eng->d_latents_f32, 0,
                eng->in_channels, H_lat, W_lat, eng->patch_size, dt, /*negate_model_out=*/false, eng->stream);
        }
        m.steps_executed++;
    }
    cudaStreamSynchronize(eng->stream);
    m.dit_denoise_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t_dit0).count() - m.yield_wait_ms;
    m.dit_per_step_ms = m.dit_denoise_ms / static_cast<double>(steps);

    if (final_latents_f32_out) {
        cudaMemcpyAsync(final_latents_f32_out, eng->d_latents_f32, lat_elems * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->stream);
    }

    // 5. Native CUDA VAE Decode
    if (rgb_out && eng->has_vae) {
        auto t_vae0 = std::chrono::high_resolution_clock::now();
        if (!eng->decode_vae_to_rgb(eng->d_latents_f32, H_lat, W_lat, rgb_out)) return -6;
        cudaStreamSynchronize(eng->stream);
        m.vae_decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_vae0).count();
    } else {
        cudaStreamSynchronize(eng->stream);
    }

    m.e2e_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t_e2e0).count();

    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    m.peak_vram_bytes = (tot_b >= free_b) ? (tot_b - free_b) : 0;
    m.static_arena_bytes = eng->arena.capacity();
    m.weight_vram_bytes = eng->weight_slab.vram_bytes();
    if (metrics_out) *metrics_out = m;
    return 0;
}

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
    QImg21RunMetrics* metrics_out) {
    if (!eng || steps <= 0 || steps > QImg21EngineHandle::kMaxSteps || num_refs <= 0) return -1;
    std::lock_guard<std::mutex> lk(eng->engine_mu);
    cudaSetDevice(eng->device_id);
    if (eng->weight_slab.is_swapped_out()) {
        if (!eng->weight_slab.swap_in(eng->stream)) return -2;
    }

    QImg21RunMetrics m{};
    m.l3_bypassed = (use_oasp_kdn == 0) ? 1 : 0;
    m.runtime_cuda_mallocs = 0;

    const int vae_scale = (eng->arch == ominix::img21::ARCH_ZIMAGE) ? 8 : 16;
    ref_w = (ref_w / (vae_scale * eng->patch_size)) * (vae_scale * eng->patch_size);
    ref_h = (ref_h / (vae_scale * eng->patch_size)) * (vae_scale * eng->patch_size);
    out_w = (out_w / (vae_scale * eng->patch_size)) * (vae_scale * eng->patch_size);
    out_h = (out_h / (vae_scale * eng->patch_size)) * (vae_scale * eng->patch_size);

    const int ref_H_lat = ref_h / vae_scale;
    const int ref_W_lat = ref_w / vae_scale;
    const int ref_H_t = ref_H_lat / eng->patch_size;
    const int ref_W_t = ref_W_lat / eng->patch_size;
    const int s_ref_each = (((ref_H_t * ref_W_t) + 31) / 32) * 32;

    const int out_H_lat = out_h / vae_scale;
    const int out_W_lat = out_w / vae_scale;
    const int out_H_t = out_H_lat / eng->patch_size;
    const int out_W_t = out_W_lat / eng->patch_size;
    const int ori_out_toks = out_H_t * out_W_t;
    const int S_target = (((ori_out_toks) + 31) / 32) * 32;
    const size_t out_lat_elems = static_cast<size_t>(eng->in_channels) * out_H_lat * out_W_lat;

    auto t_e2e0 = std::chrono::high_resolution_clock::now();

    // 1. Encode edit instruction prompt
    auto t_te0 = std::chrono::high_resolution_clock::now();
    int L_cap = 0;
    if (external_cap_feats_f32 && external_cap_len > 0) {
        L_cap = std::min(external_cap_len, QImg21EngineHandle::kMaxTeSeq);
        std::vector<uint16_t> h_cap_bf(static_cast<size_t>(L_cap) * eng->cap_feat_dim);
        for (size_t i = 0; i < h_cap_bf.size(); ++i) {
            h_cap_bf[i] = ominix::img21::f32_to_bf16_word(external_cap_feats_f32[i]);
        }
        cudaMemcpyAsync(eng->d_cap_in, h_cap_bf.data(), h_cap_bf.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, eng->stream);
    } else {
        if (!eng->encode_prompt_native(prompt ? prompt : "", L_cap)) return -3;
    }
    int L_cap_pad = 0;
    if (!eng->prepare_caption_branch(L_cap, L_cap_pad)) return -4;
    cudaStreamSynchronize(eng->stream);
    m.text_encode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t_te0).count();

    // Reference image Block-Causal Prefix length (invariant across edit turns & variants sharing ref images!)
    const int S_ref_prefix = num_refs * s_ref_each;
    const int S_full_prefix = S_ref_prefix + L_cap_pad;
    if (S_ref_prefix > QImg21EngineHandle::kMaxKdnPrefix || S_full_prefix + S_target > QImg21EngineHandle::kMaxSeq) {
        return -5;
    }

    auto sigmas = eng->build_sigmas(steps, ori_out_toks);
    eng->precompute_modulation_table(sigmas, steps);

    // Prepare seed noise for target output image
    {
        std::vector<float> h_lat(out_lat_elems);
        std::mt19937 rng(static_cast<uint32_t>(seed));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < out_lat_elems; ++i) h_lat[i] = dist(rng);
        cudaMemcpyAsync(eng->d_latents_f32, h_lat.data(), out_lat_elems * sizeof(float),
                        cudaMemcpyHostToDevice, eng->stream);
    }

    const int64_t per_layer_kv_elems = static_cast<int64_t>(eng->n_kv_heads) * S_ref_prefix * eng->head_dim;
    const int64_t total_kdn_elems = static_cast<int64_t>(eng->n_layers) * 2 * per_layer_kv_elems;
    std::string key_str = (kdn_key && kdn_key[0]) ? std::string(kdn_key) : "";
    std::string ctx_str = (ctx_id && ctx_id[0]) ? std::string(ctx_id) : "";

    int hit_tier = 0;
    if (use_oasp_kdn != 0 && !key_str.empty()) {
        auto t_kdn0 = std::chrono::high_resolution_clock::now();
        int got_sp = 0;
        hit_tier = eng->kdn.load_prefix_kv_to_bf16(key_str, eng->d_kdn_kv_contig, total_kdn_elems, got_sp, eng->stream);
        if (hit_tier > 0 && got_sp == S_ref_prefix) {
            for (int il = 0; il < eng->n_layers; ++il) {
                const __nv_bfloat16* k_src = eng->d_kdn_kv_contig + (static_cast<int64_t>(il) * 2 + 0) * per_layer_kv_elems;
                const __nv_bfloat16* v_src = eng->d_kdn_kv_contig + (static_cast<int64_t>(il) * 2 + 1) * per_layer_kv_elems;
                ominix::img21::launch_copy_kv_prefix_slice(
                    k_src, eng->d_k_cache[il], eng->n_kv_heads, S_ref_prefix, S_ref_prefix, QImg21EngineHandle::kMaxSeq, eng->stream);
                ominix::img21::launch_copy_kv_prefix_slice(
                    v_src, eng->d_v_cache[il], eng->n_kv_heads, S_ref_prefix, S_ref_prefix, QImg21EngineHandle::kMaxSeq, eng->stream);
            }
            cudaStreamSynchronize(eng->stream);
            m.kdn_hit_tier = hit_tier;
        } else {
            hit_tier = 0;
        }
        m.kdn_io_ms += std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_kdn0).count();
    }

    // 2. On KDN MISS (or Stateless HTTP every turn!): VAE-encode all `num_refs` reference images + 30L DiT Prefix Prefill!
    if (hit_tier == 0) {
        auto t_venc0 = std::chrono::high_resolution_clock::now();
        // Set step_idx = steps (clean conditioning row t_clean!)
        int clean_idx = steps;
        cudaMemcpyAsync(eng->d_step_idx, &clean_idx, sizeof(int), cudaMemcpyHostToDevice, eng->stream);

        std::vector<int> ref_pos(static_cast<size_t>(S_ref_prefix) * 3, 0);
        for (int r = 0; r < num_refs; ++r) {
            const uint8_t* rgb_r = ref_images_rgb + static_cast<size_t>(r) * ref_h * ref_w * 3;
            if (eng->vae_has_encoder && ref_images_rgb) {
                if (!eng->encode_rgb_to_latents(rgb_r, ref_h, ref_w, eng->d_ref_latents_f32)) return -6;
            }
            ominix::img21::launch_patchify_nchw_to_seq_bf16(
                eng->d_ref_latents_f32, eng->d_patches_bf16,
                eng->in_channels, ref_H_lat, ref_W_lat, eng->patch_size, s_ref_each, eng->stream);

            __nv_bfloat16* ref_tok_dst = eng->d_unified + static_cast<size_t>(r * s_ref_each) * eng->D;
            eng->run_linear(eng->w_x_embed, eng->d_patches_bf16, nullptr, nullptr, ref_tok_dst, s_ref_each);

            for (int p = 0; p < ref_H_t * ref_W_t; ++p) {
                int g = r * s_ref_each + p;
                ref_pos[g * 3 + 0] = 1 + r;
                ref_pos[g * 3 + 1] = p / ref_W_t;
                ref_pos[g * 3 + 2] = p % ref_W_t;
            }
        }
        cudaStreamSynchronize(eng->stream);
        m.ref_vae_encode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_venc0).count();

        auto t_pre0 = std::chrono::high_resolution_clock::now();
        std::vector<float> rcos, rsin;
        eng->build_rope_3d_host(ref_pos, rcos, rsin);
        cudaMemcpyAsync(eng->d_rope_img_cos, rcos.data(), rcos.size() * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
        cudaMemcpyAsync(eng->d_rope_img_sin, rsin.data(), rsin.size() * sizeof(float), cudaMemcpyHostToDevice, eng->stream);

        // Clean noise_refiner on reference image tokens
        for (int i = 0; i < eng->n_refiner_layers; ++i) {
            eng->run_dit_block(eng->noise_refiners[i], eng->d_unified, eng->d_rope_img_cos, eng->d_rope_img_sin,
                               eng->d_k_cache[0], eng->d_v_cache[0],
                               S_ref_prefix, S_ref_prefix, 0, 0, 0,
                               ominix::img21::ATTN_MASK_NONE, false, /*mod_block_idx=*/i, /*prefix_clean_tokens=*/S_ref_prefix);
        }

        // Main 30/32 DiT layers Block-Causal Prefix Prefill -> writes (K_ref, V_ref) into [0..S_ref_prefix-1] of all layers!
        for (int il = 0; il < eng->n_layers; ++il) {
            eng->run_dit_block(eng->main_layers[il], eng->d_unified, eng->d_rope_img_cos, eng->d_rope_img_sin,
                               eng->d_k_cache[il], eng->d_v_cache[il],
                               S_ref_prefix, S_ref_prefix, /*kv_write_off=*/0, /*q_global_off=*/0, /*s_prefix=*/S_ref_prefix,
                               ominix::img21::ATTN_MASK_NONE, false,
                               eng->n_refiner_layers + il, /*prefix_clean_tokens=*/S_ref_prefix);
        }
        cudaStreamSynchronize(eng->stream);
        m.prefix_prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_pre0).count();

        // If Native OASP enabled: pack BF16 Prefix KV -> SM120 FP8 E4M3 Block-64 into L1 HBM + L2 RAM + L3 4K O_DIRECT NVMe!
        if (use_oasp_kdn != 0 && !key_str.empty()) {
            auto t_kdn0 = std::chrono::high_resolution_clock::now();
            for (int il = 0; il < eng->n_layers; ++il) {
                __nv_bfloat16* k_dst = eng->d_kdn_kv_contig + (static_cast<int64_t>(il) * 2 + 0) * per_layer_kv_elems;
                __nv_bfloat16* v_dst = eng->d_kdn_kv_contig + (static_cast<int64_t>(il) * 2 + 1) * per_layer_kv_elems;
                ominix::img21::launch_copy_kv_prefix_slice(
                    eng->d_k_cache[il], k_dst, eng->n_kv_heads, S_ref_prefix, QImg21EngineHandle::kMaxSeq, S_ref_prefix, eng->stream);
                ominix::img21::launch_copy_kv_prefix_slice(
                    eng->d_v_cache[il], v_dst, eng->n_kv_heads, S_ref_prefix, QImg21EngineHandle::kMaxSeq, S_ref_prefix, eng->stream);
            }
            bool used_od = false;
            eng->kdn.store_prefix_kv_from_bf16(
                key_str, ctx_str, eng->canonical_model_id,
                eng->d_kdn_kv_contig, total_kdn_elems, S_ref_prefix,
                pin_l1 != 0, /*persist_l2_l3=*/true, used_od, eng->stream);
            m.l3_used_o_direct = used_od ? 1 : 0;
            m.kdn_io_ms += std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - t_kdn0).count();
        }
    }

    // 3. Turn-specific Edit Instruction + Target Noisy Image Denoising Loop (N=4 Sub-Graph CUDA Graph Replay!)
    // Unified active sequence per step: [target_x (S_target) | turn_caption (L_cap_pad)] = S_active tokens,
    // writing (K_active, V_active) at kv_write_off = S_ref_prefix and attending to [K_ref (S_ref_prefix) | K_active (S_active)]!
    auto t_dit0 = std::chrono::high_resolution_clock::now();
    const int S_active = S_target + L_cap_pad;
    const int S_total_kv = S_ref_prefix + S_active;
    {
        std::vector<int> tpos(static_cast<size_t>(S_target) * 3, 0);
        for (int p = 0; p < ori_out_toks; ++p) {
            tpos[p * 3 + 0] = num_refs + L_cap_pad + 2;
            tpos[p * 3 + 1] = p / out_W_t;
            tpos[p * 3 + 2] = p % out_W_t;
        }
        std::vector<float> tcos, tsin;
        eng->build_rope_3d_host(tpos, tcos, tsin);
        cudaMemcpyAsync(eng->d_rope_img_cos, tcos.data(), tcos.size() * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
        cudaMemcpyAsync(eng->d_rope_img_sin, tsin.data(), tsin.size() * sizeof(float), cudaMemcpyHostToDevice, eng->stream);

        cudaMemcpyAsync(eng->d_rope_uni_cos, eng->d_rope_img_cos,
                        static_cast<size_t>(S_target) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(eng->d_rope_uni_cos + static_cast<size_t>(S_target) * 64, eng->d_rope_cap_cos,
                        static_cast<size_t>(L_cap_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(eng->d_rope_uni_sin, eng->d_rope_img_sin,
                        static_cast<size_t>(S_target) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(eng->d_rope_uni_sin + static_cast<size_t>(S_target) * 64, eng->d_rope_cap_sin,
                        static_cast<size_t>(L_cap_pad) * 64 * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
    }

    const int final_mod_col = (eng->n_refiner_layers + eng->n_layers) * 4 * eng->D;
    for (int step = 0; step < steps; ++step) {
        const float dt = sigmas[step + 1] - sigmas[step];
        cudaMemcpyAsync(eng->d_step_idx, &eng->h_pinned_steps[step], sizeof(int), cudaMemcpyHostToDevice, eng->stream);

        ominix::img21::launch_patchify_nchw_to_seq_bf16(
            eng->d_latents_f32, eng->d_patches_bf16,
            eng->in_channels, out_H_lat, out_W_lat, eng->patch_size, S_target, eng->stream);

        eng->run_linear(eng->w_x_embed, eng->d_patches_bf16, nullptr, nullptr, eng->d_x_seq, S_target);
        if (eng->arch == ominix::img21::ARCH_ZIMAGE) {
            ominix::img21::launch_overwrite_pad_tokens_bf16(
                eng->d_x_seq, eng->d_x_pad_tok, ori_out_toks, S_target, eng->D, eng->stream);
            for (int i = 0; i < eng->n_refiner_layers; ++i) {
                eng->run_dit_block(eng->noise_refiners[i], eng->d_x_seq, eng->d_rope_img_cos, eng->d_rope_img_sin,
                                   eng->d_k_cache[0], eng->d_v_cache[0],
                                   S_target, S_target, 0, 0, 0,
                                   ominix::img21::ATTN_MASK_NONE, false, i, 0);
            }
        }

        cudaMemcpyAsync(eng->d_unified, eng->d_x_seq,
                        static_cast<size_t>(S_target) * eng->D * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(eng->d_unified + static_cast<size_t>(S_target) * eng->D, eng->d_cap_seq,
                        static_cast<size_t>(L_cap_pad) * eng->D * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, eng->stream);

        eng->run_main_layers_subgraphs(
            eng->d_unified, eng->d_rope_uni_cos, eng->d_rope_uni_sin,
            S_active, S_total_kv, /*kv_write_off=*/S_ref_prefix, /*q_global_off=*/S_ref_prefix, /*s_prefix=*/S_ref_prefix,
            ominix::img21::ATTN_MASK_NONE, false, /*prefix_clean_tokens=*/0,
            m.yield_wait_ms, m.yield_count, m.subgraphs_launched);

        ominix::img21::launch_rmsnorm_adaln_quant(
            eng->d_unified, nullptr, eng->d_mod_table, eng->d_step_idx, eng->mod_row_stride, final_mod_col,
            0, nullptr, eng->d_norm_buf, nullptr, nullptr, S_target, eng->D, 1.0e-6f, true, eng->stream);
        eng->run_linear(eng->w_final_proj, eng->d_norm_buf, nullptr, nullptr, eng->d_final_out, S_target);

        ominix::img21::launch_unpatchify_and_euler_step(
            eng->d_final_out, eng->d_latents_f32, 0,
            eng->in_channels, out_H_lat, out_W_lat, eng->patch_size, dt,
            /*negate_model_out=*/(eng->arch == ominix::img21::ARCH_ZIMAGE), eng->stream);
        m.steps_executed++;
    }
    cudaStreamSynchronize(eng->stream);
    m.dit_denoise_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t_dit0).count() - m.yield_wait_ms;
    m.dit_per_step_ms = m.dit_denoise_ms / static_cast<double>(steps);

    if (rgb_out && eng->has_vae) {
        auto t_vae0 = std::chrono::high_resolution_clock::now();
        if (!eng->decode_vae_to_rgb(eng->d_latents_f32, out_H_lat, out_W_lat, rgb_out)) return -7;
        cudaStreamSynchronize(eng->stream);
        m.vae_decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_vae0).count();
    }

    m.e2e_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t_e2e0).count();

    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    m.peak_vram_bytes = (tot_b >= free_b) ? (tot_b - free_b) : 0;
    m.static_arena_bytes = eng->arena.capacity();
    m.weight_vram_bytes = eng->weight_slab.vram_bytes();
    if (metrics_out) *metrics_out = m;
    return 0;
}

int qimg21_kdn_pin(QImg21EngineHandle* eng, const char* kdn_key, int pinned) {
    if (!eng || !kdn_key) return -1;
    return eng->kdn.pin_key(kdn_key, pinned != 0) ? 0 : -1;
}

int qimg21_kdn_hint_prefetch(QImg21EngineHandle* eng, const char* kdn_key, double* prefetch_ms_out) {
    if (!eng || !kdn_key) return -1;
    std::lock_guard<std::mutex> lk(eng->engine_mu);
    cudaSetDevice(eng->device_id);
    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = eng->kdn.hint_prefetch_to_l1(kdn_key, eng->stream);
    if (prefetch_ms_out) {
        *prefetch_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0).count();
    }
    return ok ? 0 : -1;
}

int qimg21_kdn_fork(QImg21EngineHandle* eng, const char* parent_key, const char* child_key, const char* child_ctx_id) {
    if (!eng || !parent_key || !child_key) return -1;
    std::lock_guard<std::mutex> lk(eng->engine_mu);
    cudaSetDevice(eng->device_id);
    return eng->kdn.fork_context(parent_key, child_key, child_ctx_id ? child_ctx_id : "", eng->stream) ? 0 : -1;
}

int qimg21_kdn_evict_unpinned_l1(QImg21EngineHandle* eng, int drop_l2_for_cold_l3_test) {
    if (!eng) return -1;
    return eng->kdn.evict_unpinned_l1(drop_l2_for_cold_l3_test != 0);
}

void qimg21_kdn_get_stats(QImg21EngineHandle* eng, QImg21KdnStats* stats_out) {
    if (eng && stats_out) eng->kdn.get_stats(stats_out);
}

void qimg21_kdn_reset_stats(QImg21EngineHandle* eng) {
    if (eng) eng->kdn.reset_stats();
}

} // extern "C"
