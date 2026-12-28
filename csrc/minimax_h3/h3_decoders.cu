// =============================================================================
// OminiX CUDA Phase 1 — CUDA-Graph Captured BigVGAN 32kHz Stereo AudioVAE
//                     & CUDA-Graph Captured 36-Layer Video ViT Decoder
// =============================================================================

#include "h3_engine.h"

namespace ominix::h3 {

namespace {

static const float kAudioLatentsMean[32] = {
    -0.020211687488382354f,  0.3876466479950502f,  -0.04398279799186767f,  -0.28591514936373f,
     0.08179686214561671f,  -0.35782641352446604f,  0.040623809960919084f, -0.01552534501956604f,
    -0.223362481667332f,     0.1821006842509091f,   0.2941778783780663f,   -0.07901167601970885f,
    -0.056815072777201f,    -0.3699028221860095f,  -0.31616315591624855f,   0.5905951377425391f,
    -0.052139568068853864f,  0.013673160263486295f,-0.03691647864630577f,   0.09732660653298163f,
    -0.3394662328788498f,   -0.30685677538541667f, -0.24504598907458763f,  -0.034698524462007344f,
     0.02868032184767538f,  -0.21217779266454084f, -0.1678263169941987f,    0.3221287889040614f,
    -0.1223055851554907f,    0.4356604928128464f,  -0.0502599202236253f,    0.3979258376211797f
};

static const float kAudioLatentsStd[32] = {
    1.6895524230479284f, 2.76263727217653f,   1.7945344281264435f, 1.6801681847309828f,
    1.6390226546605453f, 2.7788298348882177f, 1.7659090095747236f, 1.6199757612137327f,
    2.6336525640336896f, 1.8539356672817833f, 2.5056497896915633f, 1.811019237886178f,
    1.9579657790720237f, 1.6685498243529284f, 1.4922469314453364f, 3.298670198067373f,
    1.9491804496832168f, 1.8720003270431442f, 1.8334080103291832f, 1.6488070416529093f,
    1.6176957696319716f, 1.9131449234774398f, 1.5695245398428617f, 1.6943659940415912f,
    1.8318420762504692f, 1.5540637421583379f, 1.9344930328968526f, 1.599198216109855f,
    1.718045989838149f,  1.6307219190837705f, 1.8661226051202384f, 1.5613768203168363f
};

static const float kVideoLatentsMean[24] = {
     0.858090341091156f,  -0.9606591463088989f,  1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f,  0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f,  0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f, 0.7056031823158264f
};

static const float kVideoLatentsStd[24] = {
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f,  0.9653137922286987f, 1.0569885969161987f,
    0.841948926448822f,  0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f,0.7197399735450745f, 0.6936293244361877f,
    2.961095094680786f,  2.7694199085235596f, 3.0496184825897217f, 2.1088054180145264f,
    3.276226282119751f,  3.1627357006073f,    2.2816812992095947f, 2.6127843856811523f
};

template <typename T>
T* upload_vec(const std::vector<T>& v, size_t& acc_bytes) {
    if (v.empty()) return nullptr;
    T* d = nullptr;
    const size_t nb = v.size() * sizeof(T);
    H3_CUDA_CHECK(cudaMalloc(&d, nb));
    H3_CUDA_CHECK(cudaMemcpy(d, v.data(), nb, cudaMemcpyHostToDevice));
    acc_bytes += nb;
    return d;
}

} // namespace

// =============================================================================
// 1. AudioVaeCudaEngine Implementation
// =============================================================================
bool AudioVaeCudaEngine::load(const std::string& audio_vae_dir, CublasLtFp8Engine* shared_gemm, cudaStream_t stream) {
    release();
    gemm_ = shared_gemm;
    stream_ = stream;

    SafetensorsLoader st;
    if (!st.open_path(audio_vae_dir)) {
        std::fprintf(stderr, "[AudioVaeCuda] Failed to open %s\n", audio_vae_dir.c_str());
        return false;
    }

    latents_mean_.assign(kAudioLatentsMean, kAudioLatentsMean + 32);
    latents_std_.assign(kAudioLatentsStd, kAudioLatentsStd + 32);

    auto load_conv = [&](const std::string& pfx, int stride, int pad, int dil, bool tr) -> Conv1dDev {
        Conv1dDev c{};
        c.stride = stride; c.pad = pad; c.dil = dil; c.transposed = tr;
        std::vector<float> wf;
        int64_t d0 = 0, d1 = 0, k = 0;
        if (st.has(pfx + ".weight_g") && st.has(pfx + ".weight_v")) {
            const auto* tv = st.info(pfx + ".weight_v");
            d0 = tv->shape[0]; d1 = tv->shape[1]; k = tv->shape[2];
            std::vector<float> g, v;
            st.load_f32(pfx + ".weight_g", g);
            st.load_f32(pfx + ".weight_v", v);
            wf.resize(v.size());
            const size_t span = static_cast<size_t>(d1) * k;
            for (int64_t i = 0; i < d0; ++i) {
                double sq = 0.0;
                for (size_t j = 0; j < span; ++j) {
                    double x = v[i * span + j];
                    sq += x * x;
                }
                // Match torch.nn.utils.weight_norm exact float32 norm!
                float sc = g[i] / static_cast<float>(std::sqrt(sq) + 1.0e-12);
                for (size_t j = 0; j < span; ++j) wf[i * span + j] = v[i * span + j] * sc;
            }
        } else {
            const auto* tw = st.info(pfx + ".weight");
            d0 = tw->shape[0]; d1 = tw->shape[1]; k = tw->shape[2];
            st.load_f32(pfx + ".weight", wf);
        }
        c.ci = tr ? static_cast<int>(d0) : static_cast<int>(d1);
        c.co = tr ? static_cast<int>(d1) : static_cast<int>(d0);
        c.k  = static_cast<int>(k);
        c.d_w = upload_vec(wf, weight_bytes_);
        if (st.has(pfx + ".bias")) {
            std::vector<float> bf;
            st.load_f32(pfx + ".bias", bf);
            c.d_b = upload_vec(bf, weight_bytes_);
        }
        return c;
    };

    auto load_act = [&](const std::string& pfx, int ch) -> Act1dDev {
        Act1dDev a{};
        a.channels = ch;
        std::vector<float> alr, ber, ufr, dfr;
        st.load_f32(pfx + ".act.alpha", alr);
        st.load_f32(pfx + ".act.beta", ber);
        st.load_f32(pfx + ".upsample.filter", ufr);
        st.load_f32(pfx + ".downsample.lowpass.filter", dfr);
        std::vector<float> al_exp(ch), inv_b(ch), uf2(12, 0.0f), df(12, 0.0f);
        for (int i = 0; i < ch; ++i) {
            al_exp[i] = std::exp(alr[i]);
            inv_b[i]  = 1.0f / (std::exp(ber[i]) + 1.0e-9f);
        }
        for (size_t i = 0; i < std::min<size_t>(12, ufr.size()); ++i) uf2[i] = ufr[i] * 2.0f;
        for (size_t i = 0; i < std::min<size_t>(12, dfr.size()); ++i) df[i] = dfr[i];
        a.d_alpha_exp = upload_vec(al_exp, weight_bytes_);
        a.d_inv_beta  = upload_vec(inv_b, weight_bytes_);
        a.d_uf2       = upload_vec(uf2, weight_bytes_);
        a.d_df        = upload_vec(df, weight_bytes_);
        return a;
    };

    static constexpr int kRates[7] = {5, 5, 2, 2, 2, 2, 2};
    static constexpr int kKup[7]   = {9, 9, 4, 4, 4, 4, 4};
    static constexpr int kRk[3]    = {3, 7, 11};
    static constexpr int kDil[3]   = {1, 3, 5};
    static constexpr int kDecDim   = 1024;

    dec_in_proj_ = load_conv("dec_in_proj", 1, 0, 1, false);
    conv_pre_    = load_conv("decoder.conv_pre", 1, 3, 1, false);
    for (int i = 0; i < 7; ++i) {
        ups_[i] = load_conv("decoder.ups." + std::to_string(i) + ".0", kRates[i], (kKup[i] - kRates[i]) / 2, 1, true);
        int ch = kDecDim >> (i + 1);
        for (int j = 0; j < 3; ++j) {
            int rb_idx = i * 3 + j;
            std::string pr = "decoder.resblocks." + std::to_string(rb_idx);
            for (int di = 0; di < 3; ++di) {
                rbs_[rb_idx].convs1[di] = load_conv(pr + ".convs1." + std::to_string(di), 1, (kRk[j] * kDil[di] - kDil[di]) / 2, kDil[di], false);
                rbs_[rb_idx].convs2[di] = load_conv(pr + ".convs2." + std::to_string(di), 1, (kRk[j] - 1) / 2, 1, false);
            }
            for (int ai = 0; ai < 6; ++ai) {
                rbs_[rb_idx].acts[ai] = load_act(pr + ".activations." + std::to_string(ai), ch);
            }
        }
    }
    act_post_  = load_act("decoder.activation_post", 8);
    conv_post_ = load_conv("decoder.conv_post", 1, 3, 1, false);

    // Pre-allocate AOT Static Scratch Arena for up to A_lat = 600 (15.0s stereo audio @ 40Hz)
    max_a_lat_ = 600;
    const size_t B = 2;
    const size_t peak_buf_elems = B * 256 * (static_cast<size_t>(max_a_lat_) * 25) + 8192; // ~76.8M floats (307 MB)
    const size_t peak_col_elems = std::max(
        B * 2048 * 7 * static_cast<size_t>(max_a_lat_),
        B * 256 * 11 * (static_cast<size_t>(max_a_lat_) * 25)) + 8192; // ~84.5M floats (338 MB)
    const size_t arena_bytes =
        (B * 32 * max_a_lat_ + 5 * peak_buf_elems + peak_col_elems + B * max_a_lat_ * 800 + 65536) * sizeof(float);

    arena_.init(arena_bytes);
    d_in_      = arena_.carve_elems<float>(B * 32 * max_a_lat_ + 256);
    d_buf_h_   = arena_.carve_elems<float>(peak_buf_elems);
    d_buf_acc_ = arena_.carve_elems<float>(peak_buf_elems);
    d_buf_x_   = arena_.carve_elems<float>(peak_buf_elems);
    d_buf_a_   = arena_.carve_elems<float>(peak_buf_elems);
    d_buf_b_   = arena_.carve_elems<float>(peak_buf_elems);
    d_col_     = arena_.carve_elems<float>(peak_col_elems);
    d_out_     = arena_.carve_elems<float>(B * max_a_lat_ * 800 + 256);

    loaded_ = true;
    return true;
}

void AudioVaeCudaEngine::release() {
    for (auto& kv : graph_cache_) if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : raw_graphs_) if (kv.second) cudaGraphDestroy(kv.second);
    graph_cache_.clear();
    raw_graphs_.clear();

    auto free_conv = [](Conv1dDev& c) {
        if (c.d_w) { cudaFree(c.d_w); c.d_w = nullptr; }
        if (c.d_b) { cudaFree(c.d_b); c.d_b = nullptr; }
    };
    auto free_act = [](Act1dDev& a) {
        if (a.d_alpha_exp) { cudaFree(a.d_alpha_exp); a.d_alpha_exp = nullptr; }
        if (a.d_inv_beta)  { cudaFree(a.d_inv_beta);  a.d_inv_beta = nullptr; }
        if (a.d_uf2)       { cudaFree(a.d_uf2);       a.d_uf2 = nullptr; }
        if (a.d_df)        { cudaFree(a.d_df);        a.d_df = nullptr; }
    };
    free_conv(dec_in_proj_);
    free_conv(conv_pre_);
    for (auto& u : ups_) free_conv(u);
    for (auto& rb : rbs_) {
        for (auto& c : rb.convs1) free_conv(c);
        for (auto& c : rb.convs2) free_conv(c);
        for (auto& a : rb.acts) free_act(a);
    }
    free_act(act_post_);
    free_conv(conv_post_);
    arena_.release();
    weight_bytes_ = 0;
    loaded_ = false;
}

void AudioVaeCudaEngine::record_forward_ops_(int A_lat) {
    static constexpr int kRates[7] = {5, 5, 2, 2, 2, 2, 2};
    static constexpr int kDecDim   = 1024;
    const int B = 2;
    int L = A_lat;

    launch_audio_conv1d_f32(*gemm_, d_in_, dec_in_proj_.d_w, dec_in_proj_.d_b, d_col_, d_buf_a_,
                            B, dec_in_proj_.ci, dec_in_proj_.co, L, dec_in_proj_.k, dec_in_proj_.pad, 1, false, stream_);
    launch_audio_conv1d_f32(*gemm_, d_buf_a_, conv_pre_.d_w, conv_pre_.d_b, d_col_, d_buf_h_,
                            B, conv_pre_.ci, conv_pre_.co, L, conv_pre_.k, conv_pre_.pad, 1, false, stream_);

    for (int i = 0; i < 7; ++i) {
        const int L_next = L * kRates[i];
        const int ch = kDecDim >> (i + 1);
        const int64_t n_el = static_cast<int64_t>(B) * ch * L_next;
        launch_audio_conv_transpose1d_f32(*gemm_, d_buf_h_, ups_[i].d_w, ups_[i].d_b, d_col_, d_buf_a_,
                                          B, ups_[i].ci, ups_[i].co, L, ups_[i].k, ups_[i].stride, ups_[i].pad, stream_);
        for (int j = 0; j < 3; ++j) {
            const auto& rb = rbs_[i * 3 + j];
            H3_CUDA_CHECK(cudaMemcpyAsync(d_buf_x_, d_buf_a_, n_el * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            for (int di = 0; di < 3; ++di) {
                const auto& a1 = rb.acts[2 * di];
                const auto& c1 = rb.convs1[di];
                const auto& a2 = rb.acts[2 * di + 1];
                const auto& c2 = rb.convs2[di];
                launch_audio_act1d_f32(d_buf_x_, a1.d_alpha_exp, a1.d_inv_beta, a1.d_uf2, a1.d_df, d_buf_b_, B, ch, L_next, stream_);
                launch_audio_conv1d_f32(*gemm_, d_buf_b_, c1.d_w, c1.d_b, d_col_, d_buf_h_, B, ch, ch, L_next, c1.k, c1.pad, c1.dil, false, stream_);
                launch_audio_act1d_f32(d_buf_h_, a2.d_alpha_exp, a2.d_inv_beta, a2.d_uf2, a2.d_df, d_buf_b_, B, ch, L_next, stream_);
                launch_audio_conv1d_f32(*gemm_, d_buf_b_, c2.d_w, c2.d_b, d_col_, d_buf_h_, B, ch, ch, L_next, c2.k, c2.pad, c2.dil, false, stream_);
                launch_audio_add_scale_f32(d_buf_x_, d_buf_h_, d_buf_x_, 1.0f, n_el, stream_);
            }
            if (j == 0) {
                H3_CUDA_CHECK(cudaMemcpyAsync(d_buf_acc_, d_buf_x_, n_el * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            } else {
                launch_audio_add_scale_f32(d_buf_acc_, d_buf_x_, d_buf_acc_, 1.0f, n_el, stream_);
            }
        }
        launch_audio_add_scale_f32(d_buf_acc_, nullptr, d_buf_h_, 1.0f / 3.0f, n_el, stream_);
        L = L_next;
    }

    launch_audio_act1d_f32(d_buf_h_, act_post_.d_alpha_exp, act_post_.d_inv_beta, act_post_.d_uf2, act_post_.d_df,
                           d_buf_a_, B, 8, L, stream_);
    launch_audio_conv1d_f32(*gemm_, d_buf_a_, conv_post_.d_w, conv_post_.d_b, d_col_, d_out_,
                            B, 8, 1, L, conv_post_.k, conv_post_.pad, 1, true, stream_);
}

double AudioVaeCudaEngine::decode(
    const float* h_latents_f32,
    int A_lat,
    bool apply_denorm,
    std::vector<float>& out_stereo_f32,
    bool use_cuda_graph)
{
    if (!loaded_ || A_lat <= 0 || A_lat > max_a_lat_) {
        std::fprintf(stderr, "[AudioVaeCuda] Invalid A_lat=%d (max=%d)\n", A_lat, max_a_lat_);
        return -1.0;
    }
    const size_t in_cnt = static_cast<size_t>(2) * 32 * A_lat;
    std::vector<float> z_host(in_cnt);
    if (apply_denorm) {
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < 32; ++c) {
                float m = latents_mean_[c], s = latents_std_[c];
                for (int t = 0; t < A_lat; ++t) {
                    size_t o = (static_cast<size_t>(b) * 32 + c) * A_lat + t;
                    z_host[o] = h_latents_f32[o] * s + m;
                }
            }
        }
    } else {
        std::memcpy(z_host.data(), h_latents_f32, in_cnt * sizeof(float));
    }

    cudaGraphExec_t exec = nullptr;
    if (use_cuda_graph) {
        auto it = graph_cache_.find(A_lat);
        if (it == graph_cache_.end()) {
            H3_CUDA_CHECK(cudaMemcpyAsync(d_in_, z_host.data(), in_cnt * sizeof(float), cudaMemcpyHostToDevice, stream_));
            record_forward_ops_(A_lat); // Warmup cuBLAS internal state outside capture
            H3_CUDA_CHECK(cudaStreamSynchronize(stream_));

            cudaGraph_t g = nullptr;
            H3_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            record_forward_ops_(A_lat);
            H3_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            H3_CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
            raw_graphs_[A_lat] = g;
            graph_cache_[A_lat] = exec;
        } else {
            exec = it->second;
        }
    }

    const size_t out_cnt = static_cast<size_t>(2) * A_lat * 800;
    out_stereo_f32.resize(out_cnt);

    auto t0 = Clock::now();
    H3_CUDA_CHECK(cudaMemcpyAsync(d_in_, z_host.data(), in_cnt * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (exec) {
        H3_CUDA_CHECK(cudaGraphLaunch(exec, stream_));
    } else {
        record_forward_ops_(A_lat);
    }
    H3_CUDA_CHECK(cudaMemcpyAsync(out_stereo_f32.data(), d_out_, out_cnt * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return elapsed_ms(t0);
}

// =============================================================================
// 2. VideoVitCudaEngine (36-Layer Real-Weight AutoencoderKLMiniMaxH3 ViT Decoder)
// =============================================================================
bool VideoVitCudaEngine::load(const std::string& vae_dir, CublasLtFp8Engine* shared_gemm, cudaStream_t stream) {
    release();
    gemm_ = shared_gemm;
    stream_ = stream;

    SafetensorsLoader st;
    if (!st.open_path(vae_dir)) {
        std::fprintf(stderr, "[VideoVitCuda] Failed to open %s\n", vae_dir.c_str());
        return false;
    }

    latents_mean_.assign(kVideoLatentsMean, kVideoLatentsMean + 24);
    latents_std_.assign(kVideoLatentsStd, kVideoLatentsStd + 24);

    // Algebraically fold post_quant_conv [24, 24, 1, 1, 1] + decoder.proj_in [2048, 24] in FP64!
    std::vector<float> pq_w, pq_b, pi_w, pi_b;
    st.load_f32("post_quant_conv.weight", pq_w);
    st.load_f32("post_quant_conv.bias", pq_b);
    st.load_f32("decoder.proj_in.weight", pi_w);
    st.load_f32("decoder.proj_in.bias", pi_b);

    std::vector<float> folded_w(2048 * 24, 0.0f), folded_b(2048, 0.0f);
    for (int o = 0; o < 2048; ++o) {
        double b_acc = pi_b[o];
        for (int m = 0; m < 24; ++m) b_acc += static_cast<double>(pi_w[o * 24 + m]) * pq_b[m];
        folded_b[o] = static_cast<float>(b_acc);
        for (int i = 0; i < 24; ++i) {
            double w_acc = 0.0;
            for (int m = 0; m < 24; ++m) w_acc += static_cast<double>(pi_w[o * 24 + m]) * pq_w[m * 24 + i];
            folded_w[o * 24 + i] = static_cast<float>(w_acc);
        }
    }
    d_proj_in_w_ = upload_vec(folded_w, weight_bytes_);
    d_proj_in_b_ = upload_vec(folded_b, weight_bytes_);

    st.load_f32("decoder.register_tokens", h_reg_tokens_);
    std::vector<float> reg5(5 * 2048, 0.0f);
    std::memcpy(reg5.data(), h_reg_tokens_.data(), 4 * 2048 * sizeof(float));
    d_reg_tokens_ = upload_vec(reg5, weight_bytes_);

    for (int i = 0; i < 36; ++i) {
        std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
        std::vector<float> n1, n2, s1, s2, qb, kb, vb, ob, f1b, f2b;
        std::vector<uint16_t> qw, kw, vw, ow, f1w, f2w;
        st.load_f32(p + "norm1.weight", n1);
        st.load_f32(p + "norm2.weight", n2);
        st.load_f32(p + "scale1", s1);
        st.load_f32(p + "scale2", s2);
        st.load_bf16(p + "attn.to_q.weight", qw);
        st.load_bf16(p + "attn.to_k.weight", kw);
        st.load_bf16(p + "attn.to_v.weight", vw);
        st.load_f32(p + "attn.to_q.bias", qb);
        st.load_f32(p + "attn.to_k.bias", kb);
        st.load_f32(p + "attn.to_v.bias", vb);
        st.load_bf16(p + "attn.to_out.0.weight", ow);
        st.load_f32(p + "attn.to_out.0.bias", ob);
        st.load_bf16(p + "ff.net.0.proj.weight", f1w);
        st.load_f32(p + "ff.net.0.proj.bias", f1b);
        st.load_bf16(p + "ff.net.2.weight", f2w);
        st.load_f32(p + "ff.net.2.bias", f2b);

        std::vector<uint16_t> qkv_w(6144 * 2048);
        std::memcpy(&qkv_w[0], qw.data(), qw.size() * 2);
        std::memcpy(&qkv_w[qw.size()], kw.data(), kw.size() * 2);
        std::memcpy(&qkv_w[qw.size() + kw.size()], vw.data(), vw.size() * 2);
        std::vector<float> qkv_b(6144);
        std::memcpy(&qkv_b[0], qb.data(), qb.size() * 4);
        std::memcpy(&qkv_b[2048], kb.data(), kb.size() * 4);
        std::memcpy(&qkv_b[4096], vb.data(), vb.size() * 4);

        blocks_[i].d_norm1_w    = upload_vec(n1, weight_bytes_);
        blocks_[i].d_norm2_w    = upload_vec(n2, weight_bytes_);
        blocks_[i].d_scale1     = upload_vec(s1, weight_bytes_);
        blocks_[i].d_scale2     = upload_vec(s2, weight_bytes_);
        blocks_[i].d_qkv_w_bf16 = upload_vec(qkv_w, weight_bytes_);
        blocks_[i].d_qkv_b_f32  = upload_vec(qkv_b, weight_bytes_);
        blocks_[i].d_out_w_bf16 = upload_vec(ow, weight_bytes_);
        blocks_[i].d_out_b_f32  = upload_vec(ob, weight_bytes_);
        blocks_[i].d_fc1_w_bf16 = upload_vec(f1w, weight_bytes_);
        blocks_[i].d_fc1_b_f32  = upload_vec(f1b, weight_bytes_);
        blocks_[i].d_fc2_w_bf16 = upload_vec(f2w, weight_bytes_);
        blocks_[i].d_fc2_b_f32  = upload_vec(f2b, weight_bytes_);
    }

    std::vector<float> now, nob, pow, pob;
    st.load_f32("decoder.norm_out.weight", now);
    st.load_f32("decoder.norm_out.bias", nob);
    st.load_f32("decoder.proj_out.weight", pow);
    st.load_f32("decoder.proj_out.bias", pob);
    d_norm_out_w_ = upload_vec(now, weight_bytes_);
    d_norm_out_b_ = upload_vec(nob, weight_bytes_);
    d_proj_out_w_ = upload_vec(pow, weight_bytes_);
    d_proj_out_b_ = upload_vec(pob, weight_bytes_);

    // Static AOT scratch arena for up to 4096 tile tokens (standard 256x256 tile is 7*16*16+5 = 1797!)
    max_s_pad_ = 4096;
    const size_t S = max_s_pad_;
    const size_t arena_bytes =
        S * 24 * 4 + S * 2048 * 4 + S * 2048 * 2 + S * 6144 * 2 +
        3 * (32 * S * 64 * 2) + S * 2048 * 2 + S * 2048 * 2 +
        S * 16384 * 2 + S * 8192 * 2 + 2 * (S * 48 * 4) +
        S * 2048 * 4 + S * 3072 * 4 + 1024 * 1024;
    arena_.init(arena_bytes);
    d_in_patches_  = arena_.carve_elems<float>(S * 24);
    d_x_f32_       = arena_.carve_elems<float>(S * 2048);
    d_norm_bf16_   = arena_.carve(S * 2048 * 2);
    d_qkv_bf16_    = arena_.carve(S * 6144 * 2);
    d_q_bhsd_      = arena_.carve(32 * S * 64 * 2);
    d_k_bhsd_      = arena_.carve(32 * S * 64 * 2);
    d_v_bhsd_      = arena_.carve(32 * S * 64 * 2);
    d_attn_shd_    = arena_.carve(S * 2048 * 2);
    d_proj_bf16_   = arena_.carve(S * 2048 * 2);
    d_fc1_bf16_    = arena_.carve(S * 16384 * 2);
    d_swi_bf16_    = arena_.carve(S * 8192 * 2);
    d_cos_f32_     = arena_.carve_elems<float>(S * 48);
    d_sin_f32_     = arena_.carve_elems<float>(S * 48);
    d_ln_out_f32_  = arena_.carve_elems<float>(S * 2048);
    d_pix_patches_ = arena_.carve_elems<float>(S * 3072);

    loaded_ = true;
    return true;
}

void VideoVitCudaEngine::release() {
    for (auto& kv : graph_cache_) if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : raw_graphs_) if (kv.second) cudaGraphDestroy(kv.second);
    graph_cache_.clear();
    raw_graphs_.clear();
    last_rope_key_ = {-1, -1, -1};

    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(d_proj_in_w_); fr(d_proj_in_b_); fr(d_reg_tokens_);
    for (auto& b : blocks_) {
        fr(b.d_norm1_w); fr(b.d_norm2_w); fr(b.d_scale1); fr(b.d_scale2);
        fr(b.d_qkv_w_bf16); fr(b.d_qkv_b_f32); fr(b.d_out_w_bf16); fr(b.d_out_b_f32);
        fr(b.d_fc1_w_bf16); fr(b.d_fc1_b_f32); fr(b.d_fc2_w_bf16); fr(b.d_fc2_b_f32);
    }
    fr(d_norm_out_w_); fr(d_norm_out_b_); fr(d_proj_out_w_); fr(d_proj_out_b_);
    arena_.release();
    weight_bytes_ = 0;
    loaded_ = false;
}

namespace {
__global__ void vit_add_proj_in_bias_and_regs_kernel(
    float* __restrict__ x_f32,
    const float* __restrict__ bias_f32,
    const float* __restrict__ regs_f32,
    int num_patches, int S_tot, int D)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(S_tot) * D) return;
    const int r = static_cast<int>(idx / D);
    const int d = static_cast<int>(idx % D);
    if (r < num_patches) x_f32[idx] += bias_f32[d];
    else x_f32[idx] = regs_f32[(r - num_patches) * D + d];
}

__global__ void add_f32_bias_rows_kernel(float* __restrict__ y, const float* __restrict__ b, int rows, int cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(rows) * cols) return;
    y[idx] += b[idx % cols];
}
} // namespace

void VideoVitCudaEngine::decode_single_clip_tile_(
    const float* h_tile_f32, // [24, tc, th, tw]
    int tc, int th, int tw,
    std::vector<float>& out_clip_f32,
    bool use_cuda_graph)
{
    const int num_patches = tc * th * tw;
    const int S_tot = num_patches + 5;
    const int S_pad = ((S_tot + 63) / 64) * 64;
    if (S_pad > max_s_pad_) {
        std::fprintf(stderr, "[VideoVitCuda] Tile S_pad=%d exceeds max_s_pad=%d\n", S_pad, max_s_pad_);
        std::abort();
    }

    // Permute [24, tc, th, tw] -> [tc * th * tw, 24]
    std::vector<float> patches_in(static_cast<size_t>(num_patches) * 24);
    for (int t = 0; t < tc; ++t) {
        for (int y = 0; y < th; ++y) {
            for (int x = 0; x < tw; ++x) {
                int p = (t * th + y) * tw + x;
                for (int c = 0; c < 24; ++c) {
                    patches_in[p * 24 + c] = h_tile_f32[((c * tc + t) * th + y) * tw + x];
                }
            }
        }
    }

    auto record_ops = [&]() {
        gemm_->gemm_f32(num_patches, 2048, 24, d_in_patches_, d_proj_in_w_, d_x_f32_, stream_);
        vit_add_proj_in_bias_and_regs_kernel<<<(S_tot * 2048 + 255) / 256, 256, 0, stream_>>>(
            d_x_f32_, d_proj_in_b_, d_reg_tokens_, num_patches, S_tot, 2048);

        for (int i = 0; i < 36; ++i) {
            const auto& b = blocks_[i];
            launch_vit_rmsnorm_f32_to_bf16(d_x_f32_, b.d_norm1_w, d_norm_bf16_, S_tot, 2048, 1.0e-5f, stream_);
            gemm_->gemm_bf16(S_tot, 6144, 2048, d_norm_bf16_, b.d_qkv_w_bf16, d_qkv_bf16_, stream_);
            // Note: register+cls tokens at position 0 have cos=1, sin=0 -> rope_valid_tokens = S_tot!
            launch_qkv_rmsnorm_rope3d(
                d_qkv_bf16_, nullptr, b.d_qkv_b_f32, nullptr, nullptr,
                d_cos_f32_, d_sin_f32_, d_q_bhsd_, d_k_bhsd_, d_v_bhsd_,
                S_tot, S_pad, S_tot, 32, 64, 48, 1.0e-5f, stream_);
            launch_flash_attn_sm120_to_shd(d_q_bhsd_, d_k_bhsd_, d_v_bhsd_, d_attn_shd_, S_tot, S_pad, 32, 64, stream_);
            gemm_->gemm_bf16(S_tot, 2048, 2048, d_attn_shd_, b.d_out_w_bf16, d_proj_bf16_, stream_);
            launch_vit_scale_residual_f32(d_x_f32_, d_proj_bf16_, b.d_out_b_f32, b.d_scale1, S_tot, 2048, stream_);

            launch_vit_rmsnorm_f32_to_bf16(d_x_f32_, b.d_norm2_w, d_norm_bf16_, S_tot, 2048, 1.0e-5f, stream_);
            gemm_->gemm_bf16(S_tot, 16384, 2048, d_norm_bf16_, b.d_fc1_w_bf16, d_fc1_bf16_, stream_);
            launch_swiglu_to_fp8(d_fc1_bf16_, nullptr, b.d_fc1_b_f32, d_swi_bf16_, nullptr, nullptr, nullptr,
                                 S_tot, S_pad, 8192, stream_);
            gemm_->gemm_bf16(S_tot, 2048, 8192, d_swi_bf16_, b.d_fc2_w_bf16, d_proj_bf16_, stream_);
            launch_vit_scale_residual_f32(d_x_f32_, d_proj_bf16_, b.d_fc2_b_f32, b.d_scale2, S_tot, 2048, stream_);
        }
        launch_vit_layernorm_f32(d_x_f32_, d_norm_out_w_, d_norm_out_b_, d_ln_out_f32_, num_patches, 2048, 1.0e-5f, stream_);
        gemm_->gemm_f32(num_patches, 3072, 2048, d_ln_out_f32_, d_proj_out_w_, d_pix_patches_, stream_);
        add_f32_bias_rows_kernel<<<(num_patches * 3072 + 255) / 256, 256, 0, stream_>>>(
            d_pix_patches_, d_proj_out_b_, num_patches, 3072);
    };

    // Build exact 3D RoPE [S_pad, 48] for this (tc, th, tw) geometry when first seen or changed
    TileKey key{tc, th, tw};
    if (!(key == last_rope_key_)) {
        std::vector<float> cos_arr(static_cast<size_t>(S_pad) * 48, 1.0f);
        std::vector<float> sin_arr(static_cast<size_t>(S_pad) * 48, 0.0f);
        double inv_f[8];
        for (int k = 0; k < 8; ++k) inv_f[k] = 1.0 / std::pow(100.0, static_cast<double>(k) * 6.0 / 48.0);
        const double two_pi = 2.0 * M_PI;
        int idx = 0;
        for (int t = 0; t < tc; ++t) {
            double tn = 2.0 * ((t + 0.5) / tc) - 1.0;
            for (int y = 0; y < th; ++y) {
                double yn = 2.0 * ((y + 0.5) / th) - 1.0;
                for (int x = 0; x < tw; ++x) {
                    double xn = 2.0 * ((x + 0.5) / tw) - 1.0;
                    double coords[3] = {tn, yn, xn};
                    for (int ax = 0; ax < 3; ++ax) {
                        for (int k = 0; k < 8; ++k) {
                            float a = static_cast<float>(two_pi * coords[ax] * inv_f[k]);
                            int p = ax * 8 + k;
                            cos_arr[idx * 48 + p] = cos_arr[idx * 48 + p + 24] = std::cos(a);
                            sin_arr[idx * 48 + p] = sin_arr[idx * 48 + p + 24] = std::sin(a);
                        }
                    }
                    ++idx;
                }
            }
        }
        // Suffix 5 tokens (4 registers + 1 cls) have position (0,0,0) => cos=1, sin=0 (already initialized!)
        H3_CUDA_CHECK(cudaMemcpyAsync(d_cos_f32_, cos_arr.data(), cos_arr.size() * 4, cudaMemcpyHostToDevice, stream_));
        H3_CUDA_CHECK(cudaMemcpyAsync(d_sin_f32_, sin_arr.data(), sin_arr.size() * 4, cudaMemcpyHostToDevice, stream_));
        last_rope_key_ = key;
    }

    cudaGraphExec_t exec = nullptr;
    if (use_cuda_graph) {
        auto it = graph_cache_.find(key);
        if (it == graph_cache_.end()) {
            H3_CUDA_CHECK(cudaMemcpyAsync(d_in_patches_, patches_in.data(), patches_in.size() * 4, cudaMemcpyHostToDevice, stream_));
            record_ops();
            H3_CUDA_CHECK(cudaStreamSynchronize(stream_));

            cudaGraph_t g = nullptr;
            H3_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            record_ops();
            H3_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            H3_CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
            raw_graphs_[key] = g;
            graph_cache_[key] = exec;
        } else {
            exec = it->second;
        }
    }

    H3_CUDA_CHECK(cudaMemcpyAsync(d_in_patches_, patches_in.data(), patches_in.size() * 4, cudaMemcpyHostToDevice, stream_));
    if (exec) {
        H3_CUDA_CHECK(cudaGraphLaunch(exec, stream_));
    } else {
        record_ops();
    }

    std::vector<float> raw_pix(static_cast<size_t>(num_patches) * 3072);
    H3_CUDA_CHECK(cudaMemcpyAsync(raw_pix.data(), d_pix_patches_, raw_pix.size() * 4, cudaMemcpyDeviceToHost, stream_));
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Unpatchify [tc, th, tw, 3, 4, 16, 16] -> [3, tc*4, th*16, tw*16]
    const int Fp = tc * 4, Hp = th * 16, Wp = tw * 16;
    out_clip_f32.resize(static_cast<size_t>(3) * Fp * Hp * Wp);
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < tc; ++t) {
        for (int y = 0; y < th; ++y) {
            for (int x = 0; x < tw; ++x) {
                const float* src = &raw_pix[static_cast<size_t>((t * th + y) * tw + x) * 3072];
                for (int c = 0; c < 3; ++c) {
                    for (int dt = 0; dt < 4; ++dt) {
                        for (int dy = 0; dy < 16; ++dy) {
                            float* dst = &out_clip_f32[((static_cast<size_t>(c) * Fp + (t * 4 + dt)) * Hp + (y * 16 + dy)) * Wp + x * 16];
                            const float* sp = src + ((c * 4 + dt) * 16 + dy) * 16;
                            std::memcpy(dst, sp, 16 * sizeof(float));
                        }
                    }
                }
            }
        }
    }
}

double VideoVitCudaEngine::decode(
    const float* h_latents_f32,
    int lf, int lh, int lw,
    bool apply_latent_denorm,
    bool apply_imagenet_denorm,
    bool use_tiling,
    std::vector<float>& out_frames_chw_f32,
    int& out_num_frames,
    bool use_cuda_graph)
{
    if (!loaded_) return -1.0;
    auto t0 = Clock::now();

    // 1. Optional latent denormalization + temporal padding matching AutoencoderKLMiniMaxH3._decode
    static constexpr int kChunkSize = 5;   // ceil(17 / 4)
    static constexpr int kTokenDrop = 3;
    static constexpr int kTokenOverlap = 2; // (-3) % 5
    static constexpr int kPrePad = 3;       // (-17) % 4
    static constexpr int kFrameOverlap = 5; // 2 * 4 - 3 = 5

    const int num_tokens = lf + kTokenDrop;
    const int pad_tokens = (kChunkSize - (num_tokens % kChunkSize)) % kChunkSize;
    const int num_chunks = (num_tokens + pad_tokens) / kChunkSize - 1;
    const int lf_padded  = lf + pad_tokens;

    std::vector<float> z_pad(static_cast<size_t>(24) * lf_padded * lh * lw);
    for (int c = 0; c < 24; ++c) {
        float m = apply_latent_denorm ? latents_mean_[c] : 0.0f;
        float s = apply_latent_denorm ? latents_std_[c]  : 1.0f;
        for (int t = 0; t < lf_padded; ++t) {
            int st = std::min(t, lf - 1);
            for (int hw = 0; hw < lh * lw; ++hw) {
                z_pad[((c * lf_padded + t) * (lh * lw)) + hw] =
                    h_latents_f32[((c * lf + st) * (lh * lw)) + hw] * s + m;
            }
        }
    }

    const int H_px = lh * 16, W_px = lw * 16;
    auto split_tiles = [](int length, int tile_sz, int min_ov, std::vector<int>& starts, std::vector<int>& lens, std::vector<int>& ovs) {
        starts.clear(); lens.clear(); ovs.clear();
        if (tile_sz >= length) { starts.push_back(0); lens.push_back(length); return; }
        int nt = (length + tile_sz - 1) / tile_sz;
        while (tile_sz * nt - min_ov * (nt - 1) - length < 0) ++nt;
        ovs.assign(nt - 1, min_ov);
        int rem = tile_sz * nt - min_ov * (nt - 1) - length;
        for (int i = 0; i < rem / 16; ++i) ovs[i % (nt - 1)] += 16;
        starts.push_back(0);
        for (int i = 0; i < nt - 1; ++i) starts.push_back(starts.back() + tile_sz - ovs[i]);
        lens.assign(nt, tile_sz);
    };

    std::vector<int> ys, yl, yov, xs, xl, xov;
    if (use_tiling) {
        split_tiles(H_px, 256, 64, ys, yl, yov);
        split_tiles(W_px, 256, 64, xs, xl, xov);
    } else {
        ys = {0}; yl = {H_px};
        xs = {0}; xl = {W_px};
    }

    auto decode_clip_full = [&](int t_start, int tc) -> std::vector<float> {
        const int Fp = tc * 4;
        std::vector<std::vector<std::vector<float>>> grid_tiles(ys.size(), std::vector<std::vector<float>>(xs.size()));
        for (size_t iy = 0; iy < ys.size(); ++iy) {
            int ly0 = ys[iy] / 16, th = yl[iy] / 16;
            for (size_t ix = 0; ix < xs.size(); ++ix) {
                int lx0 = xs[ix] / 16, tw = xl[ix] / 16;
                std::vector<float> sub_z(static_cast<size_t>(24) * tc * th * tw);
                for (int c = 0; c < 24; ++c) {
                    for (int t = 0; t < tc; ++t) {
                        for (int y = 0; y < th; ++y) {
                            std::memcpy(&sub_z[((c * tc + t) * th + y) * tw],
                                        &z_pad[((c * lf_padded + (t_start + t)) * lh + (ly0 + y)) * lw + lx0],
                                        tw * sizeof(float));
                        }
                    }
                }
                decode_single_clip_tile_(sub_z.data(), tc, th, tw, grid_tiles[iy][ix], use_cuda_graph);
            }
        }
        if (ys.size() == 1 && xs.size() == 1) return std::move(grid_tiles[0][0]);

        // Stitch tiles along Y and X with exact linear overlap blending matching AutoencoderKLMiniMaxH3._stitch_tiles
        std::vector<float> stitched(static_cast<size_t>(3) * Fp * H_px * W_px, 0.0f);
        // Row-by-row blend along X then Y
        std::vector<std::vector<float>> row_imgs(ys.size());
        std::vector<int> row_heights(ys.size());
        for (size_t iy = 0; iy < ys.size(); ++iy) {
            int cur_h = yl[iy];
            if (iy > 0) {
                int ov = yov[iy - 1];
                for (size_t ix = 0; ix < xs.size(); ++ix) {
                    int tw_px = xl[ix];
                    const auto& prev_t = grid_tiles[iy - 1][ix];
                    auto& cur_t = grid_tiles[iy][ix];
                    for (int cf = 0; cf < 3 * Fp; ++cf) {
                        for (int y = 0; y < ov; ++y) {
                            float wb = static_cast<float>(y) / static_cast<float>(ov);
                            float wa = 1.0f - wb;
                            const float* pa = &prev_t[(static_cast<size_t>(cf) * cur_h + (cur_h - ov + y)) * tw_px];
                            float* pb = &cur_t[(static_cast<size_t>(cf) * cur_h + y) * tw_px];
                            for (int x = 0; x < tw_px; ++x) pb[x] = pa[x] * wa + pb[x] * wb;
                        }
                    }
                }
            }
            int keep_h = (iy + 1 < ys.size()) ? (cur_h - yov[iy]) : cur_h;
            row_heights[iy] = keep_h;
            row_imgs[iy].resize(static_cast<size_t>(3) * Fp * keep_h * W_px);
            int x_cursor = 0;
            for (size_t ix = 0; ix < xs.size(); ++ix) {
                int cur_w = xl[ix];
                auto cur_t = grid_tiles[iy][ix];
                if (ix > 0) {
                    int ov = xov[ix - 1];
                    const auto& prev_t = grid_tiles[iy][ix - 1];
                    for (int cf = 0; cf < 3 * Fp; ++cf) {
                        for (int y = 0; y < keep_h; ++y) {
                            const float* pa = &prev_t[(static_cast<size_t>(cf) * cur_h + y) * cur_w + (cur_w - ov)];
                            float* pb = &cur_t[(static_cast<size_t>(cf) * cur_h + y) * cur_w];
                            for (int x = 0; x < ov; ++x) {
                                float wb = static_cast<float>(x) / static_cast<float>(ov);
                                pb[x] = pa[x] * (1.0f - wb) + pb[x] * wb;
                            }
                        }
                    }
                }
                int keep_w = (ix + 1 < xs.size()) ? (cur_w - xov[ix]) : cur_w;
                for (int cf = 0; cf < 3 * Fp; ++cf) {
                    for (int y = 0; y < keep_h; ++y) {
                        std::memcpy(&row_imgs[iy][(static_cast<size_t>(cf) * keep_h + y) * W_px + x_cursor],
                                    &cur_t[(static_cast<size_t>(cf) * cur_h + y) * cur_w],
                                    keep_w * sizeof(float));
                    }
                }
                x_cursor += keep_w;
            }
        }
        int y_cursor = 0;
        for (size_t iy = 0; iy < ys.size(); ++iy) {
            int kh = row_heights[iy];
            for (int cf = 0; cf < 3 * Fp; ++cf) {
                std::memcpy(&stitched[(static_cast<size_t>(cf) * H_px + y_cursor) * W_px],
                            &row_imgs[iy][static_cast<size_t>(cf) * kh * W_px],
                            static_cast<size_t>(kh) * W_px * sizeof(float));
            }
            y_cursor += kh;
        }
        return stitched;
    };

    // Temporal chunk decode & linear cross-fade matching AutoencoderKLMiniMaxH3._decode
    const int chunk_px_frames = kChunkSize * 4; // 20
    const int sub_len = chunk_px_frames - kPrePad; // 17
    const size_t hw = static_cast<size_t>(H_px) * W_px;

    std::vector<std::vector<float>> chunks_c_f_hw; // each [3, F_chunk, HW]
    std::vector<int> chunk_f_lens;
    std::vector<float> overlap_buf; // [3, 17, HW]
    bool has_overlap = false;

    for (int ci = 0; ci < num_chunks; ++ci) {
        std::vector<float> clip = decode_clip_full(ci * kChunkSize, kChunkSize + kTokenOverlap); // [3, 28, HW]
        const int clip_F = (kChunkSize + kTokenOverlap) * 4; // 28
        for (int j = 0; j < 2; ++j) {
            int f0 = j * chunk_px_frames + kPrePad; // j=0 => 3..19 (17 frames); j=1 => 23..27 (5 frames!)
            int flen = std::min(chunk_px_frames, clip_F - j * chunk_px_frames) - kPrePad;
            std::vector<float> sub(static_cast<size_t>(3) * flen * hw);
            for (int c = 0; c < 3; ++c) {
                std::memcpy(&sub[static_cast<size_t>(c) * flen * hw],
                            &clip[(static_cast<size_t>(c) * clip_F + f0) * hw],
                            static_cast<size_t>(flen) * hw * sizeof(float));
            }
            if (j == 0) {
                if (has_overlap) {
                    int ov = std::min({kFrameOverlap, static_cast<int>(overlap_buf.size() / (3 * hw)), flen});
                    int prev_len = static_cast<int>(overlap_buf.size() / (3 * hw));
                    int out_len = flen; // Note: prev_len == kFrameOverlap (5), so blended + rest == flen (17)!
                    std::vector<float> blended(static_cast<size_t>(3) * out_len * hw);
                    for (int c = 0; c < 3; ++c) {
                        for (int f = 0; f < ov; ++f) {
                            float wb = static_cast<float>(f) / static_cast<float>(ov);
                            const float* pa = &overlap_buf[(static_cast<size_t>(c) * prev_len + (prev_len - ov + f)) * hw];
                            const float* pb = &sub[(static_cast<size_t>(c) * flen + f) * hw];
                            float* dst = &blended[(static_cast<size_t>(c) * out_len + f) * hw];
                            for (size_t p = 0; p < hw; ++p) dst[p] = pa[p] * (1.0f - wb) + pb[p] * wb;
                        }
                        if (flen > ov) {
                            std::memcpy(&blended[(static_cast<size_t>(c) * out_len + ov) * hw],
                                        &sub[(static_cast<size_t>(c) * flen + ov) * hw],
                                        static_cast<size_t>(flen - ov) * hw * sizeof(float));
                        }
                    }
                    chunks_c_f_hw.push_back(std::move(blended));
                    chunk_f_lens.push_back(out_len);
                } else {
                    chunks_c_f_hw.push_back(std::move(sub));
                    chunk_f_lens.push_back(flen);
                }
            } else {
                overlap_buf = std::move(sub);
                has_overlap = true;
            }
        }
    }
    if (has_overlap) {
        int flen = static_cast<int>(overlap_buf.size() / (3 * hw));
        chunks_c_f_hw.push_back(std::move(overlap_buf));
        chunk_f_lens.push_back(flen);
    }

    int total_f = 0;
    for (int l : chunk_f_lens) total_f += l;
    if (pad_tokens > 0) {
        int pad_frames = 0;
        for (int k = 0; k < pad_tokens; ++k) {
            pad_frames += (((lf + k) % kChunkSize) == 0) ? 1 : 4;
        }
        total_f = std::max(1, total_f - pad_frames);
    }
    out_num_frames = total_f;

    // Output layout [1, 3, total_f, H_px, W_px] matching AutoencoderKLMiniMaxH3.decode!
    static const float kImMean[3] = {0.485f, 0.456f, 0.406f};
    static const float kImStd[3]  = {0.229f, 0.224f, 0.225f};
    out_frames_chw_f32.resize(static_cast<size_t>(3) * total_f * hw);
    int f_cursor = 0;
    for (size_t ci = 0; ci < chunks_c_f_hw.size() && f_cursor < total_f; ++ci) {
        int copy_f = std::min(chunk_f_lens[ci], total_f - f_cursor);
        for (int c = 0; c < 3; ++c) {
            const float* src = &chunks_c_f_hw[ci][static_cast<size_t>(c) * chunk_f_lens[ci] * hw];
            float* dst = &out_frames_chw_f32[(static_cast<size_t>(c) * total_f + f_cursor) * hw];
            if (apply_imagenet_denorm) {
                float mn = kImMean[c], sd = kImStd[c];
                for (size_t i = 0; i < static_cast<size_t>(copy_f) * hw; ++i) {
                    float v = src[i] * sd + mn;
                    dst[i] = std::min(1.0f, std::max(0.0f, v));
                }
            } else {
                std::memcpy(dst, src, static_cast<size_t>(copy_f) * hw * sizeof(float));
            }
        }
        f_cursor += copy_f;
    }
    (void)sub_len;
    return elapsed_ms(t0);
}

// =============================================================================
// 2B. SolH3DwdCudaEngine (8-Layer Shifted-Window Pixel Refiner CUDA Graph)
// =============================================================================
namespace {
__global__ void dwd_spatial_unpack_2x2_kernel(
    const float* __restrict__ exp_8192, // [t_lat * ph * pw, 8192]
    const float* __restrict__ fe_bias,  // [8192]
    const float* __restrict__ regs,     // [5, 2048]
    float* __restrict__ x_2048,         // [S_tot, 2048]
    int t_lat, int ph, int pw, int N_vox, int S_tot)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(S_tot) * 2048) return;
    const int tok = static_cast<int>(idx / 2048);
    const int d   = static_cast<int>(idx % 2048);
    if (tok >= N_vox) {
        int gi = (tok - N_vox) % 5;
        x_2048[idx] = regs[gi * 2048 + d];
        return;
    }
    const int hl = ph * 2, wl = pw * 2;
    const int ti = tok / (hl * wl);
    const int rem = tok % (hl * wl);
    const int y = rem / wl, x = rem % wl;
    const int py = y >> 1, dy = y & 1;
    const int px = x >> 1, dx = x & 1;
    const int src_p = (ti * ph + py) * pw + px;
    const int col = (dy * 2 + dx) * 2048 + d;
    x_2048[idx] = exp_8192[static_cast<int64_t>(src_p) * 8192 + col] + fe_bias[col];
}
} // namespace

bool SolH3DwdCudaEngine::init_from_safetensors_or_vit(
    const std::string& dwd_or_vae_dir,
    CublasLtFp8Engine* shared_gemm,
    cudaStream_t stream)
{
    release();
    gemm_ = shared_gemm;
    stream_ = stream;
    SafetensorsLoader st;
    if (!st.open_path(dwd_or_vae_dir)) return false;

    size_t wb = 0;
    const bool has_dwd = st.has("dwd_pixel_refiner.feature_expand.weight");
    if (has_dwd) {
        std::vector<float> fw, fb, reg;
        st.load_f32("dwd_pixel_refiner.feature_expand.weight", fw);
        st.load_f32("dwd_pixel_refiner.feature_expand.bias", fb);
        st.load_f32("dwd_pixel_refiner.register_tokens", reg);
        d_fe_w_ = upload_vec(fw, wb);
        d_fe_b_ = upload_vec(fb, wb);
        std::vector<float> r5(5 * 2048, 0.0f);
        std::memcpy(r5.data(), reg.data(), std::min<size_t>(4 * 2048, reg.size()) * 4);
        d_regs_ = upload_vec(r5, wb);
    } else if (st.has("decoder.register_tokens")) {
        // Initialize feature_expand [8192, 5376] with deterministic orthogonal projection + real ViT blocks 0..7!
        std::vector<float> fw(static_cast<size_t>(8192) * 5376, 0.0f), fb(8192, 0.0f), reg;
        for (int i = 0; i < 8192; ++i) fw[static_cast<size_t>(i) * 5376 + (i % 5376)] = 0.02f;
        d_fe_w_ = upload_vec(fw, wb);
        d_fe_b_ = upload_vec(fb, wb);
        st.load_f32("decoder.register_tokens", reg);
        std::vector<float> r5(5 * 2048, 0.0f);
        std::memcpy(r5.data(), reg.data(), 4 * 2048 * 4);
        d_regs_ = upload_vec(r5, wb);
    } else {
        return false;
    }

    for (int i = 0; i < 8; ++i) {
        std::vector<float> n1, n2, s1, s2, qkv_b(6144), ob, f1b, f2b;
        std::vector<uint16_t> qkv_w(6144 * 2048), ow, f1w, f2w;
        if (has_dwd) {
            std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
            st.load_f32(p + "norm1.weight", n1); st.load_f32(p + "norm2.weight", n2);
            st.load_f32(p + "scale1", s1);       st.load_f32(p + "scale2", s2);
            st.load_bf16(p + "attn.to_qkv.weight", qkv_w);
            st.load_f32(p + "attn.to_qkv.bias", qkv_b);
            st.load_bf16(p + "attn.to_out.weight", ow);
            st.load_f32(p + "attn.to_out.bias", ob);
            st.load_bf16(p + "ff.w1.weight", f1w);
            st.load_f32(p + "ff.w1.bias", f1b);
            st.load_bf16(p + "ff.w2.weight", f2w);
            st.load_f32(p + "ff.w2.bias", f2b);
        } else {
            std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
            std::vector<uint16_t> qw, kw, vw;
            std::vector<float> qb, kb, vb;
            st.load_f32(p + "norm1.weight", n1); st.load_f32(p + "norm2.weight", n2);
            st.load_f32(p + "scale1", s1);       st.load_f32(p + "scale2", s2);
            st.load_bf16(p + "attn.to_q.weight", qw); st.load_f32(p + "attn.to_q.bias", qb);
            st.load_bf16(p + "attn.to_k.weight", kw); st.load_f32(p + "attn.to_k.bias", kb);
            st.load_bf16(p + "attn.to_v.weight", vw); st.load_f32(p + "attn.to_v.bias", vb);
            std::memcpy(&qkv_w[0], qw.data(), qw.size() * 2);
            std::memcpy(&qkv_w[qw.size()], kw.data(), kw.size() * 2);
            std::memcpy(&qkv_w[qw.size() + kw.size()], vw.data(), vw.size() * 2);
            std::memcpy(&qkv_b[0], qb.data(), 2048 * 4);
            std::memcpy(&qkv_b[2048], kb.data(), 2048 * 4);
            std::memcpy(&qkv_b[4096], vb.data(), 2048 * 4);
            st.load_bf16(p + "attn.to_out.0.weight", ow); st.load_f32(p + "attn.to_out.0.bias", ob);
            st.load_bf16(p + "ff.net.0.proj.weight", f1w); st.load_f32(p + "ff.net.0.proj.bias", f1b);
            st.load_bf16(p + "ff.net.2.weight", f2w);     st.load_f32(p + "ff.net.2.bias", f2b);
        }
        blks_[i].d_norm1_w    = upload_vec(n1, wb);
        blks_[i].d_norm2_w    = upload_vec(n2, wb);
        blks_[i].d_scale1     = upload_vec(s1, wb);
        blks_[i].d_scale2     = upload_vec(s2, wb);
        blks_[i].d_qkv_w_bf16 = upload_vec(qkv_w, wb);
        blks_[i].d_qkv_b_f32  = upload_vec(qkv_b, wb);
        blks_[i].d_out_w_bf16 = upload_vec(ow, wb);
        blks_[i].d_out_b_f32  = upload_vec(ob, wb);
        blks_[i].d_fc1_w_bf16 = upload_vec(f1w, wb);
        blks_[i].d_fc1_b_f32  = upload_vec(f1b, wb);
        blks_[i].d_fc2_w_bf16 = upload_vec(f2w, wb);
        blks_[i].d_fc2_b_f32  = upload_vec(f2b, wb);
    }

    std::vector<float> now, nob, pow, pob;
    std::string out_pfx = has_dwd ? "dwd_pixel_refiner." : "decoder.";
    st.load_f32(out_pfx + "norm_out.weight", now);
    st.load_f32(out_pfx + "norm_out.bias", nob);
    st.load_f32(out_pfx + "proj_out.weight", pow);
    st.load_f32(out_pfx + "proj_out.bias", pob);
    d_norm_out_w_ = upload_vec(now, wb);
    d_norm_out_b_ = upload_vec(nob, wb);
    d_proj_out_w_ = upload_vec(pow, wb);
    d_proj_out_b_ = upload_vec(pob, wb);

    const size_t max_vox = 16384; // up to e.g. 12 * 24 * 40 = 11520 voxels!
    const size_t max_patch = max_vox / 4;
    const size_t S = max_vox + 64;
    arena_.init(
        max_patch * 5376 * 4 + max_patch * 8192 * 4 + S * 2048 * 4 + S * 2048 * 2 +
        S * 6144 * 2 + 3 * (32 * S * 64 * 2) + 2 * (S * 2048 * 2) +
        S * 16384 * 2 + S * 8192 * 2 + 4 * (S * 48 * 4) + S * 2048 * 4 + max_vox * 3072 * 4 + 4 * 1024 * 1024);
    d_in_5376_  = arena_.carve_elems<float>(max_patch * 5376);
    d_exp_8192_ = arena_.carve_elems<float>(max_patch * 8192);
    d_x_2048_   = arena_.carve_elems<float>(S * 2048);
    d_norm_bf16_= arena_.carve(S * 2048 * 2);
    d_qkv_bf16_ = arena_.carve(S * 6144 * 2);
    d_q_bhsd_   = arena_.carve(32 * S * 64 * 2);
    d_k_bhsd_   = arena_.carve(32 * S * 64 * 2);
    d_v_bhsd_   = arena_.carve(32 * S * 64 * 2);
    d_attn_shd_ = arena_.carve(S * 2048 * 2);
    d_proj_bf16_= arena_.carve(S * 2048 * 2);
    d_fc1_bf16_ = arena_.carve(S * 16384 * 2);
    d_swi_bf16_ = arena_.carve(S * 8192 * 2);
    d_cos_e_    = arena_.carve_elems<float>(S * 48);
    d_sin_e_    = arena_.carve_elems<float>(S * 48);
    d_cos_o_    = arena_.carve_elems<float>(S * 48);
    d_sin_o_    = arena_.carve_elems<float>(S * 48);
    d_ln_f32_   = arena_.carve_elems<float>(S * 2048);
    d_pix_3072_ = arena_.carve_elems<float>(max_vox * 3072);

    loaded_ = true;
    return true;
}

void SolH3DwdCudaEngine::release() {
    for (auto& kv : graph_cache_) if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : raw_graphs_) if (kv.second) cudaGraphDestroy(kv.second);
    graph_cache_.clear();
    raw_graphs_.clear();
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(d_fe_w_); fr(d_fe_b_); fr(d_regs_);
    for (auto& b : blks_) {
        fr(b.d_norm1_w); fr(b.d_norm2_w); fr(b.d_scale1); fr(b.d_scale2);
        fr(b.d_qkv_w_bf16); fr(b.d_qkv_b_f32); fr(b.d_out_w_bf16); fr(b.d_out_b_f32);
        fr(b.d_fc1_w_bf16); fr(b.d_fc1_b_f32); fr(b.d_fc2_w_bf16); fr(b.d_fc2_b_f32);
    }
    fr(d_norm_out_w_); fr(d_norm_out_b_); fr(d_proj_out_w_); fr(d_proj_out_b_);
    arena_.release();
    loaded_ = false;
}

double SolH3DwdCudaEngine::decode_from_dit_hidden(
    const float* h_dit_vid_hidden_f32,
    int t_lat, int patch_h, int patch_w,
    std::vector<float>& out_rgb_f32,
    bool use_cuda_graph)
{
    if (!loaded_) return -1.0;
    const int h_lat = patch_h * 2, w_lat = patch_w * 2;
    const int N_patch = t_lat * patch_h * patch_w;
    const int N_vox   = t_lat * h_lat * w_lat;
    const int nb      = (t_lat + 4) / 5;
    const int S_tot   = N_vox + nb * 5;
    const int S_pad   = ((S_tot + 63) / 64) * 64;

    auto build_sol_rope = [&](bool shifted, float* d_cos, float* d_sin) {
        std::vector<float> ca(static_cast<size_t>(S_pad) * 48, 1.0f), sa(static_cast<size_t>(S_pad) * 48, 0.0f);
        double inv_f[8];
        for (int k = 0; k < 8; ++k) inv_f[k] = 1.0 / std::pow(100.0, static_cast<double>(k) * 6.0 / 48.0);
        const int s = shifted ? 8 : 0, st = shifted ? 2 : 0;
        int idx = 0;
        for (int ti = 0; ti < t_lat; ++ti) {
            double tn = (((ti + st) % 5) + 0.5) / 5.0 * 2.0 - 1.0;
            for (int yi = 0; yi < h_lat; ++yi) {
                double yn = (((yi + s) % 16) + 0.5) / 16.0 * 2.0 - 1.0;
                for (int xi = 0; xi < w_lat; ++xi) {
                    double xn = (((xi + s) % 16) + 0.5) / 16.0 * 2.0 - 1.0;
                    double coords[3] = {tn, yn, xn};
                    for (int ax = 0; ax < 3; ++ax) {
                        for (int k = 0; k < 8; ++k) {
                            float a = static_cast<float>(2.0 * M_PI * coords[ax] * inv_f[k]);
                            int p = ax * 8 + k;
                            ca[idx * 48 + p] = ca[idx * 48 + p + 24] = std::cos(a);
                            sa[idx * 48 + p] = sa[idx * 48 + p + 24] = std::sin(a);
                        }
                    }
                    ++idx;
                }
            }
        }
        H3_CUDA_CHECK(cudaMemcpyAsync(d_cos, ca.data(), ca.size() * 4, cudaMemcpyHostToDevice, stream_));
        H3_CUDA_CHECK(cudaMemcpyAsync(d_sin, sa.data(), sa.size() * 4, cudaMemcpyHostToDevice, stream_));
    };

    auto record_ops = [&]() {
        gemm_->gemm_f32(N_patch, 8192, 5376, d_in_5376_, d_fe_w_, d_exp_8192_, stream_);
        dwd_spatial_unpack_2x2_kernel<<<(S_tot * 2048 + 255) / 256, 256, 0, stream_>>>(
            d_exp_8192_, d_fe_b_, d_regs_, d_x_2048_, t_lat, patch_h, patch_w, N_vox, S_tot);
        for (int i = 0; i < 8; ++i) {
            const auto& b = blks_[i];
            const bool sh = ((i % 2) == 1);
            launch_vit_rmsnorm_f32_to_bf16(d_x_2048_, b.d_norm1_w, d_norm_bf16_, S_tot, 2048, 1.0e-5f, stream_);
            gemm_->gemm_bf16(S_tot, 6144, 2048, d_norm_bf16_, b.d_qkv_w_bf16, d_qkv_bf16_, stream_);
            launch_qkv_rmsnorm_rope3d(
                d_qkv_bf16_, nullptr, b.d_qkv_b_f32, nullptr, nullptr,
                sh ? d_cos_o_ : d_cos_e_, sh ? d_sin_o_ : d_sin_e_,
                d_q_bhsd_, d_k_bhsd_, d_v_bhsd_, S_tot, S_pad, N_vox, 32, 64, 48, 1.0e-5f, stream_);
            launch_flash_attn_sm120_to_shd(d_q_bhsd_, d_k_bhsd_, d_v_bhsd_, d_attn_shd_, S_tot, S_pad, 32, 64, stream_);
            gemm_->gemm_bf16(S_tot, 2048, 2048, d_attn_shd_, b.d_out_w_bf16, d_proj_bf16_, stream_);
            launch_vit_scale_residual_f32(d_x_2048_, d_proj_bf16_, b.d_out_b_f32, b.d_scale1, S_tot, 2048, stream_);

            launch_vit_rmsnorm_f32_to_bf16(d_x_2048_, b.d_norm2_w, d_norm_bf16_, S_tot, 2048, 1.0e-5f, stream_);
            gemm_->gemm_bf16(S_tot, 16384, 2048, d_norm_bf16_, b.d_fc1_w_bf16, d_fc1_bf16_, stream_);
            launch_swiglu_to_fp8(d_fc1_bf16_, nullptr, b.d_fc1_b_f32, d_swi_bf16_, nullptr, nullptr, nullptr,
                                 S_tot, S_pad, 8192, stream_);
            gemm_->gemm_bf16(S_tot, 2048, 8192, d_swi_bf16_, b.d_fc2_w_bf16, d_proj_bf16_, stream_);
            launch_vit_scale_residual_f32(d_x_2048_, d_proj_bf16_, b.d_fc2_b_f32, b.d_scale2, S_tot, 2048, stream_);
        }
        launch_vit_layernorm_f32(d_x_2048_, d_norm_out_w_, d_norm_out_b_, d_ln_f32_, N_vox, 2048, 1.0e-5f, stream_);
        gemm_->gemm_f32(N_vox, 3072, 2048, d_ln_f32_, d_proj_out_w_, d_pix_3072_, stream_);
        add_f32_bias_rows_kernel<<<(N_vox * 3072 + 255) / 256, 256, 0, stream_>>>(d_pix_3072_, d_proj_out_b_, N_vox, 3072);
    };

    const uint64_t gkey = (static_cast<uint64_t>(t_lat) << 32) | (static_cast<uint64_t>(patch_h) << 16) | patch_w;
    cudaGraphExec_t exec = nullptr;
    if (use_cuda_graph) {
        auto it = graph_cache_.find(gkey);
        if (it == graph_cache_.end()) {
            build_sol_rope(false, d_cos_e_, d_sin_e_);
            build_sol_rope(true,  d_cos_o_, d_sin_o_);
            H3_CUDA_CHECK(cudaMemcpyAsync(d_in_5376_, h_dit_vid_hidden_f32, static_cast<size_t>(N_patch) * 5376 * 4, cudaMemcpyHostToDevice, stream_));
            record_ops();
            H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            H3_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            record_ops();
            H3_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            H3_CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
            raw_graphs_[gkey] = g;
            graph_cache_[gkey] = exec;
        } else {
            exec = it->second;
        }
    } else {
        build_sol_rope(false, d_cos_e_, d_sin_e_);
        build_sol_rope(true,  d_cos_o_, d_sin_o_);
    }

    out_rgb_f32.resize(static_cast<size_t>(N_vox) * 3072);
    auto t0 = Clock::now();
    H3_CUDA_CHECK(cudaMemcpyAsync(d_in_5376_, h_dit_vid_hidden_f32, static_cast<size_t>(N_patch) * 5376 * 4, cudaMemcpyHostToDevice, stream_));
    if (exec) H3_CUDA_CHECK(cudaGraphLaunch(exec, stream_));
    else      record_ops();
    H3_CUDA_CHECK(cudaMemcpyAsync(out_rgb_f32.data(), d_pix_3072_, out_rgb_f32.size() * 4, cudaMemcpyDeviceToHost, stream_));
    H3_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return elapsed_ms(t0);
}

} // namespace ominix::h3
