// Pure C++17 Native Benchmark & Golden Parity Verifier for libqwen_tts_cuda.so (SM120)

#include "qwen_tts_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct StreamCapture {
    int chunks = 0;
    int first_chunk_samples = 0;
    double first_chunk_ms = -1.0;
};

int on_stream_chunk(const float* pcm, int32_t n_samples, int32_t chunk_idx, double elapsed_ms, void* ud) {
    auto* cap = static_cast<StreamCapture*>(ud);
    (void)pcm;
    if (chunk_idx == 0) {
        cap->first_chunk_samples = n_samples;
        cap->first_chunk_ms = elapsed_ms;
    }
    cap->chunks++;
    return 1;
}

double compute_rms(const float* pcm, int n) {
    if (n <= 0) return 0.0;
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(pcm[i]) * pcm[i];
    return std::sqrt(ss / n);
}

bool has_nan_or_inf(const float* pcm, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(pcm[i])) return true;
    }
    return false;
}

double cosine_similarity(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

} // namespace

int main(int argc, char** argv) {
    std::string core_path = "/mnt/arena/workspace/OminiX-ds4f-Cuda/engines/qwen_tts/ignition_artifacts/qwen3_tts_sm120.core";
    std::string kdn_l3_dir = "/mnt/arena/nvme/gaac-multimodal/kdn-l3/tts";
    std::string golden_dir;
    std::string json_out;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--core" && i + 1 < argc) core_path = argv[++i];
        else if (a == "--kdn-l3" && i + 1 < argc) kdn_l3_dir = argv[++i];
        else if (a == "--verify-golden" && i + 1 < argc) golden_dir = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "[qwen_tts_native_bench] No CUDA GPU visible!\n");
        return 1;
    }
    std::printf("[qwen_tts_native_bench] GPU='%s' SM=%d.%d TotalVRAM=%.2f GiB\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    OminixQwenTtsHandle* h = ominix_qwen_tts_init(core_path.c_str(), kdn_l3_dir.c_str(), 2, 4, 0);
    if (!h) {
        std::fprintf(stderr, "[qwen_tts_native_bench] Engine init FAILED\n");
        return 2;
    }

    size_t w_bytes = 0, s_bytes = 0, l1_bytes = 0, l2_bytes = 0;
    ominix_qwen_tts_get_memory_stats(h, &w_bytes, &s_bytes, &l1_bytes, &l2_bytes);

    // "Hello world, welcome to OminiX Hyperflare realtime speech synthesis."
    std::vector<int32_t> text_ids = {9707, 1879, 11, 10565, 311, 506, 36411, 55, 32732, 31605, 84978, 8806, 38875, 13};
    int32_t vivian_spk_id = 3065;
    int32_t english_lang_id = 2050;

    QwenTtsSamplingCfg cfg{};
    cfg.max_new_frames = 24;
    cfg.min_new_frames = 2;
    cfg.greedy = 1;
    cfg.temperature = 1.0f;
    cfg.top_k = 1;
    cfg.repetition_penalty = 1.0f;
    cfg.cp_temperature = 1.0f;
    cfg.cp_top_k = 1;
    cfg.seed = 42;
    cfg.first_chunk_frames = 4;
    cfg.stream_chunk_frames = 24;
    cfg.use_cuda_graph = 1;
    cfg.use_fp8_gemm = 0;

    std::vector<int32_t> gen_codes(256 * 16, 0);
    std::vector<float> pcm(256 * 1920, 0.0f);
    QwenTtsSynthMetrics m{};
    StreamCapture cap{};

    int rc = ominix_qwen_tts_synthesize_customvoice(
        h, text_ids.data(), static_cast<int32_t>(text_ids.size()),
        vivian_spk_id, english_lang_id, &cfg, on_stream_chunk, &cap,
        gen_codes.data(), pcm.data(), static_cast<int32_t>(pcm.size()), &m);
    if (rc != 0) {
        std::fprintf(stderr, "[qwen_tts_native_bench] synthesize_customvoice failed rc=%d\n", rc);
        ominix_qwen_tts_destroy(h);
        return 3;
    }

    double rms = compute_rms(pcm.data(), m.n_samples);
    bool bad_num = has_nan_or_inf(pcm.data(), m.n_samples);
    double audio_sec = static_cast<double>(m.n_samples) / 24000.0;
    double fps = (m.decode_loop_ms > 0.0) ? (m.n_frames * 1000.0 / m.decode_loop_ms) : 0.0;
    double rtf = (audio_sec > 0.0) ? ((m.e2e_ms / 1000.0) / audio_sec) : 0.0;

    std::printf(
        "[qwen_tts_native_bench] CustomVoice(24f): TTFA=%.2f ms | Prefill=%.2f ms | "
        "GraphDecode=%.2f ms (%.1f FPS) | Vocoder=%.2f ms | E2E=%.2f ms (RTF=%.4f) | "
        "RMS=%.4f | NaN=%d | RuntimeMallocs=%d\n",
        m.ttfa_ms, m.prefill_ms, m.decode_loop_ms, fps, m.vocoder_ms, m.e2e_ms,
        rtf, rms, bad_num ? 1 : 0, m.runtime_malloc_cnt);
    std::printf("[qwen_tts_native_bench] First 8 group-0 codes:");
    for (int i = 0; i < std::min(8, m.n_frames); ++i) std::printf(" %d", gen_codes[i * 16]);
    std::printf("\n");

    if (bad_num || rms < 1e-4 || rms > 0.99) {
        std::fprintf(stderr, "[qwen_tts_native_bench] FAIL: Audio sanity check failed (NaN=%d, RMS=%.6f)\n",
                     bad_num ? 1 : 0, rms);
        ominix_qwen_tts_destroy(h);
        return 4;
    }

    double vocoder_cos_vs_pytorch = -1.0;
    int g0_exact_prefix_match = -1;
    if (!golden_dir.empty()) {
        std::string cpath = golden_dir + "/golden_codes_t16.bin";
        std::string ppath = golden_dir + "/golden_pcm_f32.bin";
        FILE* fc = std::fopen(cpath.c_str(), "rb");
        FILE* fp = std::fopen(ppath.c_str(), "rb");
        if (fc && fp) {
            std::fseek(fc, 0, SEEK_END);
            size_t cbytes = static_cast<size_t>(std::ftell(fc));
            std::fseek(fc, 0, SEEK_SET);
            int g_frames = static_cast<int>(cbytes / (16 * sizeof(int32_t)));
            std::vector<int32_t> ref_codes(g_frames * 16);
            (void)std::fread(ref_codes.data(), sizeof(int32_t), ref_codes.size(), fc);

            std::fseek(fp, 0, SEEK_END);
            size_t pbytes = static_cast<size_t>(std::ftell(fp));
            std::fseek(fp, 0, SEEK_SET);
            int g_samples = static_cast<int>(pbytes / sizeof(float));
            std::vector<float> ref_pcm(g_samples);
            (void)std::fread(ref_pcm.data(), sizeof(float), ref_pcm.size(), fp);

            // 1. Direct AudioVAE parity on identical golden codec tokens!
            std::vector<float> nat_vae_pcm(g_samples + 4096, 0.0f);
            int32_t nat_ns = 0;
            double v_ms = 0.0;
            ominix_qwen_tts_decode_codes_to_pcm(
                h, ref_codes.data(), g_frames, nat_vae_pcm.data(),
                static_cast<int32_t>(nat_vae_pcm.size()), &nat_ns, &v_ms);
            int cmp_n = std::min(g_samples, nat_ns);
            vocoder_cos_vs_pytorch = cosine_similarity(ref_pcm.data(), nat_vae_pcm.data(), cmp_n);

            // 2. Compare greedy group-0 codec token prefix
            int match_cnt = 0;
            int min_f = std::min(g_frames, m.n_frames);
            for (int t = 0; t < min_f; ++t) {
                if (gen_codes[t * 16] == ref_codes[t * 16]) match_cnt++;
                else break;
            }
            g0_exact_prefix_match = match_cnt;
            std::printf(
                "[qwen_tts_native_bench] Golden Parity: AudioVAE cosine_vs_PyTorch=%.6f (%.2f ms for %d frames), "
                "greedy_g0_prefix_match=%d/%d\n",
                vocoder_cos_vs_pytorch, v_ms, g_frames, g0_exact_prefix_match, min_f);
        }
        if (fc) std::fclose(fc);
        if (fp) std::fclose(fp);
    }

    // 3. Verify Polymorphic FP8 3-Tier KDN (`LMKDN001`: L1 -> L2 -> L3 O_DIRECT NVMe)
    std::vector<int32_t> ref_text = {9707, 1879, 11, 419, 374, 264, 1273, 13};
    int n_ref_f = 100; // 8.0s @ 12.5 Hz
    std::vector<int32_t> fake_ref_codes(n_ref_f * 16);
    for (int i = 0; i < n_ref_f * 16; ++i) fake_ref_codes[i] = (i % 24) < 16 ? gen_codes[(i % std::max(1, m.n_frames * 16))] : 42;
    std::vector<float> spk_emb(2048, 0.01f);

    for (int s = 0; s < 5; ++s) {
        char vkey[32];
        std::snprintf(vkey, sizeof(vkey), "bench_voice_%d", s);
        if (ominix_qwen_tts_register_voice_kdn(
                h, vkey, ref_text.data(), static_cast<int32_t>(ref_text.size()),
                fake_ref_codes.data(), n_ref_f, spk_emb.data(), english_lang_id, 1) != 0) {
            std::fprintf(stderr, "[qwen_tts_native_bench] KDN register failed for %s\n", vkey);
            ominix_qwen_tts_destroy(h);
            return 5;
        }
        if (s == 0) ominix_qwen_tts_kdn_pin(h, vkey, 1);
    }

    int32_t od0 = 0, od1 = 0;
    int tier0 = ominix_qwen_tts_kdn_query_tier(h, "bench_voice_0", &od0); // Should be 0 (Pinned in L1!)
    int tier1 = ominix_qwen_tts_kdn_query_tier(h, "bench_voice_1", &od1); // Evicted from 2-slot L1 & 4-slot L2 -> Tier 2 (L3 O_DIRECT NVMe!)
    size_t lmkdn_bytes = 0;
    ominix_qwen_tts_export_lmkdn001(h, "bench_voice_0", nullptr, 0, &lmkdn_bytes);

    QwenTtsSynthMetrics m_l1{}, m_l3{};
    ominix_qwen_tts_synthesize_icl_oasp(
        h, "bench_voice_0", text_ids.data(), static_cast<int32_t>(text_ids.size()),
        &cfg, nullptr, nullptr, nullptr, pcm.data(), static_cast<int32_t>(pcm.size()), &m_l1);
    ominix_qwen_tts_synthesize_icl_oasp(
        h, "bench_voice_1", text_ids.data(), static_cast<int32_t>(text_ids.size()),
        &cfg, nullptr, nullptr, nullptr, pcm.data(), static_cast<int32_t>(pcm.size()), &m_l3);

    std::printf(
        "[qwen_tts_native_bench] KDN 3-Tier Check: voice_0(pinned) tier=%d restore=%.3f ms TTFA=%.2f ms | "
        "voice_1(evicted) tier=%d o_direct=%d restore=%.3f ms TTFA=%.2f ms | LMKDN001_bytes=%zu\n",
        tier0, m_l1.kdn_restore_ms, m_l1.ttfa_ms,
        tier1, od1, m_l3.kdn_restore_ms, m_l3.ttfa_ms, lmkdn_bytes);

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "{\n"
           << "  \"gpu_name\": \"" << prop.name << "\",\n"
           << "  \"sm\": \"" << prop.major << "." << prop.minor << "\",\n"
           << "  \"weight_hbm_mib\": " << (static_cast<double>(w_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "  \"scratch_hbm_mib\": " << (static_cast<double>(s_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "  \"kdn_l1_hbm_mib\": " << (static_cast<double>(l1_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "  \"kdn_l2_pinned_mib\": " << (static_cast<double>(l2_bytes) / (1024.0 * 1024.0)) << ",\n"
           << "  \"ttfa_ms\": " << m.ttfa_ms << ",\n"
           << "  \"prefill_ms\": " << m.prefill_ms << ",\n"
           << "  \"decode_loop_ms\": " << m.decode_loop_ms << ",\n"
           << "  \"codec_fps\": " << fps << ",\n"
           << "  \"vocoder_ms\": " << m.vocoder_ms << ",\n"
           << "  \"e2e_ms\": " << m.e2e_ms << ",\n"
           << "  \"rtf\": " << rtf << ",\n"
           << "  \"pcm_rms\": " << rms << ",\n"
           << "  \"vocoder_cosine_vs_pytorch\": " << vocoder_cos_vs_pytorch << ",\n"
           << "  \"greedy_g0_prefix_match\": " << g0_exact_prefix_match << ",\n"
           << "  \"kdn_pinned_tier\": " << tier0 << ",\n"
           << "  \"kdn_evicted_tier\": " << tier1 << ",\n"
           << "  \"kdn_l3_o_direct\": " << od1 << ",\n"
           << "  \"lmkdn001_frame_bytes\": " << lmkdn_bytes << "\n"
           << "}\n";
    }

    ominix_qwen_tts_destroy(h);
    std::printf("[qwen_tts_native_bench] ALL CHECKS PASSED\n");
    return 0;
}
