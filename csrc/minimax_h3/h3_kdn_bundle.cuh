#pragma once
// =============================================================================
// OminiX CUDA Phase 1 — Polymorphic FP8 3-Tier KDN (`LMKDN001` MultimodalCondBundle)
//   - 100% binary-compatible with `OminiX-ds4f-Cuda/src/kdn/mod.rs`!
//   - Frame layout: [8B "LMKDN001"][4B hdr_len LE][8B payload_len LE][4B IEEE-CRC32 LE][hdr][payload]
//   - SM120 Native Block-64 BF16 <-> FP8 (E4M3 + FP32 Scale) GPU Pack/Unpack
//   - L1 (GPU HBM + ctx.pin) <-> L2 (Pinned Host RAM LRU) <-> L3 (4K O_DIRECT NVMe SSD)
// =============================================================================

#include "h3_common.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include <deque>
#include <sstream>

namespace ominix::h3 {

static constexpr char kLmkdnMagic[8] = {'L', 'M', 'K', 'D', 'N', '0', '0', '1'};
static constexpr size_t kLmkdnPrefixLen = 24;
static constexpr size_t kODirectAlign = 4096;
static constexpr int kFp8BlockElems = 64;
static constexpr float kFp8E4m3Max = 448.0f;

// IEEE 802.3 CRC32 (polynomial 0xEDB88320) matching src/kdn/mod.rs::crc32_ieee
inline uint32_t crc32_ieee_two(const uint8_t* a, size_t na, const uint8_t* b, size_t nb) {
    uint32_t crc = 0xFFFFFFFFU;
    auto feed = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            crc ^= static_cast<uint32_t>(p[i]);
            for (int bit = 0; bit < 8; ++bit) {
                uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1U));
                crc = (crc >> 1) ^ (0xEDB88320U & mask);
            }
        }
    };
    feed(a, na);
    feed(b, nb);
    return ~crc;
}

// Self-contained FIPS-180-4 SHA-256 matching src/kdn/mod.rs::key_to_filename (<sha256_hex>.kdn)
inline std::string sha256_hex(const std::string& s) {
    static const uint32_t K[64] = {
        0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
        0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
        0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
        0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
        0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
        0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
        0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
        0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
    };
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    std::vector<uint8_t> msg(s.begin(), s.end());
    uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80U);
    while ((msg.size() % 64) != 56) msg.push_back(0x00U);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFU));

    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[off + 4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(msg[off + 4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(msg[off + 4 * i + 2]) << 8)  |
                   (static_cast<uint32_t>(msg[off + 4 * i + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
    out[64] = '\0';
    return std::string(out);
}

struct MultimodalCondHost {
    int num_text_tokens = 0;      // [num_text_tokens, 5120]
    int num_cond_video_rows = 0;  // [num_cond_video_rows, 96]
    int cond_vid_lh = 0;
    int cond_vid_lw = 0;
    int num_cond_audio_rows = 0;  // [num_cond_audio_rows, 32]
    std::vector<uint16_t> text_embeds_bf16;
    std::vector<uint16_t> cond_video_bf16;
    std::vector<uint16_t> cond_audio_bf16;
};

// Declarations implemented in h3_sm120_kernels.cu
void launch_kdn_pack_bf16_to_fp8_block64(
    const void* src_bf16, void* dst_fp8, float* dst_scales, int64_t total_elems, cudaStream_t stream);
void launch_kdn_unpack_fp8_block64_to_bf16(
    const void* src_fp8, const float* src_scales, void* dst_bf16, int64_t total_elems, cudaStream_t stream);

struct KdnLookupStats {
    int hit_tier = 0; // 0=miss, 1=L1_HBM, 2=L2_PINNED_RAM, 3=L3_NVME_O_DIRECT
    bool used_o_direct = false;
    double io_ms = 0.0;
    double unpack_gpu_ms = 0.0;
    size_t frame_bytes = 0;
};

class H3ThreeTierKdnManager {
public:
    H3ThreeTierKdnManager() = default;
    ~H3ThreeTierKdnManager() { release(); }

    void init(const std::string& l3_dir, size_t l1_max_bytes = 2ULL * 1024 * 1024 * 1024,
              size_t l2_max_bytes = 8ULL * 1024 * 1024 * 1024) {
        release();
        l3_dir_ = l3_dir;
        l1_max_bytes_ = l1_max_bytes;
        l2_max_bytes_ = l2_max_bytes;
        std::string cmd = "mkdir -p \"" + l3_dir_ + "\"";
        if (std::system(cmd.c_str()) != 0) {}
        H3_CUDA_CHECK(cudaStreamCreateWithFlags(&kdn_stream_, cudaStreamNonBlocking));
        hydrate_l3_catalog_();
    }

    void release() {
        for (auto& kv : l1_map_) {
            if (kv.second.d_fp8) cudaFree(kv.second.d_fp8);
            if (kv.second.d_scales) cudaFree(kv.second.d_scales);
        }
        l1_map_.clear();
        l1_used_bytes_ = 0;
        for (auto& kv : l2_map_) {
            if (kv.second.h_pinned) cudaFreeHost(kv.second.h_pinned);
        }
        l2_map_.clear();
        l2_lru_.clear();
        l2_used_bytes_ = 0;
        l3_catalog_.clear();
        if (kdn_stream_) {
            cudaStreamDestroy(kdn_stream_);
            kdn_stream_ = nullptr;
        }
    }

    // Quantize BF16 MultimodalCondHost on SM120 GPU -> FP8 E4M3 Block-64 -> populate L1 + L2 + L3 O_DIRECT!
    bool put_bundle_fp8(
        const std::string& key,
        const std::string& ctx_id,
        const MultimodalCondHost& cond,
        bool pin_l1,
        bool write_through_l3,
        KdnLookupStats* out_stats = nullptr)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto t0 = Clock::now();

        const size_t n_text = cond.text_embeds_bf16.size();
        const size_t n_cvid = cond.cond_video_bf16.size();
        const size_t n_caud = cond.cond_audio_bf16.size();
        const size_t total_elems = n_text + n_cvid + n_caud;
        if (total_elems == 0) return false;

        // Concatenate all BF16 conditioning elements [text | cond_video | cond_audio]
        std::vector<uint16_t> flat_bf16(total_elems);
        size_t cursor = 0;
        if (n_text) { std::memcpy(&flat_bf16[cursor], cond.text_embeds_bf16.data(), n_text * 2); cursor += n_text; }
        if (n_cvid) { std::memcpy(&flat_bf16[cursor], cond.cond_video_bf16.data(), n_cvid * 2); cursor += n_cvid; }
        if (n_caud) { std::memcpy(&flat_bf16[cursor], cond.cond_audio_bf16.data(), n_caud * 2); cursor += n_caud; }

        const size_t num_groups = (total_elems + kFp8BlockElems - 1) / kFp8BlockElems;
        const size_t fp8_bytes = total_elems;
        const size_t scale_bytes = num_groups * sizeof(float);

        void* d_bf16_tmp = nullptr;
        void* d_fp8 = nullptr;
        float* d_scales = nullptr;
        H3_CUDA_CHECK(cudaMalloc(&d_bf16_tmp, total_elems * 2));
        H3_CUDA_CHECK(cudaMalloc(&d_fp8, fp8_bytes));
        H3_CUDA_CHECK(cudaMalloc(&d_scales, scale_bytes));

        H3_CUDA_CHECK(cudaMemcpyAsync(d_bf16_tmp, flat_bf16.data(), total_elems * 2, cudaMemcpyHostToDevice, kdn_stream_));
        launch_kdn_pack_bf16_to_fp8_block64(d_bf16_tmp, d_fp8, d_scales, static_cast<int64_t>(total_elems), kdn_stream_);
        H3_CUDA_CHECK(cudaStreamSynchronize(kdn_stream_));
        H3_CUDA_CHECK(cudaFree(d_bf16_tmp));

        // Build exact LMKDN001 binary frame matching OminiX-ds4f-Cuda/src/kdn/mod.rs!
        std::vector<uint8_t> payload(fp8_bytes + scale_bytes);
        H3_CUDA_CHECK(cudaMemcpy(payload.data(), d_fp8, fp8_bytes, cudaMemcpyDeviceToHost));
        H3_CUDA_CHECK(cudaMemcpy(payload.data() + fp8_bytes, d_scales, scale_bytes, cudaMemcpyDeviceToHost));

        const uint64_t now_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());

        std::ostringstream js;
        js << "{\"schema_version\":1"
           << ",\"key\":\"" << key << "\""
           << ",\"ctx_id\":\"" << ctx_id << "\""
           << ",\"parent_ctx_id\":null"
           << ",\"model_id\":\"MiniMaxAI/MiniMax-H3\""
           << ",\"artifact_kind\":\"multimodal_cond_bundle\""
           << ",\"wire_dtype\":\"fp8_e4m3\""
           << ",\"token_or_frame_count\":" << cond.num_text_tokens
           << ",\"semantic_tier\":\"hot_anchor\""
           << ",\"created_unix_ms\":" << now_ms
           << ",\"tensors\":["
           << "{\"name\":\"bundle_flat\",\"shape\":["
           << cond.num_text_tokens << ","
           << cond.num_cond_video_rows << ","
           << cond.cond_vid_lh << ","
           << cond.cond_vid_lw << ","
           << cond.num_cond_audio_rows << "],"
           << "\"dtype\":\"fp8_e4m3\","
           << "\"data_offset\":0,\"data_bytes\":" << fp8_bytes << ","
           << "\"scale_offset\":" << fp8_bytes << ",\"scale_bytes\":" << scale_bytes << "}"
           << "]}";
        const std::string hdr_str = js.str();
        const uint32_t hdr_len = static_cast<uint32_t>(hdr_str.size());
        const uint64_t pay_len = static_cast<uint64_t>(payload.size());
        const uint32_t crc = crc32_ieee_two(
            reinterpret_cast<const uint8_t*>(hdr_str.data()), hdr_str.size(),
            payload.data(), payload.size());

        const size_t frame_len = kLmkdnPrefixLen + hdr_str.size() + payload.size();
        std::vector<uint8_t> frame(frame_len);
        std::memcpy(&frame[0], kLmkdnMagic, 8);
        std::memcpy(&frame[8], &hdr_len, 4);
        std::memcpy(&frame[12], &pay_len, 8);
        std::memcpy(&frame[20], &crc, 4);
        std::memcpy(&frame[24], hdr_str.data(), hdr_str.size());
        std::memcpy(&frame[24 + hdr_str.size()], payload.data(), payload.size());

        // Store in L1 HBM
        Meta meta{cond.num_text_tokens, cond.num_cond_video_rows, cond.cond_vid_lh,
                  cond.cond_vid_lw, cond.num_cond_audio_rows, total_elems};
        evict_l1_if_needed_(fp8_bytes + scale_bytes);
        auto it1 = l1_map_.find(key);
        if (it1 != l1_map_.end()) {
            l1_used_bytes_ -= it1->second.bytes;
            cudaFree(it1->second.d_fp8);
            cudaFree(it1->second.d_scales);
            l1_map_.erase(it1);
        }
        l1_map_[key] = L1Slot{d_fp8, d_scales, fp8_bytes + scale_bytes, pin_l1, meta};
        l1_used_bytes_ += (fp8_bytes + scale_bytes);

        // Store in L2 Pinned Host RAM
        insert_l2_pinned_(key, frame, meta);

        // Persist to L3 4K O_DIRECT NVMe if requested
        bool used_od = false;
        if (write_through_l3) {
            used_od = write_l3_o_direct_(key, frame.data(), frame.size());
            l3_catalog_[key] = meta;
        }

        if (out_stats) {
            out_stats->hit_tier = 1;
            out_stats->used_o_direct = used_od;
            out_stats->io_ms = elapsed_ms(t0);
            out_stats->frame_bytes = frame_len;
        }
        return true;
    }

    // Lookup key across L1 HBM -> L2 Pinned RAM -> L3 4K O_DIRECT NVMe and unpack FP8 -> BF16 on SM120 GPU!
    bool get_bundle_bf16(
        const std::string& key,
        MultimodalCondHost& out_cond,
        KdnLookupStats* out_stats = nullptr)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto t0 = Clock::now();
        KdnLookupStats st{};

        auto unpack_from_dev = [&](const void* d_fp8, const float* d_scales, const Meta& m) {
            auto tu0 = Clock::now();
            void* d_bf16 = nullptr;
            H3_CUDA_CHECK(cudaMalloc(&d_bf16, m.total_elems * 2));
            launch_kdn_unpack_fp8_block64_to_bf16(
                d_fp8, d_scales, d_bf16, static_cast<int64_t>(m.total_elems), kdn_stream_);
            std::vector<uint16_t> flat(m.total_elems);
            H3_CUDA_CHECK(cudaMemcpyAsync(flat.data(), d_bf16, m.total_elems * 2, cudaMemcpyDeviceToHost, kdn_stream_));
            H3_CUDA_CHECK(cudaStreamSynchronize(kdn_stream_));
            H3_CUDA_CHECK(cudaFree(d_bf16));
            st.unpack_gpu_ms = elapsed_ms(tu0);

            out_cond.num_text_tokens = m.num_text;
            out_cond.num_cond_video_rows = m.num_cvid;
            out_cond.cond_vid_lh = m.cvid_lh;
            out_cond.cond_vid_lw = m.cvid_lw;
            out_cond.num_cond_audio_rows = m.num_caud;

            const size_t n_text = static_cast<size_t>(m.num_text) * 5120;
            const size_t n_cvid = static_cast<size_t>(m.num_cvid) * 96;
            const size_t n_caud = static_cast<size_t>(m.num_caud) * 32;
            out_cond.text_embeds_bf16.assign(flat.begin(), flat.begin() + n_text);
            out_cond.cond_video_bf16.assign(flat.begin() + n_text, flat.begin() + n_text + n_cvid);
            out_cond.cond_audio_bf16.assign(flat.begin() + n_text + n_cvid, flat.begin() + n_text + n_cvid + n_caud);
        };

        // 1. Check L1 HBM
        auto it1 = l1_map_.find(key);
        if (it1 != l1_map_.end()) {
            st.hit_tier = 1;
            st.frame_bytes = it1->second.bytes;
            unpack_from_dev(it1->second.d_fp8, it1->second.d_scales, it1->second.meta);
            st.io_ms = elapsed_ms(t0);
            if (out_stats) *out_stats = st;
            return true;
        }

        // 2. Check L2 Pinned Host RAM
        auto it2 = l2_map_.find(key);
        if (it2 != l2_map_.end()) {
            st.hit_tier = 2;
            st.frame_bytes = it2->second.len;
            Meta m{};
            const uint8_t* payload = nullptr;
            size_t pay_len = 0;
            if (!decode_and_verify_frame_(it2->second.h_pinned, it2->second.len, m, payload, pay_len)) return false;
            promote_payload_to_l1_and_unpack_(key, m, payload, unpack_from_dev);
            st.io_ms = elapsed_ms(t0);
            if (out_stats) *out_stats = st;
            return true;
        }

        // 3. Check L3 4K O_DIRECT NVMe SSD
        std::vector<uint8_t> raw_l3;
        bool used_od = false;
        if (!read_l3_o_direct_(key, raw_l3, used_od)) {
            if (out_stats) *out_stats = st;
            return false;
        }
        Meta m{};
        const uint8_t* payload = nullptr;
        size_t pay_len = 0;
        if (!decode_and_verify_frame_(raw_l3.data(), raw_l3.size(), m, payload, pay_len)) return false;

        uint32_t hdr_len = 0;
        std::memcpy(&hdr_len, &raw_l3[8], 4);
        const size_t exact_len = kLmkdnPrefixLen + hdr_len + pay_len;
        std::vector<uint8_t> clean_frame(raw_l3.begin(), raw_l3.begin() + exact_len);
        insert_l2_pinned_(key, clean_frame, m);
        promote_payload_to_l1_and_unpack_(key, m, payload, unpack_from_dev);

        st.hit_tier = 3;
        st.used_o_direct = used_od;
        st.frame_bytes = exact_len;
        st.io_ms = elapsed_ms(t0);
        if (out_stats) *out_stats = st;
        return true;
    }

    bool set_pin(const std::string& key, bool pinned) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = l1_map_.find(key);
        if (it == l1_map_.end()) return false;
        it->second.pinned = pinned;
        return true;
    }

    // Drop L1 (and optionally L2) entry to test deterministic L2 / L3 O_DIRECT hits!
    void evict_tier_for_test(const std::string& key, bool drop_l1, bool drop_l2) {
        std::lock_guard<std::mutex> lk(mu_);
        if (drop_l1) {
            auto it1 = l1_map_.find(key);
            if (it1 != l1_map_.end()) {
                l1_used_bytes_ -= it1->second.bytes;
                cudaFree(it1->second.d_fp8);
                cudaFree(it1->second.d_scales);
                l1_map_.erase(it1);
            }
        }
        if (drop_l2) {
            auto it2 = l2_map_.find(key);
            if (it2 != l2_map_.end()) {
                l2_used_bytes_ -= it2->second.len;
                cudaFreeHost(it2->second.h_pinned);
                l2_map_.erase(it2);
                l2_lru_.erase(std::remove(l2_lru_.begin(), l2_lru_.end(), key), l2_lru_.end());
            }
        }
    }

    size_t l3_hydrated_count() const { return l3_catalog_.size(); }

private:
    struct Meta {
        int num_text = 0;
        int num_cvid = 0;
        int cvid_lh = 0;
        int cvid_lw = 0;
        int num_caud = 0;
        size_t total_elems = 0;
    };

    struct L1Slot {
        void* d_fp8 = nullptr;
        float* d_scales = nullptr;
        size_t bytes = 0;
        bool pinned = false;
        Meta meta;
    };

    struct L2Slot {
        uint8_t* h_pinned = nullptr;
        size_t len = 0;
        Meta meta;
    };

    std::mutex mu_;
    std::string l3_dir_;
    size_t l1_max_bytes_ = 0, l1_used_bytes_ = 0;
    size_t l2_max_bytes_ = 0, l2_used_bytes_ = 0;
    cudaStream_t kdn_stream_ = nullptr;
    std::unordered_map<std::string, L1Slot> l1_map_;
    std::unordered_map<std::string, L2Slot> l2_map_;
    std::deque<std::string> l2_lru_;
    std::unordered_map<std::string, Meta> l3_catalog_;

    void evict_l1_if_needed_(size_t incoming) {
        while (l1_used_bytes_ + incoming > l1_max_bytes_ && !l1_map_.empty()) {
            auto victim = l1_map_.end();
            for (auto it = l1_map_.begin(); it != l1_map_.end(); ++it) {
                if (!it->second.pinned) { victim = it; break; }
            }
            if (victim == l1_map_.end()) break;
            l1_used_bytes_ -= victim->second.bytes;
            cudaFree(victim->second.d_fp8);
            cudaFree(victim->second.d_scales);
            l1_map_.erase(victim);
        }
    }

    void insert_l2_pinned_(const std::string& key, const std::vector<uint8_t>& frame, const Meta& m) {
        auto old = l2_map_.find(key);
        if (old != l2_map_.end()) {
            l2_used_bytes_ -= old->second.len;
            cudaFreeHost(old->second.h_pinned);
            l2_map_.erase(old);
            l2_lru_.erase(std::remove(l2_lru_.begin(), l2_lru_.end(), key), l2_lru_.end());
        }
        while (l2_used_bytes_ + frame.size() > l2_max_bytes_ && !l2_lru_.empty()) {
            std::string vk = l2_lru_.front();
            l2_lru_.pop_front();
            auto vit = l2_map_.find(vk);
            if (vit != l2_map_.end()) {
                write_l3_o_direct_(vk, vit->second.h_pinned, vit->second.len);
                l3_catalog_[vk] = vit->second.meta;
                l2_used_bytes_ -= vit->second.len;
                cudaFreeHost(vit->second.h_pinned);
                l2_map_.erase(vit);
            }
        }
        uint8_t* hp = nullptr;
        H3_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&hp), frame.size(), cudaHostAllocPortable));
        std::memcpy(hp, frame.data(), frame.size());
        l2_map_[key] = L2Slot{hp, frame.size(), m};
        l2_lru_.push_back(key);
        l2_used_bytes_ += frame.size();
    }

    template <typename Fn>
    void promote_payload_to_l1_and_unpack_(const std::string& key, const Meta& m, const uint8_t* payload, Fn&& unpack_fn) {
        const size_t fp8_bytes = m.total_elems;
        const size_t scale_bytes = ((m.total_elems + kFp8BlockElems - 1) / kFp8BlockElems) * sizeof(float);
        evict_l1_if_needed_(fp8_bytes + scale_bytes);
        void* d_fp8 = nullptr;
        float* d_scales = nullptr;
        H3_CUDA_CHECK(cudaMalloc(&d_fp8, fp8_bytes));
        H3_CUDA_CHECK(cudaMalloc(&d_scales, scale_bytes));
        H3_CUDA_CHECK(cudaMemcpyAsync(d_fp8, payload, fp8_bytes, cudaMemcpyHostToDevice, kdn_stream_));
        H3_CUDA_CHECK(cudaMemcpyAsync(d_scales, payload + fp8_bytes, scale_bytes, cudaMemcpyHostToDevice, kdn_stream_));
        l1_map_[key] = L1Slot{d_fp8, d_scales, fp8_bytes + scale_bytes, false, m};
        l1_used_bytes_ += (fp8_bytes + scale_bytes);
        unpack_fn(d_fp8, d_scales, m);
    }

    static bool parse_shape_meta_(const std::string& hdr_json, Meta& m) {
        auto pos = hdr_json.find("\"shape\":[");
        if (pos == std::string::npos) return false;
        pos += 9;
        int vals[5] = {0, 0, 0, 0, 0};
        for (int i = 0; i < 5; ++i) {
            char* next = nullptr;
            vals[i] = static_cast<int>(std::strtol(hdr_json.c_str() + pos, &next, 10));
            if (next == hdr_json.c_str() + pos) return false;
            pos = static_cast<size_t>(next - hdr_json.c_str());
            while (pos < hdr_json.size() && (hdr_json[pos] == ',' || hdr_json[pos] == ' ')) ++pos;
        }
        m.num_text = vals[0];
        m.num_cvid = vals[1];
        m.cvid_lh  = vals[2];
        m.cvid_lw  = vals[3];
        m.num_caud = vals[4];
        m.total_elems = static_cast<size_t>(m.num_text) * 5120 +
                        static_cast<size_t>(m.num_cvid) * 96 +
                        static_cast<size_t>(m.num_caud) * 32;
        return m.total_elems > 0;
    }

    static bool decode_and_verify_frame_(
        const uint8_t* raw, size_t raw_len, Meta& out_meta, const uint8_t*& out_payload, size_t& out_pay_len)
    {
        if (raw_len < kLmkdnPrefixLen || std::memcmp(raw, kLmkdnMagic, 8) != 0) return false;
        uint32_t hdr_len = 0;
        uint64_t pay_len = 0;
        uint32_t exp_crc = 0;
        std::memcpy(&hdr_len, raw + 8, 4);
        std::memcpy(&pay_len, raw + 12, 8);
        std::memcpy(&exp_crc, raw + 20, 4);
        if (raw_len < kLmkdnPrefixLen + hdr_len + pay_len) return false;

        const uint8_t* hdr_p = raw + kLmkdnPrefixLen;
        const uint8_t* pay_p = hdr_p + hdr_len;
        const uint32_t act_crc = crc32_ieee_two(hdr_p, hdr_len, pay_p, static_cast<size_t>(pay_len));
        if (act_crc != exp_crc) return false;

        std::string hdr_str(reinterpret_cast<const char*>(hdr_p), hdr_len);
        if (!parse_shape_meta_(hdr_str, out_meta)) return false;
        out_payload = pay_p;
        out_pay_len = static_cast<size_t>(pay_len);
        return true;
    }

    bool write_l3_o_direct_(const std::string& key, const uint8_t* frame, size_t frame_len) const {
        const std::string fname = sha256_hex(key) + ".kdn";
        const std::string tmp_path = l3_dir_ + "/" + fname + ".tmp";
        const std::string dst_path = l3_dir_ + "/" + fname;

        const size_t aligned_len = ((std::max<size_t>(frame_len, 1) + kODirectAlign - 1) / kODirectAlign) * kODirectAlign;
        void* aligned_buf = nullptr;
        if (posix_memalign(&aligned_buf, kODirectAlign, aligned_len) != 0 || !aligned_buf) return false;
        std::memset(aligned_buf, 0, aligned_len);
        std::memcpy(aligned_buf, frame, frame_len);

        bool used_od = false;
#ifdef __linux__
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | 0x4000 /*O_DIRECT*/, 0644);
        if (fd >= 0) {
            used_od = true;
        } else {
            fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
#else
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
        if (fd < 0) {
            std::free(aligned_buf);
            return false;
        }
        size_t written = 0;
        while (written < aligned_len) {
            ssize_t w = ::write(fd, static_cast<const uint8_t*>(aligned_buf) + written, aligned_len - written);
            if (w <= 0) break;
            written += static_cast<size_t>(w);
        }
        ::fsync(fd);
        ::close(fd);
        std::free(aligned_buf);
        if (written != aligned_len) return false;
        ::rename(tmp_path.c_str(), dst_path.c_str());
        return used_od;
    }

    bool read_l3_o_direct_(const std::string& key, std::vector<uint8_t>& out_raw, bool& used_od) const {
        const std::string path = l3_dir_ + "/" + sha256_hex(key) + ".kdn";
        struct stat st{};
        if (stat(path.c_str(), &st) != 0 || st.st_size < static_cast<off_t>(kLmkdnPrefixLen)) return false;
        const size_t flen = static_cast<size_t>(st.st_size);
        const size_t aligned_len = ((flen + kODirectAlign - 1) / kODirectAlign) * kODirectAlign;

        void* aligned_buf = nullptr;
        if (posix_memalign(&aligned_buf, kODirectAlign, aligned_len) != 0 || !aligned_buf) return false;

        used_od = false;
#ifdef __linux__
        int fd = ::open(path.c_str(), O_RDONLY | 0x4000 /*O_DIRECT*/);
        if (fd >= 0) used_od = true;
        else fd = ::open(path.c_str(), O_RDONLY);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
#endif
        if (fd < 0) {
            std::free(aligned_buf);
            return false;
        }
        size_t rd = 0;
        while (rd < flen) {
            ssize_t n = ::read(fd, static_cast<uint8_t*>(aligned_buf) + rd, aligned_len - rd);
            if (n <= 0) break;
            rd += static_cast<size_t>(n);
        }
        ::close(fd);
        if (rd < kLmkdnPrefixLen) {
            std::free(aligned_buf);
            return false;
        }
        out_raw.assign(static_cast<const uint8_t*>(aligned_buf), static_cast<const uint8_t*>(aligned_buf) + std::min(rd, flen));
        std::free(aligned_buf);
        return true;
    }

    void hydrate_l3_catalog_() {
        DIR* d = opendir(l3_dir_.c_str());
        if (!d) return;
        while (struct dirent* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.size() <= 4 || name.substr(name.size() - 4) != ".kdn") continue;
            std::string p = l3_dir_ + "/" + name;
            int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) continue;
            uint8_t prefix[kLmkdnPrefixLen];
            if (::read(fd, prefix, kLmkdnPrefixLen) == static_cast<ssize_t>(kLmkdnPrefixLen) &&
                std::memcmp(prefix, kLmkdnMagic, 8) == 0) {
                uint32_t hdr_len = 0;
                std::memcpy(&hdr_len, prefix + 8, 4);
                if (hdr_len > 0 && hdr_len < 65536) {
                    std::string hdr(hdr_len, '\0');
                    if (::read(fd, hdr.data(), hdr_len) == static_cast<ssize_t>(hdr_len)) {
                        Meta m{};
                        auto kp = hdr.find("\"key\":\"");
                        if (kp != std::string::npos && parse_shape_meta_(hdr, m)) {
                            kp += 7;
                            auto ke = hdr.find('"', kp);
                            if (ke != std::string::npos) {
                                l3_catalog_[hdr.substr(kp, ke - kp)] = m;
                            }
                        }
                    }
                }
            }
            ::close(fd);
        }
        closedir(d);
    }
};

} // namespace ominix::h3
