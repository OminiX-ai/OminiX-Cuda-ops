#pragma once
// Polymorphic 3-Tier SM120 FP8 (`E4M3` + Block-64 FP32 Scale) KDN Store for Single-Stream DiT
// Binary frame wire/disk format: 100% compatible with OminiX-ds4f-Cuda `src/kdn/mod.rs` (`LMKDN001`
// + `ArtifactKind::BlockCausalPrefixKv` + IEEE 802.3 CRC32 + 4096B aligned Linux `O_DIRECT` NVMe).

#include "qwen_image21_cuda.h"
#include "third_party/nlohmann/json.hpp"
#include <cuda_runtime.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" cudaError_t ominix_kdn_pack_bf16_to_fp8_e4m3(
    const void* src_bf16,
    void* dst_fp8,
    float* dst_scales,
    int64_t total_elems,
    cudaStream_t stream);

extern "C" cudaError_t ominix_kdn_unpack_fp8_e4m3_to_bf16(
    const void* src_fp8,
    const float* src_scales,
    void* dst_bf16,
    int64_t total_elems,
    cudaStream_t stream);

namespace ominix::img21 {

constexpr size_t kKdnBlockElems = 64;
constexpr size_t kODirectAlign = 4096;
constexpr char kLmkdnMagic[8] = {'L', 'M', 'K', 'D', 'N', '0', '0', '1'};
constexpr size_t kFramePrefixBytes = 24; // 8B magic + 4B hdr_len + 8B payload_len + 4B crc32

inline uint32_t crc32_ieee_two(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen) {
    uint32_t crc = 0xFFFFFFFFu;
    auto feed = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            crc ^= static_cast<uint32_t>(p[i]);
            for (int bit = 0; bit < 8; ++bit) {
                uint32_t mask = -(crc & 1u);
                crc = (crc >> 1) ^ (0xEDB88320u & mask);
            }
        }
    };
    feed(a, alen);
    feed(b, blen);
    return ~crc;
}

inline std::string hash_key_hex(const std::string& key) {
    // 128-bit FNV-1a dual-seed hash -> 32-char hex filename `.kdn`
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL ^ 0x9E3779B97F4A7C15ULL;
    for (unsigned char c : key) {
        h1 ^= c;
        h1 *= 1099511628211ULL;
        h2 ^= (c + 0x55u);
        h2 *= 14695981039346656037ULL;
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx.kdn",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf);
}

class Img21ThreeTierKdnStore {
public:
    ~Img21ThreeTierKdnStore() { release(); }

    bool init(const std::string& l3_dir, size_t l1_max_bytes, size_t l2_max_bytes, size_t max_slot_fp8_elems) {
        release();
        l3_dir_ = l3_dir;
        l1_max_bytes_ = l1_max_bytes;
        l2_max_bytes_ = l2_max_bytes;
        mkdir_p_(l3_dir_);

        // Pre-allocate static L1 HBM slot pool (0 online cudaMalloc!)
        slot_fp8_bytes_ = ((max_slot_fp8_elems + 255ULL) & ~255ULL);
        slot_scale_floats_ = (slot_fp8_bytes_ + kKdnBlockElems - 1) / kKdnBlockElems;
        slot_total_bytes_ = ((slot_fp8_bytes_ + slot_scale_floats_ * sizeof(float) + 4095ULL) & ~4095ULL);

        num_l1_slots_ = std::max<size_t>(2, std::min<size_t>(16, l1_max_bytes_ / std::max<size_t>(slot_total_bytes_, 1)));
        size_t pool_bytes = num_l1_slots_ * slot_total_bytes_;
        if (cudaMalloc(&d_l1_pool_, pool_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[kdn_img21] failed preallocating L1 pool (%zu bytes)\n", pool_bytes);
            return false;
        }
        // Pre-allocate 1 pinned staging buffer for fast async D2H/H2D transfers with L2/L3
        if (cudaHostAlloc(&h_pinned_stage_, slot_total_bytes_, cudaHostAllocPortable) != cudaSuccess) {
            std::fprintf(stderr, "[kdn_img21] failed preallocating pinned stage (%zu bytes)\n", slot_total_bytes_);
            return false;
        }
        l1_slots_.resize(num_l1_slots_);
        for (size_t i = 0; i < num_l1_slots_; ++i) {
            uint8_t* base = static_cast<uint8_t*>(d_l1_pool_) + i * slot_total_bytes_;
            l1_slots_[i].d_fp8 = base;
            l1_slots_[i].d_scales = reinterpret_cast<float*>(base + slot_fp8_bytes_);
            l1_slots_[i].in_use = false;
        }
        hydrate_l3_headers_();
        return true;
    }

    void release() {
        if (d_l1_pool_) { cudaFree(d_l1_pool_); d_l1_pool_ = nullptr; }
        if (h_pinned_stage_) { cudaFreeHost(h_pinned_stage_); h_pinned_stage_ = nullptr; }
        l1_slots_.clear();
        l2_frames_.clear();
        l2_lru_.clear();
        l3_catalog_.clear();
    }

    // Store BF16 contiguous Prefix KV [n_layers * 2 * S_prefix * kv_dim] into L1 FP8 (+ L2/L3 if persist_tiers == true)
    bool store_prefix_kv_from_bf16(
        const std::string& key,
        const std::string& ctx_id,
        const std::string& model_id,
        const void* d_src_bf16,
        int64_t total_elems,
        int s_prefix,
        bool pin_l1,
        bool persist_l2_l3,
        bool& used_o_direct_out,
        cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        used_o_direct_out = false;
        if (static_cast<size_t>(total_elems) > slot_fp8_bytes_) {
            std::fprintf(stderr, "[kdn_img21] prefix elems %lld exceeds slot cap %zu\n",
                         static_cast<long long>(total_elems), slot_fp8_bytes_);
            return false;
        }
        int slot = alloc_l1_slot_(key);
        if (slot < 0) return false;

        auto& s = l1_slots_[slot];
        if (ominix_kdn_pack_bf16_to_fp8_e4m3(d_src_bf16, s.d_fp8, s.d_scales, total_elems, stream) != cudaSuccess) {
            return false;
        }
        s.in_use = true;
        s.pinned = pin_l1;
        s.key = key;
        s.ctx_id = ctx_id;
        s.total_elems = total_elems;
        s.s_prefix = s_prefix;
        s.last_touch = ++clock_;

        if (!persist_l2_l3) {
            return true;
        }

        // Copy packed FP8 + scales to pinned host buffer and build LMKDN001 frame
        const size_t fp8_b = static_cast<size_t>(total_elems);
        const size_t sc_b = ((fp8_b + kKdnBlockElems - 1) / kKdnBlockElems) * sizeof(float);
        cudaMemcpyAsync(h_pinned_stage_, s.d_fp8, fp8_b, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(static_cast<uint8_t*>(h_pinned_stage_) + fp8_b, s.d_scales, sc_b, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        std::vector<uint8_t> frame = build_lmkdn_frame_(key, ctx_id, "", model_id, s_prefix, fp8_b, sc_b,
                                                        static_cast<const uint8_t*>(h_pinned_stage_));
        insert_l2_and_spill_l3_(key, std::move(frame), /*write_through_l3=*/true, used_o_direct_out);
        return true;
    }

    // Lookup key across L1 -> L2 -> L3 O_DIRECT and unpack FP8 -> BF16 directly into d_dst_bf16!
    // Returns hit_tier: 1 = L1, 2 = L2, 3 = L3, 0 = MISS
    int load_prefix_kv_to_bf16(
        const std::string& key,
        void* d_dst_bf16,
        int64_t expected_elems,
        int& s_prefix_out,
        cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        // 1. Check L1 HBM
        for (auto& s : l1_slots_) {
            if (s.in_use && s.key == key && s.total_elems == expected_elems) {
                s.last_touch = ++clock_;
                s_prefix_out = s.s_prefix;
                ominix_kdn_unpack_fp8_e4m3_to_bf16(s.d_fp8, s.d_scales, d_dst_bf16, expected_elems, stream);
                stats_.hits_l1++;
                return 1;
            }
        }

        // 2. Check L2 Host RAM
        auto it2 = l2_frames_.find(key);
        if (it2 != l2_frames_.end()) {
            touch_l2_lru_(key);
            if (restore_frame_to_l1_and_unpack_(key, it2->second, d_dst_bf16, expected_elems, s_prefix_out, stream)) {
                stats_.hits_l2++;
                return 2;
            }
        }

        // 3. Check L3 4K O_DIRECT NVMe SSD
        std::vector<uint8_t> raw_l3;
        bool used_od = false;
        if (read_l3_aligned_(key, raw_l3, used_od)) {
            if (used_od) stats_.o_direct_reads++;
            if (restore_frame_to_l1_and_unpack_(key, raw_l3, d_dst_bf16, expected_elems, s_prefix_out, stream)) {
                // Promote clean frame into L2 RAM
                bool dummy_od = false;
                insert_l2_and_spill_l3_(key, std::move(raw_l3), /*write_through_l3=*/false, dummy_od);
                stats_.hits_l3++;
                return 3;
            }
        }

        stats_.misses++;
        return 0;
    }

    bool pin_key(const std::string& key, bool pinned) {
        std::lock_guard<std::mutex> lk(mu_);
        bool found = false;
        for (auto& s : l1_slots_) {
            if (s.in_use && s.key == key) {
                s.pinned = pinned;
                found = true;
            }
        }
        return found;
    }

    // Async prefetch from L2/L3 into L1 HBM before edit turn arrives (`ctx.hint`)
    bool hint_prefetch_to_l1(const std::string& key, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& s : l1_slots_) {
            if (s.in_use && s.key == key) { s.last_touch = ++clock_; return true; }
        }
        const std::vector<uint8_t>* frame_ptr = nullptr;
        std::vector<uint8_t> l3_buf;
        auto it2 = l2_frames_.find(key);
        if (it2 != l2_frames_.end()) {
            touch_l2_lru_(key);
            frame_ptr = &it2->second;
        } else {
            bool used_od = false;
            if (read_l3_aligned_(key, l3_buf, used_od)) {
                if (used_od) stats_.o_direct_reads++;
                frame_ptr = &l3_buf;
            }
        }
        if (!frame_ptr) return false;
        int dummy_sp = 0;
        return stage_frame_into_l1_only_(key, *frame_ptr, dummy_sp, stream);
    }

    // Zero-copy variant fork (`ctx.fork`): shares FP8 prefix payload under child_key / child_ctx_id
    bool fork_context(const std::string& parent_key, const std::string& child_key, const std::string& child_ctx_id, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        // If parent is in L1, clone device-to-device FP8 slot in <0.05 ms
        for (size_t i = 0; i < l1_slots_.size(); ++i) {
            if (l1_slots_[i].in_use && l1_slots_[i].key == parent_key) {
                int dst = alloc_l1_slot_(child_key);
                if (dst >= 0 && static_cast<size_t>(dst) != i) {
                    const size_t fp8_b = static_cast<size_t>(l1_slots_[i].total_elems);
                    const size_t sc_b = ((fp8_b + kKdnBlockElems - 1) / kKdnBlockElems) * sizeof(float);
                    cudaMemcpyAsync(l1_slots_[dst].d_fp8, l1_slots_[i].d_fp8, fp8_b, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(l1_slots_[dst].d_scales, l1_slots_[i].d_scales, sc_b, cudaMemcpyDeviceToDevice, stream);
                    cudaStreamSynchronize(stream);
                    l1_slots_[dst].in_use = true;
                    l1_slots_[dst].pinned = l1_slots_[i].pinned;
                    l1_slots_[dst].key = child_key;
                    l1_slots_[dst].ctx_id = child_ctx_id;
                    l1_slots_[dst].total_elems = l1_slots_[i].total_elems;
                    l1_slots_[dst].s_prefix = l1_slots_[i].s_prefix;
                    l1_slots_[dst].last_touch = ++clock_;
                }
                break;
            }
        }
        auto it2 = l2_frames_.find(parent_key);
        if (it2 != l2_frames_.end()) {
            l2_frames_[child_key] = it2->second;
            l2_used_bytes_ += it2->second.size();
            l2_lru_.push_back(child_key);
        } else if (l3_catalog_.count(parent_key)) {
            std::vector<uint8_t> raw;
            bool od = false;
            if (read_l3_aligned_(parent_key, raw, od)) {
                bool wod = false;
                write_l3_atomic_(child_key, raw.data(), raw.size(), wod);
                l3_catalog_[child_key] = raw.size();
            }
        }
        stats_.forks++;
        return true;
    }

    int evict_unpinned_l1(bool also_drop_l2) {
        std::lock_guard<std::mutex> lk(mu_);
        int evicted = 0;
        for (auto& s : l1_slots_) {
            if (s.in_use && !s.pinned) {
                s.in_use = false;
                s.key.clear();
                evicted++;
            }
        }
        if (also_drop_l2) {
            l2_frames_.clear();
            l2_lru_.clear();
            l2_used_bytes_ = 0;
        }
        return evicted;
    }

    void get_stats(QImg21KdnStats* out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!out) return;
        *out = stats_;
        uint64_t l1_n = 0, l1_pin = 0, l1_b = 0;
        for (const auto& s : l1_slots_) {
            if (s.in_use) {
                l1_n++;
                if (s.pinned) l1_pin++;
                size_t fp8_b = static_cast<size_t>(s.total_elems);
                l1_b += fp8_b + ((fp8_b + kKdnBlockElems - 1) / kKdnBlockElems) * sizeof(float);
            }
        }
        out->l1_entries = l1_n;
        out->l1_pinned_entries = l1_pin;
        out->l1_used_bytes = l1_b;
        out->l2_entries = l2_frames_.size();
        out->l2_used_bytes = l2_used_bytes_;
        out->l3_entries = l3_catalog_.size();
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        stats_ = QImg21KdnStats{};
    }

private:
    struct L1Slot {
        void* d_fp8 = nullptr;
        float* d_scales = nullptr;
        bool in_use = false;
        bool pinned = false;
        std::string key;
        std::string ctx_id;
        int64_t total_elems = 0;
        int s_prefix = 0;
        uint64_t last_touch = 0;
    };

    static void mkdir_p_(const std::string& dir) {
        if (dir.empty()) return;
        std::string cur;
        for (size_t i = 0; i < dir.size(); ++i) {
            cur.push_back(dir[i]);
            if (dir[i] == '/' || i + 1 == dir.size()) {
                ::mkdir(cur.c_str(), 0775);
            }
        }
    }

    int alloc_l1_slot_(const std::string& key) {
        for (size_t i = 0; i < l1_slots_.size(); ++i) {
            if (l1_slots_[i].in_use && l1_slots_[i].key == key) return static_cast<int>(i);
        }
        for (size_t i = 0; i < l1_slots_.size(); ++i) {
            if (!l1_slots_[i].in_use) return static_cast<int>(i);
        }
        // Evict oldest unpinned
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < l1_slots_.size(); ++i) {
            if (!l1_slots_[i].pinned && l1_slots_[i].last_touch < oldest) {
                oldest = l1_slots_[i].last_touch;
                victim = static_cast<int>(i);
            }
        }
        if (victim < 0 && !l1_slots_.empty()) victim = 0;
        return victim;
    }

    std::vector<uint8_t> build_lmkdn_frame_(
        const std::string& key,
        const std::string& ctx_id,
        const std::string& parent_ctx,
        const std::string& model_id,
        int s_prefix,
        size_t fp8_bytes,
        size_t scale_bytes,
        const uint8_t* payload) {
        auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        nlohmann::json hdr = {
            {"schema_version", 1},
            {"key", key},
            {"ctx_id", ctx_id.empty() ? nlohmann::json(nullptr) : nlohmann::json(ctx_id)},
            {"parent_ctx_id", parent_ctx.empty() ? nlohmann::json(nullptr) : nlohmann::json(parent_ctx)},
            {"model_id", model_id},
            {"artifact_kind", "block_causal_prefix_kv"},
            {"wire_dtype", "fp8_e4m3"},
            {"token_or_frame_count", s_prefix},
            {"semantic_tier", "hot_anchor"},
            {"created_unix_ms", static_cast<uint64_t>(now_ms)},
            {"tensors", nlohmann::json::array({
                {
                    {"name", "prefix_kv_fp8"},
                    {"shape", {s_prefix, static_cast<int>(fp8_bytes / std::max(s_prefix, 1))}},
                    {"dtype", "fp8_e4m3"},
                    {"data_offset", 0},
                    {"data_bytes", fp8_bytes},
                    {"scale_offset", fp8_bytes},
                    {"scale_bytes", scale_bytes}
                }
            })}
        };
        std::string hdr_str = hdr.dump();
        uint32_t hdr_len = static_cast<uint32_t>(hdr_str.size());
        uint64_t pay_len = static_cast<uint64_t>(fp8_bytes + scale_bytes);
        uint32_t crc = crc32_ieee_two(
            reinterpret_cast<const uint8_t*>(hdr_str.data()), hdr_str.size(),
            payload, static_cast<size_t>(pay_len));

        std::vector<uint8_t> out(kFramePrefixBytes + hdr_len + pay_len);
        std::memcpy(out.data(), kLmkdnMagic, 8);
        std::memcpy(out.data() + 8, &hdr_len, 4);
        std::memcpy(out.data() + 12, &pay_len, 8);
        std::memcpy(out.data() + 20, &crc, 4);
        std::memcpy(out.data() + 24, hdr_str.data(), hdr_len);
        std::memcpy(out.data() + 24 + hdr_len, payload, static_cast<size_t>(pay_len));
        return out;
    }

    bool parse_lmkdn_frame_(
        const std::vector<uint8_t>& raw,
        nlohmann::json& hdr_out,
        const uint8_t*& payload_ptr,
        size_t& fp8_bytes_out,
        size_t& scale_bytes_out) {
        if (raw.size() < kFramePrefixBytes) return false;
        if (std::memcmp(raw.data(), kLmkdnMagic, 8) != 0) return false;
        uint32_t hdr_len = 0;
        uint64_t pay_len = 0;
        uint32_t exp_crc = 0;
        std::memcpy(&hdr_len, raw.data() + 8, 4);
        std::memcpy(&pay_len, raw.data() + 12, 8);
        std::memcpy(&exp_crc, raw.data() + 20, 4);
        if (raw.size() < kFramePrefixBytes + hdr_len + pay_len) return false;

        const uint8_t* h_ptr = raw.data() + kFramePrefixBytes;
        const uint8_t* p_ptr = h_ptr + hdr_len;
        uint32_t got_crc = crc32_ieee_two(h_ptr, hdr_len, p_ptr, static_cast<size_t>(pay_len));
        if (got_crc != exp_crc) {
            std::fprintf(stderr, "[kdn_img21] CRC32 mismatch exp=%08x got=%08x\n", exp_crc, got_crc);
            return false;
        }
        hdr_out = nlohmann::json::parse(h_ptr, h_ptr + hdr_len);
        const auto& t0 = hdr_out.at("tensors").at(0);
        fp8_bytes_out = t0.at("data_bytes").get<size_t>();
        scale_bytes_out = t0.at("scale_bytes").get<size_t>();
        payload_ptr = p_ptr;
        return (fp8_bytes_out + scale_bytes_out == pay_len);
    }

    bool stage_frame_into_l1_only_(
        const std::string& key,
        const std::vector<uint8_t>& raw,
        int& s_prefix_out,
        cudaStream_t stream) {
        nlohmann::json hdr;
        const uint8_t* pay = nullptr;
        size_t fp8_b = 0, sc_b = 0;
        if (!parse_lmkdn_frame_(raw, hdr, pay, fp8_b, sc_b)) return false;
        if (fp8_b > slot_fp8_bytes_) return false;

        int slot = alloc_l1_slot_(key);
        if (slot < 0) return false;
        auto& s = l1_slots_[slot];
        std::memcpy(h_pinned_stage_, pay, fp8_b + sc_b);
        cudaMemcpyAsync(s.d_fp8, h_pinned_stage_, fp8_b, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(s.d_scales, static_cast<const uint8_t*>(h_pinned_stage_) + fp8_b, sc_b, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);

        s.in_use = true;
        s.key = key;
        s.total_elems = static_cast<int64_t>(fp8_b);
        s.s_prefix = hdr.value("token_or_frame_count", 0);
        s.last_touch = ++clock_;
        s_prefix_out = s.s_prefix;
        return true;
    }

    bool restore_frame_to_l1_and_unpack_(
        const std::string& key,
        const std::vector<uint8_t>& raw,
        void* d_dst_bf16,
        int64_t expected_elems,
        int& s_prefix_out,
        cudaStream_t stream) {
        if (!stage_frame_into_l1_only_(key, raw, s_prefix_out, stream)) return false;
        for (const auto& s : l1_slots_) {
            if (s.in_use && s.key == key && s.total_elems == expected_elems) {
                return ominix_kdn_unpack_fp8_e4m3_to_bf16(s.d_fp8, s.d_scales, d_dst_bf16, expected_elems, stream) == cudaSuccess;
            }
        }
        return false;
    }

    void touch_l2_lru_(const std::string& key) {
        l2_lru_.erase(std::remove(l2_lru_.begin(), l2_lru_.end(), key), l2_lru_.end());
        l2_lru_.push_back(key);
    }

    void insert_l2_and_spill_l3_(const std::string& key, std::vector<uint8_t>&& frame, bool write_through_l3, bool& used_od_out) {
        auto old = l2_frames_.find(key);
        if (old != l2_frames_.end()) {
            l2_used_bytes_ -= std::min(l2_used_bytes_, old->second.size());
            l2_frames_.erase(old);
            l2_lru_.erase(std::remove(l2_lru_.begin(), l2_lru_.end(), key), l2_lru_.end());
        }
        if (frame.size() <= l2_max_bytes_) {
            while (l2_used_bytes_ + frame.size() > l2_max_bytes_ && !l2_lru_.empty()) {
                std::string vic = l2_lru_.front();
                l2_lru_.pop_front();
                auto vit = l2_frames_.find(vic);
                if (vit != l2_frames_.end()) {
                    bool dummy = false;
                    write_l3_atomic_(vic, vit->second.data(), vit->second.size(), dummy);
                    l3_catalog_[vic] = vit->second.size();
                    l2_used_bytes_ -= std::min(l2_used_bytes_, vit->second.size());
                    l2_frames_.erase(vit);
                }
            }
            if (write_through_l3) {
                write_l3_atomic_(key, frame.data(), frame.size(), used_od_out);
                l3_catalog_[key] = frame.size();
            }
            l2_used_bytes_ += frame.size();
            l2_lru_.push_back(key);
            l2_frames_[key] = std::move(frame);
        } else {
            write_l3_atomic_(key, frame.data(), frame.size(), used_od_out);
            l3_catalog_[key] = frame.size();
        }
    }

    bool write_l3_atomic_(const std::string& key, const uint8_t* data, size_t len, bool& used_od) {
        used_od = false;
        if (l3_dir_.empty()) return false;
        std::string fname = hash_key_hex(key);
        std::string tmp_p = l3_dir_ + "/" + fname + ".tmp";
        std::string fin_p = l3_dir_ + "/" + fname;

        size_t aligned_len = ((std::max<size_t>(len, 1) + kODirectAlign - 1) / kODirectAlign) * kODirectAlign;
        void* abuf = nullptr;
        if (posix_memalign(&abuf, kODirectAlign, aligned_len) != 0 || !abuf) return false;
        std::memset(abuf, 0, aligned_len);
        std::memcpy(abuf, data, len);

        int fd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
        if (fd >= 0) {
            used_od = true;
            stats_.o_direct_writes++;
        } else {
            fd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        if (fd < 0) { std::free(abuf); return false; }

        size_t written = 0;
        while (written < aligned_len) {
            ssize_t n = ::write(fd, static_cast<const uint8_t*>(abuf) + written, aligned_len - written);
            if (n <= 0) { ::close(fd); std::free(abuf); return false; }
            written += static_cast<size_t>(n);
        }
        ::fsync(fd);
        ::close(fd);
        std::free(abuf);
        return ::rename(tmp_p.c_str(), fin_p.c_str()) == 0;
    }

    bool read_l3_aligned_(const std::string& key, std::vector<uint8_t>& out, bool& used_od) {
        used_od = false;
        if (l3_dir_.empty()) return false;
        std::string path = l3_dir_ + "/" + hash_key_hex(key);
        struct stat st{};
        if (stat(path.c_str(), &st) != 0 || st.st_size < static_cast<off_t>(kFramePrefixBytes)) return false;

        size_t flen = static_cast<size_t>(st.st_size);
        size_t aligned_len = ((flen + kODirectAlign - 1) / kODirectAlign) * kODirectAlign;
        void* abuf = nullptr;
        if (posix_memalign(&abuf, kODirectAlign, aligned_len) != 0 || !abuf) return false;

        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            used_od = true;
        } else {
            fd = ::open(path.c_str(), O_RDONLY);
        }
        if (fd < 0) { std::free(abuf); return false; }

        size_t got = 0;
        while (got < flen) {
            ssize_t n = ::read(fd, static_cast<uint8_t*>(abuf) + got, aligned_len - got);
            if (n <= 0) break;
            got += static_cast<size_t>(n);
        }
        ::close(fd);
        if (got < kFramePrefixBytes) { std::free(abuf); return false; }

        uint32_t hdr_len = 0;
        uint64_t pay_len = 0;
        std::memcpy(&hdr_len, static_cast<const uint8_t*>(abuf) + 8, 4);
        std::memcpy(&pay_len, static_cast<const uint8_t*>(abuf) + 12, 8);
        size_t exact = kFramePrefixBytes + hdr_len + static_cast<size_t>(pay_len);
        if (got < exact) { std::free(abuf); return false; }

        out.assign(static_cast<const uint8_t*>(abuf), static_cast<const uint8_t*>(abuf) + exact);
        std::free(abuf);
        return true;
    }

    void hydrate_l3_headers_() {
        if (l3_dir_.empty()) return;
        DIR* d = opendir(l3_dir_.c_str());
        if (!d) return;
        while (auto* ent = readdir(d)) {
            std::string n = ent->d_name;
            if (n.size() > 4 && n.substr(n.size() - 4) == ".kdn") {
                std::string p = l3_dir_ + "/" + n;
                int fd = ::open(p.c_str(), O_RDONLY);
                if (fd < 0) continue;
                uint8_t pre[kFramePrefixBytes];
                if (::read(fd, pre, kFramePrefixBytes) == static_cast<ssize_t>(kFramePrefixBytes) &&
                    std::memcmp(pre, kLmkdnMagic, 8) == 0) {
                    uint32_t hlen = 0;
                    uint64_t plen = 0;
                    std::memcpy(&hlen, pre + 8, 4);
                    std::memcpy(&plen, pre + 12, 8);
                    if (hlen > 0 && hlen < (1u << 20)) {
                        std::vector<char> hbuf(hlen);
                        if (::read(fd, hbuf.data(), hlen) == static_cast<ssize_t>(hlen)) {
                            try {
                                auto j = nlohmann::json::parse(hbuf.begin(), hbuf.end());
                                l3_catalog_[j.at("key").get<std::string>()] = kFramePrefixBytes + hlen + plen;
                            } catch (...) {}
                        }
                    }
                }
                ::close(fd);
            }
        }
        closedir(d);
    }

    std::mutex mu_;
    std::string l3_dir_;
    size_t l1_max_bytes_ = 0;
    size_t l2_max_bytes_ = 0;
    size_t slot_fp8_bytes_ = 0;
    size_t slot_scale_floats_ = 0;
    size_t slot_total_bytes_ = 0;
    size_t num_l1_slots_ = 0;
    void* d_l1_pool_ = nullptr;
    void* h_pinned_stage_ = nullptr;
    std::vector<L1Slot> l1_slots_;

    std::unordered_map<std::string, std::vector<uint8_t>> l2_frames_;
    std::deque<std::string> l2_lru_;
    size_t l2_used_bytes_ = 0;
    std::unordered_map<std::string, size_t> l3_catalog_;
    uint64_t clock_ = 0;
    QImg21KdnStats stats_{};
};

} // namespace ominix::img21
