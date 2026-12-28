#pragma once
// =============================================================================
// OminiX CUDA Phase 1 — MiniMax-H3 (33B Joint Audio-Video) Common C++17 Core
//   1. Zero-dependency POSIX mmap .safetensors shard loader
//   2. AOT Static Scratch HBM Arena (0 runtime cudaMalloc / cudaFree)
//   3. PinnedWeightSwapper (Host pinned mirror for OASP fast evict/restore)
//   4. Exact MiniMax-H3 PackedSequence (T2VA + Ref2VA/FL2VA) & Euler Scheduler
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define H3_CUDA_CHECK(expr)                                                                  \
    do {                                                                                     \
        cudaError_t err__ = (expr);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[MiniMaxH3][CUDA ERROR] %s:%d (%s): %s\n",                 \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(err__));              \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

namespace ominix::h3 {

using Clock = std::chrono::high_resolution_clock;
inline double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return 0x7FC0U;
    u += 0x7FFFU + ((u >> 16) & 1U);
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 1;
            while ((mant & 0x400U) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFU;
            u = sign | ((exp + 112) << 23) | (mant << 13);
        } else {
            u = sign;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000U | (mant << 13);
    } else {
        u = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// =============================================================================
// 1. Minimal Zero-Dependency POSIX mmap Safetensors Directory / File Loader
// =============================================================================
struct StTensorInfo {
    int shard_idx = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t data_offset = 0;
    size_t nbytes = 0;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }
};

class SafetensorsLoader {
public:
    SafetensorsLoader() = default;
    ~SafetensorsLoader() { close(); }
    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;

    void close() {
        for (auto& s : shards_) {
            if (s.base && s.base != MAP_FAILED) munmap(s.base, s.size);
            if (s.fd >= 0) ::close(s.fd);
        }
        shards_.clear();
        tensors_.clear();
    }

    bool open_path(const std::string& path) {
        close();
        struct stat st{};
        if (stat(path.c_str(), &st) != 0) return false;
        if (S_ISREG(st.st_mode)) {
            return add_safetensors_file_(path);
        }
        if (!S_ISDIR(st.st_mode)) return false;

        DIR* d = opendir(path.c_str());
        if (!d) return false;
        std::vector<std::string> files;
        while (struct dirent* e = readdir(d)) {
            std::string name = e->d_name;
            const std::string sfx = ".safetensors";
            if (name.size() > sfx.size() &&
                name.compare(name.size() - sfx.size(), sfx.size(), sfx) == 0) {
                files.push_back(path + "/" + name);
            }
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (const auto& f : files) {
            if (!add_safetensors_file_(f)) return false;
        }
        return !tensors_.empty();
    }

    const StTensorInfo* info(const std::string& key) const {
        auto it = tensors_.find(key);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    bool has(const std::string& key) const { return info(key) != nullptr; }

    const uint8_t* raw_ptr(const std::string& key) const {
        const auto* ti = info(key);
        if (!ti) return nullptr;
        return static_cast<const uint8_t*>(shards_[ti->shard_idx].base) + ti->data_offset;
    }

    bool load_f32(const std::string& key, std::vector<float>& out) const {
        const auto* ti = info(key);
        if (!ti) return false;
        const size_t n = ti->numel();
        out.resize(n);
        const uint8_t* p = raw_ptr(key);
        if (ti->dtype == "F32") {
            std::memcpy(out.data(), p, n * sizeof(float));
        } else if (ti->dtype == "BF16") {
            const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(u[i]);
        } else if (ti->dtype == "F16") {
            const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (size_t i = 0; i < n; ++i) out[i] = fp16_bits_to_f32(u[i]);
        } else {
            return false;
        }
        return true;
    }

    bool load_bf16(const std::string& key, std::vector<uint16_t>& out) const {
        const auto* ti = info(key);
        if (!ti) return false;
        const size_t n = ti->numel();
        out.resize(n);
        const uint8_t* p = raw_ptr(key);
        if (ti->dtype == "BF16") {
            std::memcpy(out.data(), p, n * sizeof(uint16_t));
        } else if (ti->dtype == "F32") {
            const float* f = reinterpret_cast<const float*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_bits(f[i]);
        } else if (ti->dtype == "F16") {
            const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_bits(fp16_bits_to_f32(u[i]));
        } else {
            return false;
        }
        return true;
    }

    size_t num_tensors() const { return tensors_.size(); }

private:
    struct Shard {
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };
    std::vector<Shard> shards_;
    std::unordered_map<std::string, StTensorInfo> tensors_;

    static void skip_ws_(const char*& p, const char* end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    static bool parse_str_(const char*& p, const char* end, std::string& out) {
        skip_ws_(p, end);
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\' && (p + 1) < end) {
                ++p;
                char c = *p++;
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else out.push_back(c);
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    static bool parse_i64_(const char*& p, const char* end, int64_t& val) {
        skip_ws_(p, end);
        char* next = nullptr;
        val = std::strtoll(p, &next, 10);
        if (next == p) return false;
        p = next;
        return true;
    }

    static bool skip_json_val_(const char*& p, const char* end) {
        skip_ws_(p, end);
        if (p >= end) return false;
        if (*p == '"') {
            std::string dummy;
            return parse_str_(p, end, dummy);
        }
        if (*p == '{' || *p == '[') {
            char open_c = *p, close_c = (*p == '{') ? '}' : ']';
            int depth = 1;
            ++p;
            while (p < end && depth > 0) {
                if (*p == '"') {
                    std::string dummy;
                    if (!parse_str_(p, end, dummy)) return false;
                    continue;
                }
                if (*p == open_c) ++depth;
                else if (*p == close_c) --depth;
                ++p;
            }
            return depth == 0;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
        return true;
    }

    bool add_safetensors_file_(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd);
            return false;
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        void* base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            ::close(fd);
            return false;
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8 + hdr_len > fsize) {
            munmap(base, fsize);
            ::close(fd);
            return false;
        }
        const int sidx = static_cast<int>(shards_.size());
        shards_.push_back({fd, base, fsize});

        const char* p = static_cast<const char*>(base) + 8;
        const char* end = p + hdr_len;
        const size_t data_base = 8 + static_cast<size_t>(hdr_len);

        skip_ws_(p, end);
        if (p >= end || *p != '{') return false;
        ++p;
        while (p < end) {
            skip_ws_(p, end);
            if (p < end && *p == '}') break;
            std::string key;
            if (!parse_str_(p, end, key)) return false;
            skip_ws_(p, end);
            if (p >= end || *p != ':') return false;
            ++p;
            if (key == "__metadata__") {
                if (!skip_json_val_(p, end)) return false;
            } else {
                skip_ws_(p, end);
                if (p >= end || *p != '{') return false;
                ++p;
                StTensorInfo ti;
                ti.shard_idx = sidx;
                size_t off0 = 0, off1 = 0;
                while (p < end) {
                    skip_ws_(p, end);
                    if (p < end && *p == '}') { ++p; break; }
                    std::string fkey;
                    if (!parse_str_(p, end, fkey)) return false;
                    skip_ws_(p, end);
                    if (p >= end || *p != ':') return false;
                    ++p;
                    skip_ws_(p, end);
                    if (fkey == "dtype") {
                        if (!parse_str_(p, end, ti.dtype)) return false;
                    } else if (fkey == "shape") {
                        if (p >= end || *p != '[') return false;
                        ++p;
                        while (p < end) {
                            skip_ws_(p, end);
                            if (p < end && *p == ']') { ++p; break; }
                            int64_t dim = 0;
                            if (!parse_i64_(p, end, dim)) return false;
                            ti.shape.push_back(dim);
                            skip_ws_(p, end);
                            if (p < end && *p == ',') ++p;
                        }
                    } else if (fkey == "data_offsets") {
                        if (p >= end || *p != '[') return false;
                        ++p;
                        int64_t a = 0, b = 0;
                        if (!parse_i64_(p, end, a)) return false;
                        skip_ws_(p, end);
                        if (p < end && *p == ',') ++p;
                        if (!parse_i64_(p, end, b)) return false;
                        skip_ws_(p, end);
                        if (p < end && *p == ']') ++p;
                        off0 = static_cast<size_t>(a);
                        off1 = static_cast<size_t>(b);
                    } else {
                        if (!skip_json_val_(p, end)) return false;
                    }
                    skip_ws_(p, end);
                    if (p < end && *p == ',') ++p;
                }
                ti.data_offset = data_base + off0;
                ti.nbytes = off1 - off0;
                tensors_[key] = std::move(ti);
            }
            skip_ws_(p, end);
            if (p < end && *p == ',') ++p;
        }
        return true;
    }
};

// =============================================================================
// 2. AOT Static Scratch HBM Arena (Zero runtime cudaMalloc / cudaFree)
// =============================================================================
class StaticDeviceArena {
public:
    StaticDeviceArena() = default;
    ~StaticDeviceArena() { release(); }

    void init(size_t capacity_bytes) {
        release();
        capacity_ = ((capacity_bytes + 255) / 256) * 256;
        H3_CUDA_CHECK(cudaMalloc(&base_, capacity_));
        H3_CUDA_CHECK(cudaMemset(base_, 0, std::min<size_t>(capacity_, 1024 * 1024)));
        offset_ = 0;
        peak_used_ = 0;
        runtime_mallocs_ = 0;
    }

    void reset() { offset_ = 0; }

    size_t mark() const { return offset_; }
    void rewind(size_t saved_offset) { offset_ = saved_offset; }

    void* carve(size_t bytes) {
        const size_t aligned = ((std::max<size_t>(bytes, 16) + 255) / 256) * 256;
        if (offset_ + aligned > capacity_) {
            std::fprintf(stderr, "[MiniMaxH3][Arena] OOM carving %zu B (used=%zu, cap=%zu)\n",
                         aligned, offset_, capacity_);
            std::abort();
        }
        void* ptr = static_cast<uint8_t*>(base_) + offset_;
        offset_ += aligned;
        if (offset_ > peak_used_) peak_used_ = offset_;
        return ptr;
    }

    template <typename T>
    T* carve_elems(size_t count) {
        return static_cast<T*>(carve(count * sizeof(T)));
    }

    void release() {
        if (base_) {
            cudaFree(base_);
            base_ = nullptr;
        }
        capacity_ = 0;
        offset_ = 0;
        peak_used_ = 0;
    }

    size_t capacity_bytes() const { return capacity_; }
    size_t peak_used_bytes() const { return peak_used_; }
    uint64_t runtime_malloc_count() const { return runtime_mallocs_; }

private:
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t peak_used_ = 0;
    uint64_t runtime_mallocs_ = 0;
};

// =============================================================================
// 3. PinnedWeightSwapper — Pinned Host Mirror for OASP Fast Evict / Restore
// =============================================================================
class PinnedWeightSwapper {
public:
    struct Entry {
        void** dev_slot = nullptr;
        void* host_pinned = nullptr;
        size_t bytes = 0;
    };

    ~PinnedWeightSwapper() { release(); }

    void register_slab(void** dev_slot, size_t bytes, cudaStream_t stream = 0) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, bytes, cudaHostAllocPortable) == cudaSuccess) {
            H3_CUDA_CHECK(cudaMemcpyAsync(hp, *dev_slot, bytes, cudaMemcpyDeviceToHost, stream));
            entries_.push_back({dev_slot, hp, bytes});
            total_bytes_ += bytes;
        }
    }

    double evict_to_host() {
        if (evicted_) return 0.0;
        auto t0 = Clock::now();
        for (auto& e : entries_) {
            if (e.dev_slot && *e.dev_slot) {
                cudaFree(*e.dev_slot);
                *e.dev_slot = nullptr;
            }
        }
        evicted_ = true;
        return elapsed_ms(t0);
    }

    double restore_to_device(cudaStream_t stream = 0) {
        if (!evicted_) return 0.0;
        auto t0 = Clock::now();
        for (auto& e : entries_) {
            if (e.dev_slot && !*e.dev_slot && e.host_pinned) {
                H3_CUDA_CHECK(cudaMalloc(e.dev_slot, e.bytes));
                H3_CUDA_CHECK(cudaMemcpyAsync(*e.dev_slot, e.host_pinned, e.bytes, cudaMemcpyHostToDevice, stream));
            }
        }
        H3_CUDA_CHECK(cudaStreamSynchronize(stream));
        evicted_ = false;
        return elapsed_ms(t0);
    }

    bool is_evicted() const { return evicted_; }
    size_t total_pinned_bytes() const { return total_bytes_; }

    void release() {
        for (auto& e : entries_) {
            if (e.host_pinned) cudaFreeHost(e.host_pinned);
        }
        entries_.clear();
        total_bytes_ = 0;
        evicted_ = false;
    }

private:
    std::vector<Entry> entries_;
    size_t total_bytes_ = 0;
    bool evicted_ = false;
};

// =============================================================================
// 4. Exact MiniMax-H3 Geometry, 3D Split-Half RoPE & Rectified-Flow Scheduler
// =============================================================================
static constexpr int kH3Fps = 24;
static constexpr int kH3FramesPerChunk = 17;
static constexpr int kH3LatentsPerChunk = 5;
static constexpr int kH3AudioLatentsPerSec = 40;
static constexpr int kH3AudioChannels = 2;
static constexpr int kTagVideo = 0;
static constexpr int kTagText  = 1;
static constexpr int kTagAudio = 2;
static constexpr int kModalityNum = 3;

inline int align_num_frames(int num_frames) {
    if (num_frames < 5) num_frames = 5;
    while (num_frames % kH3FramesPerChunk != kH3LatentsPerChunk) ++num_frames;
    return num_frames;
}

inline int video_latent_num_frames(int num_frames) {
    return (num_frames - kH3LatentsPerChunk) / kH3FramesPerChunk * kH3LatentsPerChunk + 2;
}

inline int audio_latent_num_frames(int num_frames) {
    return static_cast<int>(std::llround(static_cast<double>(num_frames) / kH3Fps * kH3AudioLatentsPerSec));
}

struct PackedSequenceLayout {
    int seq_len = 0;
    int seq_pad = 0;
    int num_text = 0;
    int num_cond_video = 0;
    int num_cond_audio = 0;
    int num_target_audio = 0;
    int num_target_video = 0;

    int cond_video_start = 0;
    int audio_start = 0;
    int video_start = 0;

    int rows_per_frame = 0;
    int num_latent_frames = 0;
    int latent_h = 0;
    int latent_w = 0;
    int num_audio_latents = 0;

    std::vector<float> position_ids; // [seq_len * 3]
    std::vector<int32_t> token_tags; // [seq_len]

    static PackedSequenceLayout build(
        int num_text_tokens,
        int lf, int lh, int lw, int la,
        int cond_vid_rows = 0,
        int cond_vid_lh = 0,
        int cond_vid_lw = 0,
        int cond_aud_rows = 0,
        int ph = 2, int pw = 2)
    {
        PackedSequenceLayout p;
        p.num_text = num_text_tokens;
        p.num_latent_frames = lf;
        p.latent_h = lh;
        p.latent_w = lw;
        p.num_audio_latents = la;
        p.rows_per_frame = (lh / ph) * (lw / pw);

        p.num_cond_video = cond_vid_rows;
        p.num_cond_audio = cond_aud_rows;
        p.num_target_audio = la * kH3AudioChannels;
        p.num_target_video = lf * p.rows_per_frame;

        p.cond_video_start = p.num_text;
        p.audio_start = p.cond_video_start + p.num_cond_video;
        p.video_start = p.audio_start + p.num_cond_audio + p.num_target_audio;
        p.seq_len = p.video_start + p.num_target_video;
        p.seq_pad = ((p.seq_len + 63) / 64) * 64;

        std::vector<double> pos(static_cast<size_t>(p.seq_len) * 3, 0.0);
        for (int i = 0; i < p.num_text; ++i) {
            pos[static_cast<size_t>(i) * 3 + 0] = static_cast<double>(i);
        }

        auto spatial_grid = [](int dim, int patch, double sqrt_area) {
            int n = std::max(1, dim / patch);
            double ratio = static_cast<double>(dim) / sqrt_area;
            double left = (1.0 - ratio) / 2.0;
            double step = ratio / static_cast<double>(n);
            std::vector<double> g(n);
            for (int i = 0; i < n; ++i) g[i] = (left + i * step) * 32.0;
            return g;
        };

        double t_cursor = static_cast<double>(p.num_text);

        // Optional Ref2VA / FL2VA conditioning video rows
        if (p.num_cond_video > 0) {
            int clh = (cond_vid_lh > 0) ? cond_vid_lh : lh;
            int clw = (cond_vid_lw > 0) ? cond_vid_lw : lw;
            int crpf = std::max(1, (clh / ph) * (clw / pw));
            int clf = std::max(1, p.num_cond_video / crpf);
            double c_sqrt = std::sqrt(static_cast<double>(clh * clw));
            auto chg = spatial_grid(clh, ph, c_sqrt);
            auto cwg = spatial_grid(clw, pw, c_sqrt);
            static constexpr double kFpl[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
            double acc = 0.0;
            int written = 0;
            for (int f = 0; f < clf && written < p.num_cond_video; ++f) {
                double tv = t_cursor + acc;
                for (double hv : chg) {
                    for (double wv : cwg) {
                        if (written >= p.num_cond_video) break;
                        size_t o = static_cast<size_t>(p.cond_video_start + written) * 3;
                        pos[o + 0] = tv;
                        pos[o + 1] = hv;
                        pos[o + 2] = wv;
                        ++written;
                    }
                }
                acc += (5.0 / 3.0) * kFpl[f % 5];
            }
            t_cursor += acc + 4.0;
        }

        const double sqrt_area = std::sqrt(static_cast<double>(lh * lw));
        auto hg = spatial_grid(lh, ph, sqrt_area);
        auto wg = spatial_grid(lw, pw, sqrt_area);
        const double w_left = wg.front(), w_right = wg.back();

        // Optional Ref2VA conditioning audio rows (stereo channel-major)
        if (p.num_cond_audio > 0) {
            int cla = p.num_cond_audio / kH3AudioChannels;
            for (int ch = 0; ch < kH3AudioChannels; ++ch) {
                double wv = (ch == 0) ? w_left : w_right;
                for (int a = 0; a < cla; ++a) {
                    int row = p.audio_start + ch * cla + a;
                    pos[static_cast<size_t>(row) * 3 + 0] = t_cursor + static_cast<double>(a);
                    pos[static_cast<size_t>(row) * 3 + 1] = 0.0;
                    pos[static_cast<size_t>(row) * 3 + 2] = wv;
                }
            }
            t_cursor += static_cast<double>(cla) + 4.0;
        }

        // Target generated audio rows
        const int target_aud_start = p.audio_start + p.num_cond_audio;
        for (int ch = 0; ch < kH3AudioChannels; ++ch) {
            double wv = (ch == 0) ? w_left : w_right;
            for (int a = 0; a < la; ++a) {
                int row = target_aud_start + ch * la + a;
                pos[static_cast<size_t>(row) * 3 + 0] = t_cursor + static_cast<double>(a);
                pos[static_cast<size_t>(row) * 3 + 1] = 0.0;
                pos[static_cast<size_t>(row) * 3 + 2] = wv;
            }
        }

        // Target generated video rows
        static constexpr double kFpl[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
        double acc = 0.0;
        for (int f = 0; f < lf; ++f) {
            double tv = t_cursor + acc;
            int lo = p.video_start + f * p.rows_per_frame;
            int r = 0;
            for (double hv : hg) {
                for (double wv : wg) {
                    size_t o = static_cast<size_t>(lo + r) * 3;
                    pos[o + 0] = tv;
                    pos[o + 1] = hv;
                    pos[o + 2] = wv;
                    ++r;
                }
            }
            if (f + 1 < lf) acc += (5.0 / 3.0) * kFpl[f % 5];
        }

        p.position_ids.resize(pos.size());
        for (size_t i = 0; i < pos.size(); ++i) p.position_ids[i] = static_cast<float>(pos[i]);

        p.token_tags.assign(p.seq_len, kTagVideo);
        for (int i = 0; i < p.num_text; ++i) p.token_tags[i] = kTagText;
        for (int i = p.audio_start; i < p.video_start; ++i) p.token_tags[i] = kTagAudio;
        return p;
    }

    // Build [seq_pad, 96] split-half cos/sin tables matching MiniMaxH3RotaryPosEmbed
    void build_rope_cos_sin(std::vector<float>& cos_out, std::vector<float>& sin_out,
                            int rope_freq_dim = 16, double theta = 10000.0) const {
        const int half_rot = 3 * rope_freq_dim; // 48
        const int rot_dim  = 2 * half_rot;      // 96
        cos_out.assign(static_cast<size_t>(seq_pad) * rot_dim, 1.0f);
        sin_out.assign(static_cast<size_t>(seq_pad) * rot_dim, 0.0f);
        std::vector<float> inv_f(rope_freq_dim);
        for (int i = 0; i < rope_freq_dim; ++i) {
            inv_f[i] = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(2 * i) / (2 * rope_freq_dim)));
        }
        for (int s = 0; s < seq_len; ++s) {
            float* cp = &cos_out[static_cast<size_t>(s) * rot_dim];
            float* sp = &sin_out[static_cast<size_t>(s) * rot_dim];
            for (int axis = 0; axis < 3; ++axis) {
                float pv = position_ids[static_cast<size_t>(s) * 3 + axis];
                for (int i = 0; i < rope_freq_dim; ++i) {
                    float a = pv * inv_f[i];
                    float c = std::cos(a), sn = std::sin(a);
                    int k = axis * rope_freq_dim + i;
                    cp[k] = c; cp[k + half_rot] = c;
                    sp[k] = sn; sp[k + half_rot] = sn;
                }
            }
        }
    }
};

// Exact diffusers MiniMaxH3Scheduler (linspace(1, 0, N) -> shift -> unique_consecutive -> t = 1 - sigmas[:-1])
struct MiniMaxH3EulerSchedule {
    float shift = 12.0f;
    std::vector<float> sigmas;
    std::vector<float> timesteps;

    static MiniMaxH3EulerSchedule build(float shift_val, int num_inference_steps) {
        MiniMaxH3EulerSchedule sc;
        sc.shift = shift_val;
        const int n = std::max(2, num_inference_steps);
        std::vector<float> raw_sigmas;
        raw_sigmas.reserve(n);
        for (int i = 0; i < n; ++i) {
            float base = 1.0f - static_cast<float>(i) / static_cast<float>(n - 1);
            float s = (shift_val * base) / (1.0f + (shift_val - 1.0f) * base);
            if (raw_sigmas.empty() || s != raw_sigmas.back()) {
                raw_sigmas.push_back(s);
            }
        }
        sc.sigmas = std::move(raw_sigmas);
        sc.timesteps.resize(sc.sigmas.size() - 1);
        for (size_t i = 0; i + 1 < sc.sigmas.size(); ++i) {
            sc.timesteps[i] = 1.0f - sc.sigmas[i];
        }
        return sc;
    }

    int num_evals() const { return static_cast<int>(timesteps.size()); }
};

} // namespace ominix::h3
