#pragma once
// Pure C++17 Zero-Copy mmap .safetensors Loader + SM120 FP8(E4M3)/BF16 Swapper Slab Pool
// Adapted from OminiX-Ascend/qwen_image21/safetensors_loader.h for Blackwell SM120 CUDA.

#include "third_party/nlohmann/json.hpp"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace ominix::img21 {

inline float bf16_word_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_word(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

inline float fp16_word_to_f32(uint16_t h) {
    __half hv;
    std::memcpy(&hv, &h, sizeof(h));
    return __half2float(hv);
}

inline uint8_t host_f32_to_fp8_e4m3(float x) {
    if (std::isnan(x)) return 0x7Fu;
    uint8_t sign = (std::signbit(x)) ? 0x80u : 0x00u;
    float ax = std::min(std::fabs(x), 448.0f);
    if (ax == 0.0f) return sign;
    if (ax < (1.0f / 64.0f)) {
        int mant = std::min(7, static_cast<int>(std::lrintf(ax * 512.0f)));
        return sign | static_cast<uint8_t>(mant);
    }
    uint32_t bits;
    std::memcpy(&bits, &ax, sizeof(bits));
    int f_exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t f_mant = bits & 0x7FFFFFu;
    int e = f_exp + 7;
    int m = static_cast<int>((f_mant + (1u << 19)) >> 20);
    if (m == 8) { m = 0; e += 1; }
    if (e > 15 || (e == 15 && m >= 7)) {
        return sign | static_cast<uint8_t>((15 << 3) | 6);
    }
    if (e <= 0) {
        int mant = std::min(7, static_cast<int>(std::lrintf(ax * 512.0f)));
        return sign | static_cast<uint8_t>(mant);
    }
    return sign | static_cast<uint8_t>((e << 3) | m);
}

struct TensorMeta {
    int shard_idx = -1;
    std::string dtype; // "F32", "BF16", "F16"
    std::vector<int64_t> shape;
    size_t data_offset = 0;
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class SafetensorsMmapDir {
public:
    ~SafetensorsMmapDir() { close(); }

    void close() {
        for (auto& s : shards_) {
            if (s.base && s.base != MAP_FAILED) munmap(s.base, s.size);
            if (s.fd >= 0) ::close(s.fd);
        }
        shards_.clear();
        tensors_.clear();
    }

    bool open_dir(const std::string& dir_or_file) {
        close();
        struct stat st{};
        if (stat(dir_or_file.c_str(), &st) != 0) {
            std::fprintf(stderr, "[safetensors] cannot stat: %s\n", dir_or_file.c_str());
            return false;
        }
        if (S_ISREG(st.st_mode)) {
            return add_file_(dir_or_file);
        }
        DIR* d = opendir(dir_or_file.c_str());
        if (!d) return false;
        std::vector<std::string> files;
        while (auto* ent = readdir(d)) {
            std::string n = ent->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                files.push_back(dir_or_file + "/" + n);
            }
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            std::fprintf(stderr, "[safetensors] no .safetensors in %s\n", dir_or_file.c_str());
            return false;
        }
        for (const auto& fp : files) {
            if (!add_file_(fp)) return false;
        }
        return true;
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorMeta* info(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    const uint8_t* raw_ptr(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) return nullptr;
        return static_cast<const uint8_t*>(shards_[it->second.shard_idx].base) + it->second.data_offset;
    }

    bool read_f32(const std::string& name, std::vector<float>& out, float add_bias = 0.0f, float mul_scale = 1.0f) const {
        const TensorMeta* ti = info(name);
        if (!ti) {
            std::fprintf(stderr, "[safetensors] missing tensor: %s\n", name.c_str());
            return false;
        }
        const int64_t n = ti->numel();
        out.resize(static_cast<size_t>(n));
        const uint8_t* p = raw_ptr(name);
        if (ti->dtype == "F32") {
            const float* src = reinterpret_cast<const float*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (int64_t i = 0; i < n; ++i) out[i] = (src[i] + add_bias) * mul_scale;
        } else if (ti->dtype == "BF16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (int64_t i = 0; i < n; ++i) out[i] = (bf16_word_to_f32(src[i]) + add_bias) * mul_scale;
        } else if (ti->dtype == "F16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (int64_t i = 0; i < n; ++i) out[i] = (fp16_word_to_f32(src[i]) + add_bias) * mul_scale;
        } else {
            std::fprintf(stderr, "[safetensors] unsupported dtype %s for %s\n", ti->dtype.c_str(), name.c_str());
            return false;
        }
        return true;
    }

    bool read_bf16(const std::string& name, std::vector<uint16_t>& out) const {
        const TensorMeta* ti = info(name);
        if (!ti) {
            std::fprintf(stderr, "[safetensors] missing tensor: %s\n", name.c_str());
            return false;
        }
        const int64_t n = ti->numel();
        out.resize(static_cast<size_t>(n));
        const uint8_t* p = raw_ptr(name);
        if (ti->dtype == "BF16") {
            std::memcpy(out.data(), p, static_cast<size_t>(n) * sizeof(uint16_t));
        } else if (ti->dtype == "F32") {
            const float* src = reinterpret_cast<const float*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (int64_t i = 0; i < n; ++i) out[i] = f32_to_bf16_word(src[i]);
        } else if (ti->dtype == "F16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(p);
            #pragma omp parallel for schedule(static) if (n >= 65536)
            for (int64_t i = 0; i < n; ++i) out[i] = f32_to_bf16_word(fp16_word_to_f32(src[i]));
        } else {
            return false;
        }
        return true;
    }

private:
    struct Shard {
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };
    std::vector<Shard> shards_;
    std::unordered_map<std::string, TensorMeta> tensors_;

    bool add_file_(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }
        void* base = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { ::close(fd); return false; }

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8 + hdr_len > static_cast<uint64_t>(st.st_size)) {
            munmap(base, static_cast<size_t>(st.st_size));
            ::close(fd);
            return false;
        }
        int sidx = static_cast<int>(shards_.size());
        shards_.push_back({fd, base, static_cast<size_t>(st.st_size)});

        auto j = nlohmann::json::parse(
            static_cast<const char*>(base) + 8,
            static_cast<const char*>(base) + 8 + hdr_len);
        const size_t data_base = 8 + static_cast<size_t>(hdr_len);
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            TensorMeta ti;
            ti.shard_idx = sidx;
            ti.dtype = it.value().at("dtype").get<std::string>();
            ti.shape = it.value().at("shape").get<std::vector<int64_t>>();
            auto offs = it.value().at("data_offsets").get<std::vector<size_t>>();
            ti.data_offset = data_base + offs[0];
            ti.nbytes = offs[1] - offs[0];
            tensors_[it.key()] = std::move(ti);
        }
        return true;
    }
};

// Contiguous GPU Weight Slab + Pinned-Host Swapper Mirror
// Allows O(1) swap_out() freeing 100% of static weight VRAM and PCIe-Gen5 async swap_in()!
class SwapperWeightSlab {
public:
    ~SwapperWeightSlab() { release(); }

    void release() {
        if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
        if (h_pinned_) { cudaFreeHost(h_pinned_); h_pinned_ = nullptr; }
        staging_.clear();
        bindings_.clear();
        total_bytes_ = 0;
        swapped_out_ = false;
    }

    // Stage bytes on host during model loading and bind target device pointer slot
    size_t stage_blob(const void* src, size_t nbytes, void** target_dev_ptr) {
        size_t aligned_off = (staging_.size() + 255ULL) & ~255ULL;
        staging_.resize(aligned_off + nbytes, 0);
        if (src && nbytes > 0) {
            std::memcpy(staging_.data() + aligned_off, src, nbytes);
        }
        bindings_.push_back({target_dev_ptr, aligned_off});
        return aligned_off;
    }

    bool commit_to_gpu(bool keep_pinned_mirror, cudaStream_t stream) {
        total_bytes_ = (staging_.size() + 4095ULL) & ~4095ULL;
        if (total_bytes_ == 0) return true;
        staging_.resize(total_bytes_, 0);

        if (cudaMalloc(&d_slab_, total_bytes_) != cudaSuccess) {
            std::fprintf(stderr, "[swapper] cudaMalloc(%zu) failed\n", total_bytes_);
            return false;
        }
        if (keep_pinned_mirror) {
            if (cudaHostAlloc(&h_pinned_, total_bytes_, cudaHostAllocPortable) == cudaSuccess) {
                std::memcpy(h_pinned_, staging_.data(), total_bytes_);
                cudaMemcpyAsync(d_slab_, h_pinned_, total_bytes_, cudaMemcpyHostToDevice, stream);
            } else {
                cudaMemcpyAsync(d_slab_, staging_.data(), total_bytes_, cudaMemcpyHostToDevice, stream);
            }
        } else {
            cudaMemcpyAsync(d_slab_, staging_.data(), total_bytes_, cudaMemcpyHostToDevice, stream);
        }
        cudaStreamSynchronize(stream);
        // Free pageable staging vector immediately (pinned mirror holds swapper copy if enabled)
        std::vector<uint8_t>().swap(staging_);
        apply_bindings_();
        swapped_out_ = false;
        return true;
    }

    bool swap_out(cudaStream_t stream) {
        if (swapped_out_ || !d_slab_) return true;
        if (!h_pinned_) {
            if (cudaHostAlloc(&h_pinned_, total_bytes_, cudaHostAllocPortable) != cudaSuccess) return false;
            cudaMemcpyAsync(h_pinned_, d_slab_, total_bytes_, cudaMemcpyDeviceToHost, stream);
        }
        cudaStreamSynchronize(stream);
        cudaFree(d_slab_);
        d_slab_ = nullptr;
        for (auto& b : bindings_) {
            if (b.ptr_slot) *b.ptr_slot = nullptr;
        }
        swapped_out_ = true;
        return true;
    }

    bool swap_in(cudaStream_t stream) {
        if (!swapped_out_) return true;
        if (!h_pinned_ || total_bytes_ == 0) return false;
        if (cudaMalloc(&d_slab_, total_bytes_) != cudaSuccess) return false;
        cudaMemcpyAsync(d_slab_, h_pinned_, total_bytes_, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        apply_bindings_();
        swapped_out_ = false;
        return true;
    }

    bool is_swapped_out() const { return swapped_out_; }
    size_t vram_bytes() const { return swapped_out_ ? 0 : total_bytes_; }
    size_t total_staged_bytes() const { return total_bytes_; }

private:
    struct Binding {
        void** ptr_slot;
        size_t offset;
    };
    void apply_bindings_() {
        uint8_t* base = static_cast<uint8_t*>(d_slab_);
        for (auto& b : bindings_) {
            if (b.ptr_slot) *b.ptr_slot = base + b.offset;
        }
    }

    std::vector<uint8_t> staging_;
    std::vector<Binding> bindings_;
    void* d_slab_ = nullptr;
    void* h_pinned_ = nullptr;
    size_t total_bytes_ = 0;
    bool swapped_out_ = false;
};

} // namespace ominix::img21
