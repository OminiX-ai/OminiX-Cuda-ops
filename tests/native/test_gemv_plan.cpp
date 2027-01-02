#include "ominix/fp8_gemv.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {
unsigned checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); std::exit(1); \
} } while (false)

ominix_gemv_desc descriptor() {
    ominix_gemv_desc d{};
    d.abi_version = OMINIX_GEMV_ABI_VERSION;
    d.struct_size = sizeof(d);
    d.device_ordinal = 2;
    d.m = 3; d.n = 64; d.k = 128; d.groups = 2;
    d.input_row_stride = 272; d.output_row_stride = 144;
    d.mt = 1; d.rt = 2; d.kw = 8; d.grid_k = 2; d.load_bytes = 8;
    return d;
}

ominix_gemv_plan make(const ominix_gemv_desc& d) {
    ominix_gemv_plan p{};
    ominix_gemv_error e{};
    CHECK(ominix_gemv_make_plan(&d, &p, sizeof(p), &e) == OMINIX_GEMV_OK);
    CHECK(e.status == OMINIX_GEMV_OK && e.cuda_status == 0 && e.buffer_index == -1);
    CHECK(ominix_gemv_validate_plan(&p, nullptr) == OMINIX_GEMV_OK);
    return p;
}

void rejected(const ominix_gemv_desc& d, int32_t expected) {
    ominix_gemv_plan p;
    std::memset(&p, 0xA5, sizeof(p));
    const auto before = p;
    ominix_gemv_error e{99, 99, 99, 99};
    CHECK(ominix_gemv_make_plan(&d, &p, sizeof(p), &e) == expected);
    CHECK(e.status == expected && e.cuda_status == 0 && e.reserved == 0);
    CHECK(std::memcmp(&p, &before, sizeof(p)) == 0);
}

struct Fixture {
    ominix_gemv_plan p;
    ominix_gemv_bindings b{};
    std::array<std::vector<unsigned char>, OMINIX_GEMV_BUFFER_COUNT> storage;
    explicit Fixture(ominix_gemv_desc d = descriptor()) : p(make(d)) {
        b.abi_version = OMINIX_GEMV_ABI_VERSION;
        b.struct_size = sizeof(b);
        for (uint32_t i = 0; i < OMINIX_GEMV_BUFFER_COUNT; ++i) {
            if (!p.required_bytes[i]) continue;
            storage[i].resize(p.required_bytes[i] + 256, 0xAB);
            const uintptr_t base = reinterpret_cast<uintptr_t>(storage[i].data());
            const auto aligned = (base + 255) & ~uintptr_t(255);
            b.buffers[i] = {reinterpret_cast<void*>(aligned), p.required_bytes[i], d.device_ordinal, 0};
        }
        CHECK(ominix_gemv_validate_bindings(&p, &b, nullptr) == OMINIX_GEMV_OK);
    }
};

void exact_extents() {
    const auto p = make(descriptor());
    CHECK(p.output_columns_per_group == 64 && p.grid_n == 2 && p.shared_bytes == 7168);
    const std::array<uint64_t, 7> expected{1600, 16384, 64, 832, 3072, 16, 0};
    for (unsigned i = 0; i < expected.size(); ++i) CHECK(p.required_bytes[i] == expected[i]);
    auto d = descriptor();
    d.activation = OMINIX_GEMV_SWIGLU;
    d.swiglu_limit = 7.0f;
    d.output_row_stride = 72;
    const auto swiglu = make(d);
    CHECK(swiglu.output_columns_per_group == 32 && swiglu.grid_n == 2);
    CHECK(swiglu.required_bytes[OMINIX_GEMV_OUTPUT] == 416);
    CHECK(swiglu.required_bytes[OMINIX_GEMV_PARTIALS] == 3072);
    d.input_type = OMINIX_GEMV_FP8_INPUT;
    const auto f8 = make(d);
    CHECK(f8.required_bytes[OMINIX_GEMV_X] == 800);
    CHECK(f8.required_bytes[OMINIX_GEMV_INPUT_SCALE] == 96);
    CHECK(f8.alignment[OMINIX_GEMV_X] == 8);
    d.grid_k = 1;
    const auto direct = make(d);
    CHECK(direct.required_bytes[OMINIX_GEMV_PARTIALS] == 0);
    CHECK(direct.required_bytes[OMINIX_GEMV_COUNTERS] == 0);
    CHECK(direct.alignment[OMINIX_GEMV_COUNTERS] == 0);
    // Minimal spans include gaps between rows, but not trailing row padding.
    d.m = 1; d.input_row_stride = 1024; d.output_row_stride = 1024;
    const auto single = make(d);
    CHECK(single.required_bytes[OMINIX_GEMV_X] == 256);
    CHECK(single.required_bytes[OMINIX_GEMV_OUTPUT] == 128);
}

void dimensions_and_variants() {
    auto d = descriptor();
    d.m = 0; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.m = 65; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.n = 0; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.k = 0; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.n = 63; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.k = 127; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.groups = 0; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.groups = 65536; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.n = UINT64_MAX; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.k = UINT64_MAX; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.input_row_stride = 255; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.input_row_stride = 257; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.output_row_stride = 127; rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.activation = OMINIX_GEMV_SWIGLU; d.n = 48;
    rejected(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.mt = 0; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.mt = 3; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.m = 9; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.rt = 3; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.kw = 3; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.grid_k = 0; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.grid_k = 65536; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.load_bytes = 4; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.scale_mode = OMINIX_GEMV_FOLDED_SCALES;
    d.load_bytes = 16; d.k = 96; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.rt = 1; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.input_type = OMINIX_GEMV_FP8_INPUT;
    d.scale_mode = OMINIX_GEMV_FOLDED_SCALES; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.input_type = OMINIX_GEMV_FP8_INPUT; d.rt = 4;
    rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.scale_mode = OMINIX_GEMV_FOLDED_SCALES;
    d.rt = 1; d.activation = OMINIX_GEMV_SWIGLU; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.scale_mode = OMINIX_GEMV_FOLDED_SCALES; d.rt = 4; d.mt = 4;
    rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.scale_mode = OMINIX_GEMV_FOLDED_SCALES; d.load_bytes = 32; d.mt = 4;
    rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.scale_mode = OMINIX_GEMV_FOLDED_SCALES; d.load_bytes = 16; d.mt = 6;
    rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.mt = 8; d.m = 64;
    rejected(d, OMINIX_GEMV_INVALID_CONFIG); // opt-in shared memory unsupported
    d.kw = 4; rejected(d, OMINIX_GEMV_INVALID_CONFIG); // 48 KiB plus static counter
    d.kw = 2; CHECK(make(d).shared_bytes == 32768);
    d = descriptor(); d.m = 48; d.mt = 6; CHECK(make(d).shared_bytes == 43008);
    d = descriptor(); d.scale_mode = OMINIX_GEMV_FOLDED_SCALES;
    d.rt = 4; d.mt = 2; CHECK(make(d).shared_bytes == 28672);
    d = descriptor(); d.scale_mode = OMINIX_GEMV_FOLDED_SCALES;
    d.load_bytes = 32; CHECK(make(d).alignment[OMINIX_GEMV_WEIGHT] == 32);
    d = descriptor(); d.pdl = 2; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.activation = 2; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.input_type = 2; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.scale_mode = 2; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d = descriptor(); d.swiglu_limit = 1; rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d.activation = OMINIX_GEMV_SWIGLU;
    d.swiglu_limit = std::numeric_limits<float>::infinity(); rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d.swiglu_limit = std::numeric_limits<float>::quiet_NaN(); rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d.swiglu_limit = -1.0f; CHECK(make(d).desc.swiglu_limit == -1.0f);
    // Padded gate rows must not write the independently synchronized up half
    // of split-K partials. A larger extent cannot repair this aliasing.
    d = descriptor(); d.m = 1; d.n = 96; d.groups = 1;
    d.input_row_stride = 128; d.output_row_stride = 48;
    d.activation = OMINIX_GEMV_SWIGLU; d.kw = 4;
    rejected(d, OMINIX_GEMV_INVALID_CONFIG);
    d.grid_k = 1; CHECK(make(d).grid_n == 2); // no partial writes
    d.grid_k = 2; d.kw = 8; CHECK(make(d).grid_n == 3); // exact 16-column blocks
    d.kw = 4; d.n = 128; d.output_row_stride = 64;
    CHECK(make(d).grid_n == 2); // exact 32-column blocks
}

void overflows_and_abi() {
    auto d = descriptor();
    d.input_row_stride = UINT64_MAX - 7; rejected(d, OMINIX_GEMV_OVERFLOW);
    d = descriptor(); d.output_row_stride = UINT64_MAX; rejected(d, OMINIX_GEMV_OVERFLOW);
    d = descriptor(); d.input_row_stride = static_cast<uint64_t>(INT64_MAX) & ~uint64_t(7);
    rejected(d, OMINIX_GEMV_OVERFLOW);
    d = descriptor(); d.n = 2147483632u; d.output_row_stride = d.groups * d.n;
    rejected(d, OMINIX_GEMV_OVERFLOW); // padded kernel row indices
    d = descriptor(); d.n = 2147483520u; d.k = 2147483616u; d.groups = 65535;
    d.input_row_stride = d.groups * d.k; d.output_row_stride = d.groups * d.n;
    rejected(d, OMINIX_GEMV_OVERFLOW); // weights product
    d = descriptor(); d.m = 64; d.mt = 8; d.kw = 1; d.groups = 65535;
    d.n = 2147483520u; d.grid_k = 65535;
    d.input_row_stride = d.groups * d.k; d.output_row_stride = d.groups * d.n;
    rejected(d, OMINIX_GEMV_OVERFLOW); // split-K partials product
    d = descriptor(); d.abi_version = 0; rejected(d, OMINIX_GEMV_ABI_MISMATCH);
    d = descriptor(); --d.struct_size; rejected(d, OMINIX_GEMV_ABI_MISMATCH);
    d = descriptor(); d.reserved0 = 1; rejected(d, OMINIX_GEMV_INVALID_ARGUMENT);
    d = descriptor(); d.reserved[1] = 1; rejected(d, OMINIX_GEMV_INVALID_ARGUMENT);
    d = descriptor(); d.device_ordinal = -1; rejected(d, OMINIX_GEMV_INVALID_ARGUMENT);
    d = descriptor(); auto p = make(d); const auto before = p;
    CHECK(ominix_gemv_make_plan(&d, &p, sizeof(p) - 1, nullptr) == OMINIX_GEMV_ABI_MISMATCH);
    CHECK(std::memcmp(&p, &before, sizeof(p)) == 0);
    CHECK(ominix_gemv_make_plan(nullptr, &p, sizeof(p), nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    CHECK(ominix_gemv_make_plan(&d, nullptr, sizeof(p), nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    CHECK(ominix_gemv_validate_plan(nullptr, nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    p.struct_size = 0; CHECK(ominix_gemv_validate_plan(&p, nullptr) == OMINIX_GEMV_ABI_MISMATCH);
    p = before; ++p.grid_n; CHECK(ominix_gemv_validate_plan(&p, nullptr) == OMINIX_GEMV_INVALID_PLAN);
    p = before; ++p.output_columns_per_group;
    CHECK(ominix_gemv_validate_plan(&p, nullptr) == OMINIX_GEMV_INVALID_PLAN);
    p = before; ++p.shared_bytes;
    CHECK(ominix_gemv_validate_plan(&p, nullptr) == OMINIX_GEMV_INVALID_PLAN);
    for (uint32_t i = 0; i < OMINIX_GEMV_BUFFER_COUNT; ++i) {
        p = before; ++p.required_bytes[i];
        CHECK(ominix_gemv_validate_plan(&p, nullptr) == OMINIX_GEMV_INVALID_PLAN);
        p = before; ++p.alignment[i];
        CHECK(ominix_gemv_validate_plan(&p, nullptr) == OMINIX_GEMV_INVALID_PLAN);
    }
}

void binding_rejections() {
    auto d = descriptor(); d.input_type = OMINIX_GEMV_FP8_INPUT;
    Fixture f(d);
    const auto original = f.b;
    ominix_gemv_error e{};
    for (uint32_t i = 0; i < OMINIX_GEMV_BUFFER_COUNT; ++i) {
        auto b = original;
        --b.buffers[i].bytes;
        CHECK(ominix_gemv_validate_bindings(&f.p, &b, &e) == OMINIX_GEMV_BUFFER_TOO_SMALL);
        CHECK(e.buffer_index == static_cast<int32_t>(i));
        b = original; b.buffers[i].data = nullptr;
        CHECK(ominix_gemv_validate_bindings(&f.p, &b, &e) == OMINIX_GEMV_INVALID_ARGUMENT);
        b = original; ++b.buffers[i].device_ordinal;
        CHECK(ominix_gemv_validate_bindings(&f.p, &b, &e) == OMINIX_GEMV_DEVICE_MISMATCH);
        b = original; b.buffers[i].reserved = 1;
        CHECK(ominix_gemv_validate_bindings(&f.p, &b, &e) == OMINIX_GEMV_INVALID_ARGUMENT);
        b = original;
        b.buffers[i].data = static_cast<unsigned char*>(b.buffers[i].data) + 1;
        CHECK(ominix_gemv_validate_bindings(&f.p, &b, &e) == OMINIX_GEMV_ALIGNMENT);
        b = original;
        b.buffers[i].data = reinterpret_cast<void*>(UINTPTR_MAX & ~uintptr_t(255));
        b.buffers[i].bytes = 1024 + f.p.required_bytes[i];
        CHECK(ominix_gemv_validate_bindings(&f.p, &b, &e) == OMINIX_GEMV_OVERFLOW);
    }
    // Every pair is disjoint, including read/read aliases. Views may share an
    // allocation only when their declared byte intervals do not overlap.
    for (uint32_t i = 0; i < OMINIX_GEMV_BUFFER_COUNT; ++i) {
        for (uint32_t j = i + 1; j < OMINIX_GEMV_BUFFER_COUNT; ++j) {
            auto b = original; b.buffers[j].data = b.buffers[i].data;
            CHECK(ominix_gemv_validate_bindings(&f.p, &b, nullptr) == OMINIX_GEMV_ALIAS);
        }
    }
    auto b = original; b.abi_version = 99;
    CHECK(ominix_gemv_validate_bindings(&f.p, &b, nullptr) == OMINIX_GEMV_ABI_MISMATCH);
    b = original; --b.struct_size;
    CHECK(ominix_gemv_validate_bindings(&f.p, &b, nullptr) == OMINIX_GEMV_ABI_MISMATCH);
    CHECK(ominix_gemv_validate_bindings(&f.p, nullptr, nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    CHECK(std::memcmp(&f.b, &original, sizeof(original)) == 0);
    // Validation must not touch any borrowed storage, on success or failure.
    for (const auto& storage : f.storage) for (auto byte : storage) CHECK(byte == 0xAB);

    d = descriptor(); d.grid_k = 1;
    Fixture direct(d);
    for (auto i : {OMINIX_GEMV_PARTIALS, OMINIX_GEMV_COUNTERS, OMINIX_GEMV_INPUT_SCALE}) {
        b = direct.b; b.buffers[i].bytes = 4;
        CHECK(ominix_gemv_validate_bindings(&direct.p, &b, nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
        b = direct.b; b.buffers[i].data = direct.b.buffers[0].data;
        CHECK(ominix_gemv_validate_bindings(&direct.p, &b, nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    }
}

void contiguous_arena_and_catalog() {
    Fixture f;
    std::vector<unsigned char> arena(65536);
    uintptr_t cursor = (reinterpret_cast<uintptr_t>(arena.data()) + 255) & ~uintptr_t(255);
    auto b = f.b;
    for (uint32_t i = 0; i < OMINIX_GEMV_BUFFER_COUNT; ++i) {
        if (!f.p.required_bytes[i]) continue;
        cursor = (cursor + 255) & ~uintptr_t(255);
        b.buffers[i].data = reinterpret_cast<void*>(cursor);
        cursor += b.buffers[i].bytes;
    }
    CHECK(ominix_gemv_validate_bindings(&f.p, &b, nullptr) == OMINIX_GEMV_OK);
    // Small exhaustive catalog checks the actual planner rather than a source
    // pattern or a fake native implementation.
    for (uint64_t m = 1; m <= 64; ++m) {
        for (uint64_t n : {16u, 32u, 48u, 64u, 128u}) {
            for (uint64_t groups : {1u, 3u}) {
                auto d = descriptor();
                d.m = m; d.n = n; d.groups = groups; d.kw = 1;
                d.mt = m <= 8 ? 1 : m <= 16 ? 2 : m <= 32 ? 4 : m <= 48 ? 6 : 8;
                d.input_row_stride = groups * d.k + 8;
                d.output_row_stride = groups * d.n + 3;
                const auto p = make(d);
                CHECK(p.required_bytes[OMINIX_GEMV_X] == ((m - 1) * d.input_row_stride + groups * d.k) * 2);
                CHECK(p.required_bytes[OMINIX_GEMV_WEIGHT] == groups * n * d.k);
                CHECK(p.required_bytes[OMINIX_GEMV_WEIGHT_SCALE] == groups * ((n + 31) / 32) * (d.k / 32) * 4);
                CHECK(p.required_bytes[OMINIX_GEMV_OUTPUT] == ((m - 1) * d.output_row_stride + groups * n) * 2);
                CHECK(p.required_bytes[OMINIX_GEMV_PARTIALS] == d.grid_k * groups * m * n * 4);
                CHECK(p.required_bytes[OMINIX_GEMV_COUNTERS] == groups * p.grid_n * 4);
            }
        }
    }
}
} // namespace

int main() {
    exact_extents();
    dimensions_and_variants();
    overflows_and_abi();
    binding_rejections();
    contiguous_arena_and_catalog();
    std::printf("GEMV host contract: %u checks passed; no CUDA execution\n", checks);
}
