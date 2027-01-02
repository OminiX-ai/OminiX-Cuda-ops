#include "ominix/fp8_gemv.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
unsigned checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); std::exit(1); \
} } while (false)

ominix_gemv_quant_desc descriptor() {
    ominix_gemv_quant_desc d{};
    d.abi_version = OMINIX_GEMV_ABI_VERSION; d.struct_size = sizeof(d);
    d.device_ordinal = 0; d.m = 3; d.k = 256;
    d.input_row_stride = 272; d.output_row_stride = 264;
    return d;
}

ominix_gemv_quant_plan make(const ominix_gemv_quant_desc& d) {
    ominix_gemv_quant_plan p{};
    CHECK(ominix_gemv_make_quant_plan(&d, &p, sizeof(p), nullptr) == OMINIX_GEMV_OK);
    CHECK(ominix_gemv_validate_quant_plan(&p, nullptr) == OMINIX_GEMV_OK);
    return p;
}

void reject(const ominix_gemv_quant_desc& d, int32_t expected) {
    ominix_gemv_quant_plan p;
    std::memset(&p, 0xA5, sizeof(p));
    const auto before = p;
    ominix_gemv_error e{};
    CHECK(ominix_gemv_make_quant_plan(&d, &p, sizeof(p), &e) == expected);
    CHECK(e.status == expected && e.cuda_status == 0);
    CHECK(std::memcmp(&p, &before, sizeof(p)) == 0);
}
}

int main() {
    auto d = descriptor(); const auto p = make(d);
    CHECK(p.required_bytes[OMINIX_GEMV_X] == 1600);
    CHECK(p.required_bytes[OMINIX_GEMV_OUTPUT] == 784);
    CHECK(p.required_bytes[OMINIX_GEMV_INPUT_SCALE] == 96);
    CHECK(p.grid_x == 1);
    for (auto i : {OMINIX_GEMV_WEIGHT, OMINIX_GEMV_WEIGHT_SCALE, OMINIX_GEMV_PARTIALS, OMINIX_GEMV_COUNTERS})
        CHECK(p.required_bytes[i] == 0 && p.alignment[i] == 0);
    d.m = 0; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.k = 0; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.k = 255; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.m = UINT64_MAX; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.k = UINT64_MAX; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.input_row_stride = 255; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.output_row_stride = 255; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.input_row_stride = 257; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.output_row_stride = 257; reject(d, OMINIX_GEMV_INVALID_SHAPE);
    d = descriptor(); d.input_row_stride = UINT64_MAX - 7; reject(d, OMINIX_GEMV_OVERFLOW);
    d = descriptor(); d.output_row_stride = UINT64_MAX - 7; reject(d, OMINIX_GEMV_OVERFLOW);
    d = descriptor(); d.input_row_stride = static_cast<uint64_t>(INT64_MAX) & ~uint64_t(7);
    reject(d, OMINIX_GEMV_OVERFLOW);
    d = descriptor(); d.m = INT32_MAX; d.k = 2147483616;
    d.input_row_stride = d.k; d.output_row_stride = d.k;
    reject(d, OMINIX_GEMV_INVALID_SHAPE); // CUDA grid.x limit
    d = descriptor(); d.abi_version = 2; reject(d, OMINIX_GEMV_ABI_MISMATCH);
    d = descriptor(); --d.struct_size; reject(d, OMINIX_GEMV_ABI_MISMATCH);
    d = descriptor(); d.reserved[0] = 1; reject(d, OMINIX_GEMV_INVALID_ARGUMENT);
    d = descriptor(); d.device_ordinal = -1; reject(d, OMINIX_GEMV_INVALID_ARGUMENT);
    d = descriptor(); d.pdl = 2; reject(d, OMINIX_GEMV_INVALID_CONFIG);
    auto bad = p; ++bad.grid_x;
    CHECK(ominix_gemv_validate_quant_plan(&bad, nullptr) == OMINIX_GEMV_INVALID_PLAN);
    for (unsigned i = 0; i < 7; ++i) {
        bad = p; ++bad.required_bytes[i];
        CHECK(ominix_gemv_validate_quant_plan(&bad, nullptr) == OMINIX_GEMV_INVALID_PLAN);
        bad = p; ++bad.alignment[i];
        CHECK(ominix_gemv_validate_quant_plan(&bad, nullptr) == OMINIX_GEMV_INVALID_PLAN);
    }
    alignas(256) std::array<unsigned char, 8192> arena{};
    ominix_gemv_bindings b{};
    b.abi_version = OMINIX_GEMV_ABI_VERSION; b.struct_size = sizeof(b);
    b.buffers[OMINIX_GEMV_X] = {arena.data(), 1600, 0, 0};
    b.buffers[OMINIX_GEMV_OUTPUT] = {arena.data() + 2048, 784, 0, 0};
    b.buffers[OMINIX_GEMV_INPUT_SCALE] = {arena.data() + 4096, 96, 0, 0};
    CHECK(ominix_gemv_validate_quant_bindings(&p, &b, nullptr) == OMINIX_GEMV_OK);
    for (auto i : {OMINIX_GEMV_X, OMINIX_GEMV_OUTPUT, OMINIX_GEMV_INPUT_SCALE}) {
        auto test = b; --test.buffers[i].bytes;
        CHECK(ominix_gemv_validate_quant_bindings(&p, &test, nullptr) == OMINIX_GEMV_BUFFER_TOO_SMALL);
        test = b; ++test.buffers[i].device_ordinal;
        CHECK(ominix_gemv_validate_quant_bindings(&p, &test, nullptr) == OMINIX_GEMV_DEVICE_MISMATCH);
    }
    auto test = b; test.buffers[OMINIX_GEMV_OUTPUT].data = b.buffers[OMINIX_GEMV_X].data;
    CHECK(ominix_gemv_validate_quant_bindings(&p, &test, nullptr) == OMINIX_GEMV_ALIAS);
    test = b; test.buffers[OMINIX_GEMV_COUNTERS] = {arena.data() + 6144, 4, 0, 0};
    CHECK(ominix_gemv_validate_quant_bindings(&p, &test, nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    for (auto byte : arena) CHECK(byte == 0);
    for (uint64_t m : {1u, 2u, 3u, 8u, 64u, 65u, 257u}) {
        for (uint64_t k : {32u, 64u, 256u, 4096u}) {
            d = descriptor(); d.m = m; d.k = k;
            d.input_row_stride = k + 16; d.output_row_stride = k + 8;
            const auto q = make(d);
            CHECK(q.required_bytes[0] == ((m - 1) * (k + 16) + k) * 2);
            CHECK(q.required_bytes[3] == (m - 1) * (k + 8) + k);
            CHECK(q.required_bytes[6] == (k / 32) * m * 4);
            CHECK(q.grid_x == (m * (k / 8) + 255) / 256);
        }
    }
    CHECK(ominix_gemv_validate_quant_plan(nullptr, nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    CHECK(ominix_gemv_validate_quant_bindings(&p, nullptr, nullptr) == OMINIX_GEMV_INVALID_ARGUMENT);
    std::printf("Activation quantization host contract: %u checks passed; no CUDA execution\n", checks);
}
