#ifndef OMINIX_FP8_GEMV_H
#define OMINIX_FP8_GEMV_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C"{
#endif
#define OMINIX_GEMV_ABI_VERSION 1u
#define OMINIX_GEMV_BUFFER_COUNT 7u
typedef int32_t ominix_gemv_status;
#define OMINIX_GEMV_OK 0
#define OMINIX_GEMV_INVALID_ARGUMENT 1
#define OMINIX_GEMV_ABI_MISMATCH 2
#define OMINIX_GEMV_INVALID_SHAPE 3
#define OMINIX_GEMV_INVALID_CONFIG 4
#define OMINIX_GEMV_OVERFLOW 5
#define OMINIX_GEMV_INVALID_PLAN 6
#define OMINIX_GEMV_BUFFER_TOO_SMALL 7
#define OMINIX_GEMV_ALIGNMENT 8
#define OMINIX_GEMV_ALIAS 9
#define OMINIX_GEMV_DEVICE_MISMATCH 10
#define OMINIX_GEMV_CUDA_ERROR 11
#define OMINIX_GEMV_CAPTURE_FORBIDDEN 12
#define OMINIX_GEMV_UNSUPPORTED_DEVICE 13
#define OMINIX_GEMV_BF16_INPUT 0u
#define OMINIX_GEMV_FP8_INPUT 1u
#define OMINIX_GEMV_LINEAR 0u
#define OMINIX_GEMV_SWIGLU 1u
#define OMINIX_GEMV_FP32_SCALES 0u
#define OMINIX_GEMV_FOLDED_SCALES 1u
#define OMINIX_GEMV_X 0u
#define OMINIX_GEMV_WEIGHT 1u
#define OMINIX_GEMV_WEIGHT_SCALE 2u
#define OMINIX_GEMV_OUTPUT 3u
#define OMINIX_GEMV_PARTIALS 4u
#define OMINIX_GEMV_COUNTERS 5u
#define OMINIX_GEMV_INPUT_SCALE 6u
typedef struct ominix_gemv_error{
int32_t status;
int32_t cuda_status;
int32_t buffer_index;
uint32_t reserved;
}ominix_gemv_error;
typedef struct ominix_gemv_desc{
uint32_t abi_version;
uint32_t struct_size;
int32_t device_ordinal;
uint32_t input_type;
uint32_t activation;
uint32_t scale_mode;
uint32_t pdl;
uint32_t reserved0;
uint64_t m;
uint64_t n;
uint64_t k;
uint64_t groups;
uint64_t input_row_stride;
uint64_t output_row_stride;
uint32_t mt;
uint32_t rt;
uint32_t kw;
uint32_t grid_k;
uint32_t load_bytes;
float swiglu_limit;
uint32_t reserved[2];
}ominix_gemv_desc;
typedef struct ominix_gemv_plan{
uint32_t abi_version;
uint32_t struct_size;
ominix_gemv_desc desc;
uint64_t output_columns_per_group;
uint64_t grid_n;
uint64_t shared_bytes;
uint64_t required_bytes[OMINIX_GEMV_BUFFER_COUNT];
uint64_t alignment[OMINIX_GEMV_BUFFER_COUNT];
}ominix_gemv_plan;
typedef struct ominix_gemv_quant_desc{
uint32_t abi_version;
uint32_t struct_size;
int32_t device_ordinal;
uint32_t pdl;
uint64_t m;
uint64_t k;
uint64_t input_row_stride;
uint64_t output_row_stride;
uint32_t reserved[2];
}ominix_gemv_quant_desc;
typedef struct ominix_gemv_quant_plan{
uint32_t abi_version;
uint32_t struct_size;
ominix_gemv_quant_desc desc;
uint64_t grid_x;
uint64_t required_bytes[OMINIX_GEMV_BUFFER_COUNT];
uint64_t alignment[OMINIX_GEMV_BUFFER_COUNT];
}ominix_gemv_quant_plan;
typedef struct ominix_gemv_buffer{
void*data;
uint64_t bytes;
int32_t device_ordinal;
uint32_t reserved;
}ominix_gemv_buffer;
typedef struct ominix_gemv_bindings{
uint32_t abi_version;
uint32_t struct_size;
ominix_gemv_buffer buffers[OMINIX_GEMV_BUFFER_COUNT];
}ominix_gemv_bindings;
ominix_gemv_status ominix_gemv_make_plan(
const ominix_gemv_desc*desc,ominix_gemv_plan*out_plan,
uint64_t out_plan_bytes,ominix_gemv_error*error);
ominix_gemv_status ominix_gemv_validate_plan(
const ominix_gemv_plan*plan,ominix_gemv_error*error);
ominix_gemv_status ominix_gemv_validate_bindings(
const ominix_gemv_plan*plan,const ominix_gemv_bindings*bindings,
ominix_gemv_error*error);
const char*ominix_gemv_status_string(ominix_gemv_status status);
ominix_gemv_status ominix_gemv_make_quant_plan(
const ominix_gemv_quant_desc*desc,ominix_gemv_quant_plan*out_plan,
uint64_t out_plan_bytes,ominix_gemv_error*error);
ominix_gemv_status ominix_gemv_validate_quant_plan(
const ominix_gemv_quant_plan*plan,ominix_gemv_error*error);
ominix_gemv_status ominix_gemv_validate_quant_bindings(
const ominix_gemv_quant_plan*plan,const ominix_gemv_bindings*bindings,
ominix_gemv_error*error);
ominix_gemv_status ominix_gemv_launch(
const ominix_gemv_plan*plan,const ominix_gemv_bindings*bindings,
void*stream,ominix_gemv_error*error);
ominix_gemv_status ominix_gemv_quantize(
const ominix_gemv_quant_plan*plan,const ominix_gemv_bindings*bindings,
void*stream,ominix_gemv_error*error);
ominix_gemv_status ominix_gemv_initialize_counters(
const ominix_gemv_plan*plan,const ominix_gemv_bindings*bindings,
void*stream,ominix_gemv_error*error);
#ifdef __cplusplus
}
#endif
#endif
