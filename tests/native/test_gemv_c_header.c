#include "ominix/fp8_gemv.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(ominix_gemv_desc) == 112, "descriptor size");
_Static_assert(sizeof(ominix_gemv_plan) == 256, "plan size");
_Static_assert(sizeof(ominix_gemv_bindings) == 176, "bindings size");
_Static_assert(sizeof(ominix_gemv_error) == 16, "error size");
_Static_assert(sizeof(ominix_gemv_quant_desc) == 56, "quant descriptor size");
_Static_assert(sizeof(ominix_gemv_quant_plan) == 184, "quant plan size");
_Static_assert(offsetof(ominix_gemv_desc, m) == 32, "descriptor layout");
_Static_assert(offsetof(ominix_gemv_desc, mt) == 80, "specialization layout");
_Static_assert(offsetof(ominix_gemv_plan, required_bytes) == 144, "plan layout");

int main(void) {
    ominix_gemv_desc desc = {0};
    ominix_gemv_plan plan;
    ominix_gemv_error error;
    desc.abi_version = OMINIX_GEMV_ABI_VERSION;
    desc.struct_size = sizeof(desc);
    desc.m = 1; desc.n = 16; desc.k = 32; desc.groups = 1;
    desc.input_row_stride = 32; desc.output_row_stride = 16;
    desc.mt = 1; desc.rt = 2; desc.kw = 1;
    desc.grid_k = 1; desc.load_bytes = 8;
    if (ominix_gemv_make_plan(&desc, &plan, sizeof(plan), &error) != OMINIX_GEMV_OK)
        return 1;
    if (plan.required_bytes[OMINIX_GEMV_OUTPUT] != 32 ||
        plan.required_bytes[OMINIX_GEMV_PARTIALS] != 0 ||
        error.status != OMINIX_GEMV_OK || error.buffer_index != -1)
        return 2;
    if (ominix_gemv_validate_plan(&plan, NULL) != OMINIX_GEMV_OK)
        return 3;
    if (!strstr(ominix_gemv_status_string(OMINIX_GEMV_ALIAS), "overlap"))
        return 4;
    ominix_gemv_quant_desc q = {0};
    ominix_gemv_quant_plan qp;
    q.abi_version = OMINIX_GEMV_ABI_VERSION; q.struct_size = sizeof(q);
    q.m = 1; q.k = 32; q.input_row_stride = 32; q.output_row_stride = 32;
    if (ominix_gemv_make_quant_plan(&q, &qp, sizeof(qp), &error) != OMINIX_GEMV_OK ||
        qp.required_bytes[OMINIX_GEMV_INPUT_SCALE] != 4)
        return 5;
    puts("C11 header, layout and exported C linkage passed");
    return 0;
}
