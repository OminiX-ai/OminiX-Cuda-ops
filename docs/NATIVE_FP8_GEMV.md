# Native FP8 GEMV and activation quantization

## Scope and qualification

The native boundary provides checked host plans and an optional AOT CUDA shared
library for the existing SM120a small-M block-FP8 GEMV, grouped GEMV, clamped
SwiGLU, and BF16-to-E4M3 activation quantization kernels. A C++ model engine or
Rust FFI consumer can link this ABI directly. Production use requires no Python,
PyTorch, ATen, PyBind, libtorch, Triton, conversion script, JIT compiler, or
Hyperflare client. Native engine startup may allocate, initialize, warm kernels
and capture its own CUDA graphs.

The numerical source is
`python/ominix_cuda/sm120_fp8_block_gemv_csrc/sm120_fp8_block_gemv.cu`, compiled
without its PyTorch binding. Its algorithms are unchanged. The original Python
wrapper remains an offline differential reference. `preparation/fp8_gemv.py` is
an optional ctypes adapter for offline GEMV work, not a production dependency.

The host tests check planning, C11/C++17 layout and linkage, rejection paths,
reference arithmetic, cleanup, reporting and the optional ctypes binding.
A device run is required for numerical and graph validation. See
[GPU checks](GEMV_GPU_TEST.md) for the executable, fixtures and tolerances.
Model performance must be measured separately.

## Build and link

CPU contract and tests, without CUDA headers or libraries:

```sh
cmake -S . -B build/native-host -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DOMINIX_BUILD_CUDA=OFF
cmake --build build/native-host
ctest --test-dir build/native-host --output-on-failure
```

CTest runs seven native tests. With a Python interpreter available, it also
runs the offline ctypes tests against the built host library. These tests
require neither PyTorch nor Triton. Turning off BUILD_TESTING removes
interpreter discovery.

On a CUDA build host, the explicit AOT target is:

```sh
cmake -S . -B build/native-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DOMINIX_BUILD_CUDA=ON -DBUILD_TESTING=OFF
cmake --build build/native-cuda --target ominix_fp8_gemv_cuda
cmake --install build/native-cuda --prefix /path/to/native-ops
```

This command requires CUDA Toolkit 12.8 or later with SM120a support. It emits
SM120a cubins only (`compute_120a,code=sm_120a`), with no PTX fallback. The CUDA
library links the host contract library and CUDA runtime, not framework binding
sources. Hardware acceptance is compute capability 12.0 only; other Blackwell
variants are not implicitly admitted.

A CMake consumer can set `OMINIX_BUILD_CUDA=ON`, add this repository with
`add_subdirectory`, and link `ominix_fp8_gemv_cuda`; the host contract and include
path propagate through that target. A consumer of an installed build adds
`include/`, links both `ominix_fp8_gemv_cuda` and `ominix_gemv_contract`, and makes
both shared libraries available at load time. Linux installation uses `$ORIGIN`
for the CUDA library's sibling contract dependency. The consumer owns its CUDA
context/stream and its own CUDA runtime linkage.

The public header is `include/ominix/fp8_gemv.h`. Host implementation is
`csrc/fp8_gemv/plan.cpp`; native launches are in `csrc/fp8_gemv/launch.cu`.
ABI version 1 targets 64-bit processes and uses fixed-width fields, explicit
struct sizes and C linkage. Structs are in-memory interfaces, not checkpoint or
model serialization formats. Version and size mismatches fail explicitly.

## GEMV plan and numerical contract

`ominix_gemv_make_plan` consumes an explicit `ominix_gemv_desc`. It does not tune,
read environment variables, query a GPU, allocate, or choose a fallback.
`mt`, `rt`, `kw`, `grid_k`, `load_bytes`, PDL and precision choices come from the
native engine's explicit configuration or offline qualification. The host
planner checks the chosen specialization against compiled kernel constraints.

Inputs must be finite. Weight bytes are finite E4M3 encodings; `0x7f` and `0xff`
are excluded because the inherited BF16 dequant path does not preserve FP8 NaN
encodings. FP32 weight and activation scales must be finite. Folded scales
additionally require exact positive powers of two in `[2^-117, 2^7]`. The model
loader/producer verifies these numerical preconditions before serving; launch
validates metadata and pointers, not device values. No implicit weight
requantization, scale expansion or precision fallback occurs.

For each group, the linear result is `x[M,K] @ (weight * scale)[N,K]^T`, stored as
BF16. Weight scales are FP32 for **32 by 32** blocks. The caller must supply the
matching encoding; raw 128 by 128 checkpoint scales are not accepted as if they
were 32 by 32. SwiGLU uses `[gate; up]` weight rows and the inherited formula
`silu(min(g, limit)) * clamp(u, -limit, limit)` for positive limits. Nonpositive
limits disable clamping. Linear plans require a zero clamp field.

The supported descriptor subset is:

- `1 <= M <= 64`, positive `N % 16 == 0`, positive `K % 32 == 0`, and
  `1 <= groups <= 65535`. Dimensions and padded kernel indices fit signed int.
- `mt` in `{1,2,4,6,8}`, with `M <= 8*mt`; `rt` in `{1,2,4}`; `kw` in
  `{1,2,4,8}`; `1 <= grid_k <= 65535`; load width in `{8,16,32}` and
  `K % (4*load_bytes) == 0`.
- Prequantized FP8 activations use load width 8, no folded scales, and `rt <= 2`.
  BF16 with arbitrary FP32 scales uses load width 8 and `rt=2`. Folded BF16
  variants follow the original kernel's `mt/rt/load_bytes` restrictions.
- SwiGLU requires `N % 32 == 0` and even `rt`. For split-K SwiGLU,
  `(N/2) % ((8/kw)*(rt/2)*16) == 0` is mandatory. This avoids padded gate partial
  stores overlapping real up-row partials across independent block counters.
  Increasing workspace size cannot fix that in-bounds aliasing.
- Dynamic shared memory is **strictly below 48 KiB**, leaving space for the
  kernel's static shared counter and avoiding the original launcher's lazy
  opt-in shared-memory attribute path. Larger variants fail; they do not silently
  select another configuration. A separately qualified explicit kernel
  preparation API is required to admit them.

### Layout and exact byte spans

Let `G=groups`, `O=N` for linear or `N/2` for SwiGLU, `S=grid_k`, and
`GN=ceil(O / ((8/kw)*(activation ? rt/2 : rt)*16))`.
All matrix columns and groups are packed; only activation/output row strides
may include padding. `input_row_stride` is a count of BF16 or FP8 elements;
`output_row_stride` is a count of BF16 elements. Input row stride is a multiple
of 8 and at least `G*K`; output row stride is at least `G*O`.

| Binding | Encoding/layout | Minimum bytes | Address alignment |
| --- | --- | --- | --- |
| `X` | BF16 or E4M3 `[M, G*K]` | `((M-1)*input_stride + G*K) * input_item_bytes` | 16 BF16, 8 FP8 |
| `WEIGHT` | E4M3 `[G,N,K]`, contiguous | `G*N*K` | `load_bytes` |
| `WEIGHT_SCALE` | FP32 `[G,ceil(N/32),K/32]`, contiguous | `G*ceil(N/32)*(K/32)*4` | 4 |
| `OUTPUT` | BF16 `[M,G*O]` | `((M-1)*output_stride + G*O)*2` | 2 |
| `PARTIALS` | FP32 `[S,G,M,N]` when `S>1` | `S*G*M*N*4` | 4 |
| `COUNTERS` | uint32 `[G,GN]` when `S>1` | `G*GN*4` | 4 |
| `INPUT_SCALE` | FP32 `[G*K/32,M]` for FP8 input | `G*(K/32)*M*4` | 4 |

Inactive buffers must have null pointer and zero extent. Plan geometry is
recomputed before binding and launch; tampered derived sizes/alignment/grid
fields fail. Checked arithmetic bounds all byte spans and kernel signed-index
intermediates. A failed plan construction leaves its output object unchanged.

`ominix_gemv_validate_bindings` checks the entire declared view interval,
including extra capacity, against every other view. Even read/read aliases are
rejected within one binding set. Disjoint views into one arena are permitted;
read-only weights can be shared across different executions. Partial buffers
and counters cannot overlap output or input, nor another in-flight writer.

Host validation deliberately does not dereference device pointers. It trusts
that the caller's view lengths are backed by real storage. CUDA launch checks
that every active pointer names device memory on the configured current GPU;
host/managed storage and mismatched device tags are rejected. Those CUDA
attributes do not prove allocation lengths. Invalid C host pointers or dishonest
allocation lengths are outside this ABI's memory-safety guarantee.

## Explicit activation quantization

`ominix_gemv_make_quant_plan` and `ominix_gemv_quantize` call the unchanged
`sm120gemv::launch_quant` algorithm: each 32-wide activation block gets FP32
`scale=amax/448` (1 for an all-zero block), and BF16 activations are converted to
E4M3 with finite saturation. The caller owns the input, FP8 output and scales.
Each nonzero block must produce a positive FP32 scale with a **finite FP32
reciprocal**. Finite input alone is insufficient: extremely small nonzero blocks
can overflow the inherited reciprocal computation and generate NaNs from zero
lanes. Producers must verify this property; metadata validation does not scan
values. Blocks such as one `2^-126` value among zeros are outside the numerical
contract until a separately reviewed kernel change or producer validation covers
them. The algorithm is not silently changed to a different quantization rule.

Quantization supports positive signed-int `M/K`, `K % 32 == 0`, input/output
row strides at least K and divisible by 8, and a launch grid fitting CUDA's
signed-int grid.x bound. It uses the same bindings struct with:

- `X`: BF16 `[M,K]`, span `((M-1)*input_stride+K)*2`, alignment 16.
- `OUTPUT`: E4M3 `[M,K]`, span `(M-1)*output_stride+K`, alignment 8.
- `INPUT_SCALE`: FP32 `[K/32,M]`, span `(K/32)*M*4`, alignment 4.
- All other slots absent.

For a grouped GEMV, quantize `K_total=G*K`, then bind the FP8 output as GEMV `X`
and its scales as GEMV `INPUT_SCALE`. Use matching row strides and preserve
stream/event dependencies. Quantization and GEMV are separate launches; no
implicit temporary allocation occurs. The native engine chooses BF16-input or
quantize-plus-FP8-input explicitly; they are different numerical paths.

## Resource lifetime, counters and graphs

The C ABI owns no allocation, tensor, global scratch slot, communication process
or scheduler. The engine must:

1. Build and validate plans during initialization; allocate required buffers and
   select the correct CUDA device/context. Supply a stream from that device.
2. For split-K, call `ominix_gemv_initialize_counters` outside capture. It enqueues
   zeroing only for counter bytes; partials need no zero fill. Establish a
   same-stream dependency or record/wait an event before any other stream reads
   these counters. Initialization is not a host synchronization.
3. Launch explicitly or capture the native launches after engine warmup. Counter
   initialization is not part of each replay. Fully completed kernels reset their
   counters. Do not reset them while referenced by queued/running work.
4. Retain inputs, outputs, scales, partials, counters, graph executables and their
   context until all referencing work has completed. Serialize executions sharing
   writable storage across the full launch or allocate disjoint storage. The
   kernel's early counter reset is not permission to overlap a second execution.
5. On cancellation, launch failure or asynchronous CUDA error, do not recycle
   storage based only on an API return. Confirm stream/event/context drain first.
   If drain cannot be confirmed, keep resources alive until process teardown.
   Counter reinitialization is allowed only after confirmed drain.

A successful native return means submission, not numerical completion or drain.
Errors report a stable status, raw CUDA error when applicable, and buffer index.
There is no automatic retry, fallback, allocation, stream switching or implicit
synchronization. The engine implements cancellation, graph retirement, error
recovery and capacity admission; this ABI does not pretend to implement them.

The optional offline `BoundGemv` object retains Python allocation owners. It is
not a fence and cannot establish GPU drain. Keep it strongly referenced until
drain; garbage collection is not a resource-lifetime protocol.

## DS4F engine integration boundary and missing operators

A native DS4F engine can call host plans on a CPU-only build and link the CUDA
target on the approved GPU build host. Its weight loader must supply exact
E4M3/scales/layout metadata, including conversion of scale geometry only when
that conversion preserves the checkpoint semantics. Its memory planner owns
aligned buffers and alias-free in-flight execution domains. No model-specific
loader, tokenizer, checkpoint conversion or scheduler is provided here.

This boundary does not yet port the rest of DS4F: large-M/prefill MXFP8 GEMM,
WO-A inverse-RoPE fusion, RMSNorm and mHC, sparse attention/MLA, compressors and
indexers, Engram lookup/history, routed MoE dispatch/expert GEMM/combine,
TP/EP/DP/NUMA communication, KV/page/state management, DSpark draft/verification,
sampling, embedding/logits, tokenizer/parser or OASP/KDN lifecycle. Existing
implementations remain references; absence of a native port is not support.

GPU qualification must cover finite reference values and scale modes,
M/N/K/group boundaries, explicit FP8 quantization, SwiGLU clamp, split-K
counter reuse, non-default streams, interleaved and concurrent graphs, native
load/unload, allocation stability and sanitizer checks. Include near-zero
quantization blocks and scale/reciprocal finiteness checks; rejecting or handling
those values belongs to an explicit numerical policy, not a metadata-only test.
Native engine checkpoint and full-forward numerical tests remain separate gates. CPU contract tests do
not replace any of these checks.
