# Native GEMV numerical and CUDA Graph tests

Use this check after building the [native FP8 GEMV library](NATIVE_FP8_GEMV.md).
The executable compares GPU output with an independent scalar reference
on deterministic fixtures. Its results cover one logical device and do not
measure model throughput or validate a multi-GPU inference service.

## Build and run

Use a 64-bit Linux host with CMake 3.24+, C++17, CUDA Toolkit 12.8+ with
SM120a support, and a compatible driver. Run the final command with one
assigned SM120 GPU visible. No weights, network or Python runtime are required.

```sh
cmake -S . -B build/gemv-gpu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DOMINIX_BUILD_CUDA=ON \
  -DOMINIX_BUILD_GPU_TESTS=ON -DBUILD_TESTING=ON
cmake --build build/gemv-gpu --parallel 3
ctest --test-dir build/gemv-gpu --output-on-failure
build/gemv-gpu/test_gemv_cuda --expected-gpus 1 --output build/gemv-gpu/numeric.json
```

CTest runs the host tests. Run the last command separately to execute GPU
work. Require a zero exit code and a complete passing JSON report. A write
failure may leave an earlier snapshot on disk. Keep both the status and file.

The executable accepts `--output PATH` and optional `--expected-gpus N`
(default `1`, compatible with `rd-1g`; `run_gemv_gpu_job.py` passes
`--expected-gpus 8` for `ds4f-8g`). It preserves the allocation's
`CUDA_VISIBLE_DEVICES`, verifies `cudaGetDeviceCount() == expected_gpus` and
compute capability **12.0** on every visible GPU, records all `N` visible GPUs'
UUIDs, names, and pre/post-run memory snapshots (`devices_before`,
`devices_after`), and executes all 45 GEMV cases, 2×16 graph replays and 14
checked cleanup owners on logical device 0 within that allocation. It never
overrides `CUDA_VISIBLE_DEVICES` or selects a physical GPU by name.

## Numerical oracle and fixed acceptance checks

`gemv_reference.h` implements BF16 round-to-nearest-even, finite E4M3 decoding and
nearest-even finite-saturating E4M3 encoding without CUDA conversion functions.
The CPU self-test checks BF16 tie cases, E4M3 ties/endpoints, every positive finite
E4M3 code roundtrip, zero-block quantization and rejection of an unsafe tiny
quantization block. `test_gemv_reference.cpp` additionally checks strided
quantization with analytically representable values.

GEMV reference results use scalar double accumulation over the exact generated
BF16/FP8 inputs and weight/block-scale values, apply the stated SwiGLU formula
when selected, and round the result to BF16. The fixed comparison is:

```text
abs(actual - reference) <= 0.015 + 0.015 * abs(reference)
```

Every active output is checked; nonfinite output or reference values fail.
Active BF16 outputs are NaN-poisoned on the owning stream before every eager
launch and graph replay. FP8 quantized output and FP32 scales are also poisoned;
row padding keeps separate canaries. Buffer initialization uses the same owning
stream, avoiding races with nonblocking execution streams. Raw BF16 output bits
and 17-digit floating-point values are both recorded for independent decoding.
The threshold is for these small synthetic operator fixtures only, not a DS4F
model-wide precision claim. It is fixed before GPU execution and must not be
relaxed after observing a candidate's failures.

FP8 quantization output bytes must match the independent oracle exactly,
including untouched row padding. FP32 activation scales require relative error
at most `1e-6`; zero blocks have scale 1. Inputs include zero blocks, ordinary
signed values, and small but supported normal values. A block with a lone
`2^-126` BF16 value is outside the kernel's finite-reciprocal contract; the CPU
oracle checks that precondition instead of falsely expecting the metadata-only
CUDA ABI to inspect device values.

The input and weight fixtures are deterministic, nontrivial encoded values, not
model weights and not fabricated output. Exactly representable power-of-two
amplitudes vary by token, local 32-element block and group, exposing activation
scale indexing errors that constant-scale fixtures would miss. The CPU fixture
test requires distinct adjacent scales on each dimension and replay epoch. Actual and reference outputs are kept
in the result for every numeric check. Failed checks retain mismatches,
nonfinite counts, maximum absolute/relative errors and raw arrays.

## GPU coverage

A complete run records 45 named results:

- Native rejection of invalid split-K config, undersized partials, output/input
  aliasing, tampered plans and counter initialization during capture. These must
  leave the sentinel-filled output unchanged.
- Explicit BF16-to-FP8 quantization with zero blocks, partial CTA coverage,
  strided rows and small supported values.
- Ten eager GEMV fixtures: BF16 arbitrary/folded scales, prequantized FP8,
  linear and clamped SwiGLU, groups 1/2, M from 1 to 64, N/K tile tails, load
  widths 8/16/32, K up to 8,320, and direct/split-K variants. BF16 and FP8
  fixtures exercise multiple K-accumulation steps and unroll/remainder branches.
- Two different CUDA streams and two captured graph executables with distinct
  output, partial and counter buffers.
- Sixteen changed-input replays of each graph. Both graphs are submitted before
  waiting on either stream; one graph includes explicit activation quantization.
  This permits concurrent execution but does not claim measured overlap.
- Output row-padding checks, 256-byte prefix/suffix guards on each device buffer,
  and zero counters after completed launches. Counters are initialized once,
  never reset between graph replays, exercising the kernel's self-cleaning path.

Graphs are warmed outside capture. Inputs and storage addresses remain stable;
contents change on every replay. Partials are also NaN-poisoned between launches,
but counters are not reset.

## Checked cleanup and raw result contract

Successful numerical values alone cannot produce a passing process. Each owner
must explicitly close in this order: stream drain, graph-executable destruction,
graph destruction, each device allocation release, stream destruction. Every
performed CUDA call's return value is checked and recorded. The first error
stops subsequent releases, fails the final result and prevents later owners from
releasing borrowed storage. Host staging data and device allocations whose drain
or teardown is unconfirmed remain allocated until process termination. A missing
explicit close is failure; destructors do not make unchecked CUDA calls.

The existing 45 `cases` remain unchanged. In addition, native JSON records:

- `cleanup_owners: 14`, `cleanup_complete: true`, `cleanup_incomplete: false`
  for a fully closed normal run.
- `cleanup`: one record for `rejections`, `quant_edges`, `eager_0` through
  `eager_9`, `graph_bf16` and `graph_fp8`. Each contains `owner`, `passed`,
  `drained`, `blocked_prior_error` and ordered `events`.
- Each event contains `step`, `index`, raw integer `status`, and `performed`.
  Steps are `stream_drain`, `graph_exec_destroy`, `graph_destroy`, `buffer_free`,
  `stream_destroy`. Work owners have eight buffer slots and twelve events;
  `quant_edges` has three slots and seven events. Absent resources are explicit
  `performed: false`, status-zero events, not hidden successful CUDA calls.
- `graph_cleanup_qualified: false`. This qualification label remains false until
  independent real-GPU qualification; a CPU-injected return code is not a driver
  failure test.

Both the process exit code and native top-level `passed` use the same final gate:
45 passing cases, no fatal error and all 14 checked cleanup records passing.
Numerical arrays, BF16 readback bits, quantized bytes/scales, mismatch counts,
guards/padding, counters and actual invalid-call statuses remain in `cases`.

`test_gemv_report_io.cpp` tests atomic publication and eight CPU I/O fault
scenarios; its helper `gemv_report_io.h` is included in the GPU source package.
The CPU test executable itself is not required when `BUILD_TESTING=OFF`.

`test_gemv_cleanup.cpp` runs the exact cleanup sequencing and final gate with CPU
callbacks. It injects failures at all twelve call positions and verifies that no
subsequent release occurs, the raw code survives, and 45 numerically successful
cases cannot hide the failure. It also tests skipped drain, prior error, omitted
close, callback exception and invalid resource count. This is host-only error
propagation evidence. Device cleanup, engine cancellation and Compute Sanitizer require separate runs.

## Optional offline packaging

From a clean checkout, generate and inspect a draft with Python 3 and lzma.
The packager writes files locally and submits no jobs.

```sh
python3 -B -m unittest discover -s tests/native -p 'test_gpu_job*.py'
python3 -B scripts/pack_gemv_gpu_job.py --recipe ds4f-8g --output build/gemv-draft
```

The manifest binds each source file to its path in HEAD at the repository
root. Uncommitted or mismatched inputs disable execution. The
`submission_ready` field only indicates a clean source binding. Check
`source_delivery`, image identity and the complete request limits separately.

The `ds4f-8g` draft packages 11 files and verifies the other two kernel files
against the built-in copy by byte count and SHA-256. A missing or stale copy
fails extraction. The `rd-1g` draft packages all 13 files. If an embedded
script exceeds 32,768 UTF-8 bytes, the draft requires a separate authorized
mount of `source.tar.xz`. Check the manifest before use. The runner requires
a complete, passing `result.json` even when the surrounding job exits normally.
