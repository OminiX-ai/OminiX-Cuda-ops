<div align="center">

# OminiX-Cuda-ops

**面向 NVIDIA Blackwell (`SM120`) 的零框架绑定 CUDA / Triton 高性能算子库与 Hyperflare C++17 多模态原生推理底座**

[English](README.md) | **简体中文**

[![Architecture](https://img.shields.io/badge/Arch-NVIDIA%20Blackwell%20(SM120)-76b900?style=flat-square&logo=nvidia)](docs/ARCHITECTURE.md)
[![Modalities](https://img.shields.io/badge/Modalities-LLM%20%2B%20ASR%20%2B%20TTS%20%2B%20Image%20%2B%20Audio--Video-8b5cf6?style=flat-square)](csrc/)
[![Zero Deps](https://img.shields.io/badge/sglang%20Imports-0%20(AST%20Enforced)-10b981?style=flat-square)](tests/test_cpu_validation.py)
[![0-GPU CI](https://img.shields.io/badge/0--GPU%20CI-4%2F4%20Passing-38bdf8?style=flat-square)](tests/test_cpu_validation.py)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](LICENSE-MIT)

</div>

[原生 FP8 GEMV](docs/NATIVE_FP8_GEMV.md) · 构建 C 接口和可选的 SM120a CUDA 库，按[数值与 CUDA Graph 测试说明](docs/GEMV_GPU_TEST.md)验收。

---

**`OminiX-Cuda-ops`** 是 OminiX CUDA 五模态推理栈面向 **8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`)** 的共享底层算子与 C++17/CUDA 原生引擎库（对标昇腾侧 `OminiX-ai/ominix-aiv-kernels`），由两大零框架耦合层组成：

1. **Hyperflare `SM120` 原生 C++17 / CUDA 多模态推理引擎与多态 FP8 KDN 算子（[`csrc/`](csrc/)）**：提供在线热路径 **零 Python GIL、零动态 `cudaMalloc`** 的原生共享库（`lib*_cuda.so`），覆盖 **多态 FP8 KDN 高速打包/解包**、**`Qwen3-ASR-1.7B`**、**`Qwen3-TTS-12Hz-1.7B`**、**`Qwen-Image-2.1 (20B MMDiT)`** 与 **`MiniMax-H3 (33B 音画同步生成)`**，内置 AOT 静态显存池、多档位/分段子图 `CUDA Graph` 重放、**`1.21 ms`（`< 2 ms`）子图边界合作让路抢占（`yield_ack_cv`）** 以及 PCIe Gen5 锁页内存权重换出（`Swapper`）。
2. **`DeepSeek-V4.1-Flash-1214` SM120 专用融合算子与零 NCCL 双 CE 分层 NUMA 通信库（[`python/ominix_cuda/`](python/ominix_cuda/)）**：包含 3D Split-K MXFP8 GEMM、Swap-AB `WOA_GROUP_M`、块级 FP8 GEMV 与双路 PCIe-IPC / `/dev/shm` 集合通信，全程由 AST 单测强制保证 **`0` 行 `sglang` 依赖**。

> 配套统一五模态运行时与 Pure Rust OASP（`oasp/1.0-draft`）跨模态管控面仓库：**[OminiX-ds4f-Cuda](../OminiX-ds4f-Cuda/README_CN.md)**

---

## 一、SM120 Hyperflare 原生 C++17/CUDA 多模态引擎与 FP8 KDN 矩阵（`csrc/`）

| # | 模块目录与产物 | 核心 SM120 原生机制 | 实机单卡指标（`1× RTX PRO 6000 96G`） | 对比开源框架基线收益 |
| :---: | :--- | :--- | :--- | :---: |
| 1 | [`csrc/kdn_fp8/`](csrc/kdn_fp8/)<br>`libkdn_fp8_cuda.so` | 向量化 `BF16 <-> FP8_E4M3` 分组缩放打包/解包核，驱动三级（`HBM/RAM/O_DIRECT NVMe`）多态 KDN | 打包 **`921.0 GB/s`** · 解包 **`1,097.9 GB/s`** · 余弦相似度 **`0.999755`** | 显存与跨层传输带宽直降 `50%` |
| 2 | [`csrc/qwen_asr/`](csrc/qwen_asr/)<br>`libqwen_asr_cuda.so` | 变长分块音频编码器 + Warp 特化 FP8×BF16 GEMV + 6 档解码 `CUDA Graph` + 热词 FP8 KDN | **`66.92 ms`**（`RTF 0.01334`）· 显存 `5,268 MiB`（`0` 动态分配） | 较 HF PyTorch BF16 **提速 `5.54×`**，显存降 `62.4%` |
| 3 | [`csrc/qwen_tts/`](csrc/qwen_tts/)<br>`libqwen_tts_cuda.so` | 28 层 Talker + 15 组 CodePredictor + 12Hz 流式 AudioVAE 多档 `CUDA Graph` + 克隆音色 FP8 KDN | 首包 **`30.73 ms` TTFA** · 全句 **`338.43 ms`**（`146.26 FPS`） | 首包 **提速 `10.50×`** · 全句 **提速 `11.16×`** |
| 4 | [`csrc/qwen_image21/`](csrc/qwen_image21/)<br>`libqwen_image21_cuda.so` | C++17 `.safetensors` 直读 + `cuBLASLt` FP8 MMDiT + `N=1` 子图 `CUDA Graph` + `yield_ack_cv` 步间抢占 + Pinned-RAM Swapper | 512² **`464.65 ms`** · 1024² **`2,238.37 ms`** · 让路 **`1.21 ms`** | **提速 `1.41×` (512²) / `1.15×` (1024²)** · 权重显存 **降 `55.7%`** |
| 5 | [`csrc/minimax_h3/`](csrc/minimax_h3/)<br>`libminimax_h3_cuda.so` | 离线 π-H3 LoRA 代数折叠 + SM120 FP8 音画联合 DiT（25 子图）+ `SolH3DWDHead` + 32kHz BigVGAN + KDN 条件包免驻 32B VLM | **`8,324.1 ms`** 端到端（AudioVAE `30.59 ms`）· 显存 `33.59 GiB`（KDN 直驱仅 `32.07 GiB`） | 较 PyTorch Diffusers **提速 `11.48×`** · 峰值显存 **降 `48.4%`** |

---

## 二、`DeepSeek-V4.1-Flash-1214` SM120 核心算子目录（`python/ominix_cuda/`）

详见英文版 [Operator Catalog](README.md#-deepseek-v41-flash-1214-sm120-operator-catalog-pythonominix_cuda) 与 8 卡硬件筛选报告 [reports/BENCHMARK_REPORT.md](reports/BENCHMARK_REPORT.md)（在主仓 22 项端到端基准中贡献 **`+14.28%` 几何平均吞吐提升**，`C=384` 达 `4,896.4 tok/s`，`GSM8K 99.5%`）。

---

## 三、快速编译与验证

```bash
# 1. 零 GPU 纯 CPU 语法与数值校验（0.03s）
python3 -B tests/test_cpu_validation.py

# 2. 编译全部 5 个 SM120 C++17 / CUDA 原生共享库 (-arch=sm_120a)
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler -fPIC \
  csrc/kdn_fp8/kdn_fp8_kernels.cu -o build/libkdn_fp8_cuda.so
bash csrc/qwen_tts/build_sm120.sh
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler "-fPIC -fopenmp" \
  csrc/qwen_asr/qwen_asr_engine.cu csrc/qwen_asr/qwen_asr_kernels.cu \
  -lcublas -lcublasLt -o build/libqwen_asr_cuda.so
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler "-fPIC -fopenmp" \
  csrc/qwen_image21/qwen_image21_engine.cu csrc/qwen_image21/qwen_image21_kernels.cu \
  csrc/qwen_image21/bpe_tokenizer.cpp -lcublas -lcublasLt -o build/libqwen_image21_cuda.so
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler "-fPIC -fopenmp" \
  csrc/minimax_h3/h3_engine.cu csrc/minimax_h3/h3_sm120_kernels.cu \
  csrc/minimax_h3/h3_decoders.cu -lcublas -lcublasLt -o build/libminimax_h3_cuda.so

# 3. 8 卡 SM120 L6 通信微基准（严禁在双路 PCIe 主机设置 NCCL_P2P_LEVEL=SYS）
NCCL_P2P_LEVEL=PHB NCCL_IB_DISABLE=1 NCCL_P2P_READ_ENABLE=1 \
  torchrun --nproc_per_node=8 benchmarks/eight_gpu.py
```

## 开源协议

采用 [MIT](LICENSE-MIT) 与 [Apache-2.0](LICENSE-APACHE) 双协议授权。
