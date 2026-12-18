# OminiX-Cuda · 通用 CUDA 算子

v0.1.0 · L0 · 2026-12-17　[项目优化规则](../OminiX-ds4f-Cuda/CUDA-PLAN.md#optimization-policy) · [实测与限制](../OminiX-ds4f-Cuda/reports/phase1/index.html)

本仓提供可独立复用的 GPU 算子。当前只使用 [DeepSeek-V4.1-Flash-1214](../OminiX-ds4f-Cuda/configs/models/1214.json) 的形状和八卡实测进行项目验收。模型仓负责权重生命周期、模型开关、引擎与通信。当前实现是 Triton CUDA 残差门控，针对静态两组权重预计算 FP32 乘积。更新权重后须重新打包。仅在模型仓显式传入 `--packed-gate` 时接入，默认关闭该候选，三项生产优化始终开启。

| 目录 | 工作范围 |
|---|---|
| [python/ominix_cuda](python/ominix_cuda/gate.py) | CUDA 内核、参数校验、Python 接口、当前流与图重放 |
| [reference](reference/gate.py) | PyTorch 对照 |
| [tests](tests/test_gate.py) | 形状、数值、空输入、异步流、图重放 |
| [benchmarks](benchmarks/gate.py) | SGLang 原实现和候选在相同数据上的 CUDA Event 延迟 |

[八卡筛查脚本](benchmarks/eight_gpu.py) 用于 L6 通信、设备拷贝和 BF16 矩阵乘法诊断。单独记录各卡样本，不能代替真实推理。

下方为单算子开发示例。当前环境只允许独占八卡、前台执行，不单独占用部分卡。要求 Linux、Python 3.12、GPU 版 PyTorch、Triton，微基准还需同级模型仓的 sglang-opt 环境。

```bash
source OminiX-ds4f-Cuda/ops/phase1/env.sh opt
python -B OminiX-Cuda/tests/test_gate.py
python -B OminiX-Cuda/benchmarks/gate.py
```

每次图重放执行 64 次，11 轮取中位数。若一轮 0.160 ms，则每次 0.160×1000/64=2.5 µs。算子开发者核对逐元素相等与异常分支，性能工程师核对整机回归。此次 4 warps 未胜过原实现，2 与 8 warps 部分输入不完全一致，均不晋级。
