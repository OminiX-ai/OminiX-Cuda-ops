# OminiX-Cuda 算子开发

本项目仅针对 [DeepSeek-V4.1-Flash-1214](../OminiX-ds4f-Cuda/configs/models/1214.json) 选题和验收。以 1214 的实际形状与八卡剖析为依据。

当前按 L6 至 L1 串行实施。L6 先用纯上游对照定位真实热点，微测通过后才经模型仓显式开关做八卡回归。

只存通用 CUDA 算子、绑定、参考实现、测试和微基准。模型权重、运行时开关、并行调度与 OASP 归 [模型仓](../OminiX-ds4f-Cuda/AGENTS.md)。按 [README](README.md) 的环境与命令复现。

- 比较相同形状、精度、布局和工作区。先核对参考输出，再测边界、异步流和 CUDA 图重放。记录 GPU、版本、样本数、单位和原始数据。发现不一致时保留反例。
- 微基准只在可用的测试窗口执行，不能与八卡整机测量抢卡。为每个候选注明适用架构、形状、精度、布局和回退实现，保留与推理框架解耦的测试入口。
- 按[项目优化规则](../OminiX-ds4f-Cuda/CUDA-PLAN.md#optimization-policy)验证推理、KV Cache 或系统韧性收益。整机确认有效后，由模型仓接入适用范围内的默认路径，验证无额外参数也能命中。低收益、负收益及未确认方案默认关闭。数值或隔离失败仅留作排障。
- 涉及 DS4F-1214 八卡队列时，按[项目技能](../OminiX-ds4f-Cuda/.agents/skills/ds4f-cuda-run/SKILL.md)接手。
