# 什么是量化 (Quantization)？

量化是把高精度浮点（FP32/FP16/BF16）压成低精度整数或浮点（INT8/FP8/FP4），用更少的字节换更高的带宽利用率和算力。它不是“把 dtype 改小”这么简单：scale、zero-point、校准数据和算子支持，缺一个都会掉精度或跑不起来。

## 两种路线

| 路线 | 做法 | 适用 |
|---|---|---|
| PTQ（训练后量化） | 用校准集统计激活范围，算 scale/zero-point | 推理、快速上线 |
| QAT（量化感知训练） | 训练时插入伪量化，让模型适应低精度 | 精度敏感、INT8/FP8 |

校准集要覆盖真实输入分布；只拿几张图校准，激活范围偏窄，部署时容易溢出。

## 昇腾的支持

- **910B**：Cube 支持 FP16/BF16/INT8，量化 matmul 走 INT8；具体算子支持以 CANN 版本为准。
- **950**：新增 FP8、MXFP8、HiF8、MXFP4、HiF4，整芯片 FP8 1 PFLOPS / FP4 2 PFLOPS（发布会口径，见 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)）。
- **Fixpipe**：L0C 结果搬出时可做量化/类型转换；910B 走 L0C→GM，950 起可走 L0C→UB。把量化融合进搬出，比在 Vector 里再做一遍省一次读写。

## 量化流程

1. **选精度**：INT8、FP8、FP4 的数值范围和硬件支持不同；FP8 还分 E4M3/E5M2、HiF8 等格式。
2. **校准/训练**：PTQ 统计 scale；QAT 让模型适应伪量化。
3. **导出与转换**：PyTorch/MindSpore 导出 ONNX，再用 ATC 转 om；量化算子是否被支持，要在转换阶段确认。
4. **精度回归**：逐层比对 cosine/相对误差，重点看 LayerNorm、Softmax、注意力。
5. **性能验证**：量化不一定更快——如果算子退回高精度或插入额外的 Cast，可能更慢。

## 精度与性能的取舍

- **权重量化、激活高精度**：常见于 LLM 推理，省权重带宽，激活仍保留 FP16/BF16。
- **W8A8/FP8**：算力和带宽都省，但对激活范围敏感，需要校准。
- **FP4**：950 起支持，压缩率最高，精度风险也最大；通常配合 per-block scale 或混合精度。
- **量化不是免费**：scale 乘法、反量化、格式转换都要算力和带宽；只有端到端测过，才知道是否划算。

## 常见坑

- **校准集不代表线上分布**：线上激活溢出，精度崩。
- **per-tensor 太粗**：通道间动态范围差异大时，改 per-channel。
- **算子不支持**：转换成功但运行时回退，性能不升反降。
- **忽略 bias/残差**：量化误差在残差路径累积。
- **只看单层精度**：端到端指标（BLEU/准确率）才是准绳。

## 相关链接

- [算术强度](/npu-glossary/perf/arithmetic-intensity)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [ATC 模型转换](/npu-glossary/host-software/atc)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
