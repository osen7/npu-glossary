# 什么是量化工具 (Quantization Tools)？

量化工具负责把训练好的高精度模型压成 INT8/FP8/FP4，并产出可被 ATC 转换、被昇腾算子库执行的模型。它不是某一个命令，而是一条链路：框架侧量化 → 校准/训练 → 导出 → ATC 转 om → 精度/性能回归。

## CANN 侧：AMCT

AMCT（Ascend Model Compression Toolkit）是华为的模型压缩工具，支持 ONNX、PyTorch 等模型的训练后量化（PTQ）和量化感知训练（QAT）。典型流程：

1. 准备校准集（PTQ）或修改训练脚本（QAT）；
2. 用 AMCT 插入量化/伪量化节点，统计 scale；
3. 导出量化后的 ONNX/模型；
4. 用 ATC 转成 om；
5. 在设备上跑精度和性能回归。

具体入口和参数随版本变化（如 `amct_onnx`、`amct_pytorch` 等），以所用 CANN 版本的《AMCT 量化工具用户指南》为准；不要把某篇博客的命令行当成通用接口。

## MindSpore 侧：Golden Stick

MindSpore 的模型压缩能力在 Golden Stick 里，提供量化、剪枝等接口；它和 AMCT 不是同一个工具，但目标一致：在 MindSpore 图里插入量化节点，导出可被 CANN 执行的模型。选哪个取决于你的训练框架，不要混用两套 API。

## 和 ATC 的分工

- **量化**：在框架/AMCT/Golden Stick 侧完成，决定 scale、量化节点和精度策略。
- **转换**：ATC 把量化后的模型转成 om，负责算子映射、图优化和内存规划；ATC 不替你决定量化策略。
- **执行**：om 里的量化算子由 CANN 算子库执行，Fixpipe 等硬件单元可以在搬出时做量化/反量化。

把“ATC 转换失败”当成“量化失败”是常见误判：先确认量化后的模型本身能导出、算子都被 CANN 支持，再查 ATC。

## 精度与性能检查

- **逐层比对**：量化前后 cosine/相对误差，重点看 LayerNorm、Softmax、注意力。
- **端到端指标**：准确率/BLEU/困惑度，单层误差小不代表端到端没问题。
- **性能**：量化不一定更快；如果算子回退到高精度或插入额外 Cast，可能更慢。
- **950**：FP8/FP4/HiF8/HiF4 的量化支持以对应 CANN 9.x 与 AMCT 文档为准；发布会口径的算力不等于你的模型能跑到的性能。

## 相关链接

- [量化 (Quantization)](/npu-glossary/perf/quantization)
- [ATC 模型转换](/npu-glossary/host-software/atc)
- [CANN](/npu-glossary/host-software/cann)
- [MindSpore](/npu-glossary/host-software/mindspore)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)

## 参考

- 华为 CANN 文档总入口（AMCT 量化工具用户指南）：<https://www.hiascend.com/document>
- MindSpore Golden Stick 文档：<https://www.mindspore.cn/golden_stick/docs/zh-CN/master/index.html>
