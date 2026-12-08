# 什么是算子库 (Operator Library)？

算子库是 CANN 里预先实现、调优好的算子集合。框架把 `conv2d`、`matmul`、`softmax` 这类调用交给 GE，GE 再从算子库里选实现；只有库里没有、或形状/精度不满足时，才需要写自定义算子。

## 库的分层

| 层 | 内容 | 谁在用 |
|---|---|---|
| NN | 卷积、池化、归一化、激活、损失 | 框架/GE |
| BLAS | GEMM、GEMV、批量矩阵乘 | 框架/自定义算子 |
| ATB | Transformer 常用融合算子 | 大模型推理/训练 |
| DVPP | 图像视频预处理 | 310/310P 推理流水 |
| HCCL | 集合通信 | 多卡/多机 |

昇腾没有“一个 cuBLAS 包打天下”的结构：矩阵乘、Transformer、视觉预处理、通信分属不同库，接口和版本节奏也不同。写代码时先确认用的是哪一层，别把 `aclnn` 单算子接口和 ATB 的融合接口混着调。

## 单算子接口：aclnn

`aclnn` 系列是 CANN 的单算子 C 接口：每个算子有独立的执行器、workspace 和 launch 流程，适合不想走整图编译的场景。它和 AscendCL 的模型接口（`aclmdl*`）不是一回事：

- `aclnn*`：单算子，host 侧直接下发，GE 不参与图优化；
- `aclmdl*`：加载 `.om` 离线模型，GE 已经做完图编译和融合。

单算子模式灵活，但没有跨算子融合；整图模式融合机会多，但需要 ATC 转换。选哪条路，取决于你是“调一个算子”还是“跑一个模型”。

## 覆盖率与回退

算子库不可能覆盖所有框架算子。遇到不支持的算子，常见处理顺序是：

1. 升级 CANN 到支持该算子的版本；
2. 换等价算子/改图；
3. 用 AI CPU 算子兜底（能跑，但通常慢）；
4. 写 Ascend C 自定义算子。

“转换成功”不等于“跑在 NPU 上”：有些框架会静默回退到 CPU，性能掉一个量级。排查时先确认算子真的落在 NPU 上，再看算子库版本。

## 性能要点

- **优先用库算子**：库里的实现经过调优，自己手写的 kernel 很难在通用形状上超过它。
- **让 GE 融合**：库算子之间的融合由 GE 做，单算子接口没有这个机会。
- **关注版本**：同一个算子在不同 CANN 版本里的实现、支持的 dtype/format 可能不同；性能回归先对版本。
- **不要迷信“融合算子一定快”**：融合可能增加 UB/L0C 压力，形状不匹配时反而慢。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [编译器](/npu-glossary/host-software/compiler)
- [算子 (Operator)](/npu-glossary/device-software/operator)
- [算子融合](/npu-glossary/device-software/operator-fusion)
- [AscendCL](/npu-glossary/host-software/ascendcl)

## 参考

- 华为 CANN 文档总入口（按版本选择算子库/算子开发章节）：<https://www.hiascend.com/document>
