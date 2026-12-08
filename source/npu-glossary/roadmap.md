# 词条规划

本页记录**尚未完成**的词条，避免把不存在的页面挂进导航、点开 404。完成一篇就把它从本页移到对应章节的 `index.rst`。

## 设备软件

- 算子 (Operator)
- 内核 (Kernel)
- 数据搬运 (Data Copy)
- 流水线 (Pipeline)
- 同步屏障 (Barrier)
- 内存管理 (Memory Management)
- 张量 (Tensor)
- LocalTensor / GlobalTensor
- 算子融合 (Operator Fusion)
- Tiling 分块
- 双缓冲 (Double Buffering)
- 算子调度 (Operator Scheduling)

## 主机软件

- 算子库（NN/TensorFlow/PyTorch 适配）
- 编译器与 ATC 模型转换
- Runtime API 与 Driver
- 性能分析工具（msprof）
- 量化工具
- 调试工具
- PyTorch NPU / MindSpore 适配

## 性能

- 算术强度
- 访存优化
- 数据局部性
- 流水线优化
- 多 Core 并行
- 量化
- 稀疏化
- 混合精度训练
- 性能瓶颈分析
- AI Core 利用率
- 带宽利用率
- 延迟隐藏
- 自动调优
- 任务调度

## 写作顺序建议

1. 先把 910B 的 `算子 / Tiling / 双缓冲 / 流水线` 写清楚——这四篇是读懂 Ascend C 的最小闭环。
2. 再补主机侧的 `CANN / AscendCL / HCCL` 已有页面之外的工程细节。
3. 性能章优先写 `算术强度 / 访存优化 / Roofline`，其余从实际 profiling 案例反推。

新增词条时请同步更新本章节索引，并运行 `make check`。
