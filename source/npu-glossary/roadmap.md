# 词条规划

本页记录**尚未完成**的词条。已完成的不再列在这里；新增词条时把它从本页移到对应章节的 `index.rst`。

## 设备硬件

- SIMD/SIMT（950 的编程模型，可与 AIC/AIV 合并）
- UnifiedBus / 灵衢（与 HCCS 区分）
- HiBL / HiZQ（自研 HBM，可并入 HBM 或 950 页）
- DVPP 数字视觉预处理

## 设备软件

- 内存管理 (Memory Management)
- 张量 (Tensor)
- LocalTensor / GlobalTensor
- 算子融合 (Operator Fusion)
- 算子调度 (Operator Scheduling)

## 主机软件

- 算子库（NN / ATB / aclblas）
- 编译器与 bisheng / ccec
- 量化工具
- 调试工具
- MindSpore 适配

## 性能

- 访存优化
- 数据局部性
- 流水线优化
- 多 Core 并行
- 量化
- 稀疏化
- 混合精度训练
- AI Core 利用率
- 带宽利用率
- 自动调优
- 任务调度

## 写作顺序建议

1. 先补 `内存管理 / Tensor / LocalTensor`，把 Ascend C 的“数据放在哪”讲完。
2. 再补 `算子融合 / 算子调度`，衔接图引擎与运行时。
3. 性能章优先写“访存优化 / 数据局部性 / 流水线优化”，从真实 msprof 案例反推。
4. 硬件章剩余项可以并进现有页面，不必都为它们单独开页。

新增词条时请同步更新本章节索引，并运行 `make check`。
