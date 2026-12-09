# 什么是 SIMD 与 SIMT？

SIMD（Single Instruction, Multiple Data）是一条指令处理一整块数据；SIMT（Single Instruction, Multiple Threads）是一条指令由多个线程各处理一个元素。910A/910B 的 Vector 是 SIMD；950 起同时支持 SIMD 和 SIMT。

## 910B：只有 SIMD

910B 的 AI Core 里没有“线程”这一层。Vector 指令一次覆盖 UB 上的一段元素，程序员看到的是“整块 `Add`/`Mul`/`Relu`”，不是“每个线程算一个元素”。所以：

- 没有逐线程索引、没有线程束、没有按位掩码；
- 并行度来自“一条指令处理多少元素”和“开多少个 AIV 核”；
- 分支是整核控制流，不存在“线程束内分支发散”这回事；
- `blockDim` 是启动的核数，不是线程数。

把线程束/占用率的经验直接搬过来，会写出不存在的优化目标。

## 950：SIMD + SIMT

950 的微架构升级为 SIMD/SIMT 双模式。公开资料给出的 SIMT 语义包括：

- 线程块被切成多个线程束，每个线程束 32 线程；
- 每个 AIV 含多个线程束调度器（CANN 9.0 文档写 4 个，9.2 文档只写“多个”，以对应版本为准）；
- 提供 `asc_shfl`、`asc_reduce_max`、`asc_all`、`coalesced_threads` 等线程束/协作组接口；
- 一个 AIV 同时只驻留一个线程块，没有“多个线程块填满一个 AIV”的调度。

这意味着 950 上可以写“每线程处理一个元素”的 SIMT kernel，也可以继续用 SIMD 写法；两种模式的性能特征不同，不能假设编译器会自动选到最优。

## 同名异义：blockDim

这是迁移时最容易踩的坑：

| 场景 | `blockDim` 含义 |
|---|---|
| 910B SIMD | 启动多少个 AI Core（融合算子按组合数） |
| 950 SIMT | 线程块里的线程数（与逐线程索引配套） |

同一个词在两套文档里都出现，含义不同。写 950 SIMT 代码时，先确认当前 API 的 `blockDim` 是“核数”还是“线程数”，不要把 910B 的配核经验直接套过去。

## 怎么选

- **规整的逐元素/矩阵运算**：SIMD 足够，tiling 和双缓冲的收益通常大于改 SIMT。
- **分支多、访存不规则**：SIMT 的线程级并行更容易表达，但要注意线程束发散和合并访存。
- **已有 910B 算子**：先按 SIMD 迁移到 950，确认功能正确，再评估是否值得改 SIMT；不要一上来重写。

## 相关链接

- [Vector 计算单元](/npu-glossary/device-hardware/vector-unit)
- [AIC/AIV](/npu-glossary/device-hardware/aic-aiv)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- [Ascend C](/npu-glossary/device-software/ascend-c)
- [Tiling 分块](/npu-glossary/device-software/tiling)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
