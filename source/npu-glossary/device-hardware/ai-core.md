# 什么是 AI Core？

AI Core 是昇腾 NPU 执行算子计算的基本单元（见 [达芬奇架构](/npu-glossary/device-hardware/davinci-architecture)）。一个芯片由多个 AI Core 组成，每个 AI Core 内部有 Cube、Vector、Scalar 三类计算单元，以及 L0/L1/UB 等片上存储和 MTE 搬运引擎。

![AI Core 数据通路](npu-ai-core.svg)

> 图中容量按 910A / 910B 顺序标注；910B 起 AIC/AIV 分离，AIV 通过 L2 交互。

## 内部组成

| 部件 | 作用 |
|---|---|
| Cube | 矩阵乘加，算力的主要来源 |
| Vector | 逐元素/向量运算 |
| Scalar | 控制流、地址计算、流水同步 |
| L1 Buffer | Cube 的输入中转 |
| L0A / L0B / L0C | Cube 的左右矩阵输入与结果累加 |
| Unified Buffer (UB) | Vector/Scalar 的工作区 |
| MTE1 / MTE2 / MTE3 | 三条搬运流水 |
| BIU | 与片上网络/L2 的接口 |

## 芯片级规模

| 芯片 | AI Core 规模 | FP16 算力 |
|---|---|---:|
| Ascend 310 | 2（公开资料） | 8–11 TFLOPS |
| Ascend 910A | 32 | 256 TFLOPS |
| Ascend 910B1 | 24 个 AIC + 48 个 AIV（公开资料） | 414 TFLOPS |
| Ascend 910B3 | 20 个 AIC + 40 个 AIV（公开资料） | 313 TFLOPS |
| Ascend 910C | 约 40–48 个 AIC（双 die，公开报道） | 约 800 TFLOPS |
| Ascend 950PR / 950DT | 未公开 | FP8 1 PFLOPS（整芯片） |

从 910B 开始，Cube 核（AIC）和 Vector 核（AIV）分离部署，AIV 数量约为 AIC 的 2 倍；两者之间没有直连数据通道，数据交互经过 L2。`block_dim` 不能一概按 AIV 配：纯 Vector 算子按 AIV 数、纯 Cube 算子按 AIC 数、Cube/Vector 融合算子按“AIC + 2×AIV”的组合数（910B1 为 24）。

## 数据通路

Cube 和 Vector 走两条不同的搬运路径：

```text
Cube:   GM → L2 → L1 → L0A/L0B → Cube → L0C → Fixpipe → GM（950 起可到 UB）
Vector: GM → L2 → UB → Vector → UB → GM
```

- Cube 的输入不走 UB；`MatMul(ubA, ubB, ...)` 这种写法是错的。
- Vector 的输入输出都在 UB；UB 和 L1 是两块独立存储，不能混用。
- 搬运由 MTE2（搬入）和 MTE3（搬出）执行，MTE1 负责 L1→L0。

## 编程模型

Ascend C 的典型结构：

```cpp
extern "C" __global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y)
{
    // 1. 用 TPipe/TQue 申请 UB 缓冲区
    // 2. DataCopy 搬入
    // 3. Vector 或 Matmul 计算
    // 4. DataCopy 搬出
}
```

具体写法见 [Ascend C](/npu-glossary/device-software/ascend-c)。矩阵乘建议直接用 `AscendC::Matmul`，不要手写 L0 搬运。

## 性能要点

- **算力不是唯一瓶颈**：Cube 利用率受 tiling、L0C 容量、双缓冲影响；Vector 算子通常受 UB 带宽和指令发射率限制。
- **少做 Scalar 工作**：循环内的地址计算、分支会增加 Scalar 流水压力。
- **避免 UB 溢出**：910B 单核 UB 只有 192 KB，双缓冲会让可用空间再减半。
- **按算子类型配核**：纯 Vector 用 AIV 数、纯 Cube 用 AIC 数、融合算子用组合数；超过物理核数不会带来更多并行。

## 相关链接

- [达芬奇架构](/npu-glossary/device-hardware/davinci-architecture)
- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [Vector 计算单元](/npu-glossary/device-hardware/vector-unit)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [AI Core 架构演进](/npu-glossary/device-hardware/ai-core-evolution)

## 参考

- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
