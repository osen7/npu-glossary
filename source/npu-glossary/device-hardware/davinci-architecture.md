# 什么是达芬奇架构？

达芬奇架构（Da Vinci Architecture）是华为昇腾 NPU 的微架构名称。它的核心思想是把神经网络里的矩阵、向量、标量运算分别交给专用单元，并用显式的多级片上存储和搬运引擎把数据送到计算单元旁边。

## 三个计算单元

| 单元 | 主要工作 | 典型数据来源 |
|---|---|---|
| Cube | 矩阵乘加（GEMM/Conv 的主体） | L0A / L0B |
| Vector | 逐元素运算、激活、归一化、类型转换 | Unified Buffer (UB) |
| Scalar | 循环、分支、地址计算、流水控制 | 标量寄存器 / UB 地址 |

三者不是“CPU 核里的三个 ALU”，而是并列的硬件流水：Cube 和 Vector 可以同时工作，由 Scalar 发出的同步事件协调。

![NPU 存储层次](npu-memory-hierarchy.svg)

> L1 与 UB 是两块独立存储；Cube 走 GM → L2 → L1 → L0，Vector 走 GM → L2 → UB。

## 数据通路

```text
                    ┌──────────────── AI Core ────────────────┐
  GM / HBM ── L2 ──▶│ MTE2 ─▶ L1 ──MTE1──▶ L0A / L0B          │
                    │                         │                │
                    │                       Cube ─▶ L0C        │
                    │                         │                │
                    │                 Fixpipe ─▶ GM              │
                    │ MTE2 ─▶ UB ─▶ Vector / Scalar ◀───┘     │
                    │            │                             │
                    │          MTE3 ─▶ GM / L1                 │
                    └──────────────────────────────────────────┘
```

950 起 Fixpipe 另支持 L0C → UB，图中未展开。

两条主路径要分开记：

- **Cube 路径**：GM → L2 → L1 → L0A/L0B → Cube → L0C → Fixpipe → GM（950 起支持 L0C → UB）。
- **Vector 路径**：GM → L2 → UB → Vector → UB → GM。

把 Cube 的输入说成“UB → L0”是常见的错误：Cube 的输入缓存是 L1，L0 在 L1 和 Cube 之间。

## 存储层次

| 层级 | 910A | 910B | 可见范围 |
|---|---:|---:|---|
| L2 | 32 MB | 192 MB | 全芯片 AI Core 共享 |
| L1 | 1 MB | 512 KB | 单个 AI Core |
| UB | 256 KB | 192 KB | 单个 AI Core 的 Vector/Scalar |
| L0A / L0B / L0C | 64 KB / 64 KB / 256 KB | 64 KB / 64 KB / 128 KB | 单个 Cube |

这些存储都靠程序员显式搬运，没有 GPU 那种“自动缓存到 shared memory”的机制；好处是延迟可预测，代价是要自己写 tiling 和双缓冲。详见 [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)、[统一缓冲区](/npu-glossary/device-hardware/unified-buffer) 和 [MTE](/npu-glossary/device-hardware/mte)。

## 代际

昇腾按产品代际演进，而不是按“达芬奇 1.0/2.0/3.0”这种版本号划分：

- **310（2018）**：边缘推理 SoC，2 个 AI Core（公开资料），8–11 TFLOPS FP16。
- **910A（2019）**：32 个 AI Core，256 TFLOPS FP16，HBM2。
- **910B（2022–2023）**：AIC/AIV 分离，FP16 算力 280–414 TFLOPS（按 SKU）。
- **910C（2025）**：双 die 封装，约 800 TFLOPS FP16（公开报道）。
- **950（2026）**：SIMD/SIMT 双模式，FP8 1 PFLOPS / FP4 2 PFLOPS，自研 HBM。
- **960 / 970（2027–2028，规划）**：算力与带宽继续翻倍。

具体参数见 [AI Core 架构演进](/npu-glossary/device-hardware/ai-core-evolution) 和 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)。

## 编程模型

Ascend C 把“搬什么、什么时候算、什么时候同步”交给开发者：

1. 用 `TPipe`/`TQue` 管理 UB 上的缓冲区；
2. 用 `DataCopy` 把 GM 数据搬到 UB 或 L1；
3. 用 `Add`/`Mul` 等 Vector 接口，或 `Matmul` 接口做矩阵乘；
4. 用 `EnQue`/`DeQue` 或 `SetFlag`/`WaitFlag` 做流水同步。

示例见 [Ascend C](/npu-glossary/device-software/ascend-c)。

## 相关链接

- [AI Core](/npu-glossary/device-hardware/ai-core)
- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- 华为 CANN《存储单元》：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
