# 什么是 NPU 存储层次？

昇腾 NPU 的存储层次是「GM/HBM → L2 → L1 或 UB → L0」的多级结构：越靠近计算单元容量越小、带宽越高。按管理方式分：L1/UB/L0 是程序员用 `DataCopy`、`LoadData` 显式搬运的便签纸；L2 是硬件自动缓存、不能直接申请的缓存；GM 在片外，只能靠 DMA 读写。

![NPU 存储层次](npu-memory-hierarchy.svg)

> L1 与 UB 是两块独立存储；Cube 走 GM → L2 → L1 → L0，Vector 走 GM → L2 → UB。

## 层级总览

| 层级 | 作用 | 谁在用 | Ascend C 标记 |
|---|---|---|---|
| GM（[HBM](/npu-glossary/device-hardware/hbm) / LPDDR4X） | 全局张量、权重、激活 | 所有 AI Core | `TPosition::GM` |
| [L2](/npu-glossary/device-hardware/l2-buffer) | 多核共享缓存，缓存 GM | 硬件自动 | 无（不可直接申请） |
| [L1](/npu-glossary/device-hardware/l1-buffer) | Cube 输入中转 | Cube 路径 | `TPosition::A1` |
| [UB](/npu-glossary/device-hardware/unified-buffer) | Vector/Scalar 工作区 | Vector 路径 | `VECIN` / `VECOUT` / `VECCALC` |
| [L0A / L0B](/npu-glossary/device-hardware/l0-buffer) | Cube 左/右矩阵输入 | Cube | `A2` / `B2` |
| L0C | Cube 结果与累加器 | Cube | `CO1` |

从访问代价看，这条链是单调的：L0 最靠近 Cube、延迟最低；L1/UB 次之；L2 全芯片共享，命中时仍远快于 HBM；GM 在片外，一次往返的延迟和带宽都最贵。厂商没有公开逐级带宽数字，所以不要给 L1/UB/L2 编一个「XX TB/s」——能确定的是层级次序，不是具体数值。按可见范围分则是两类：GM 与 L2 全芯片共享，L1/UB/L0 按核私有；私有存储没法跨核直接用，这正是 910B 上 AIC 与 AIV 必须经 L2 交换的根本原因。

## 两条路径

[达芬奇架构](/npu-glossary/device-hardware/davinci-architecture) 里 Cube 和 Vector 各走一条，共用 GM 与 L2，但中间层不交叉：

```text
Cube：   HBM ─▶ L2 ─MTE2─▶ L1 ─MTE1─▶ L0A/L0B ─▶ Cube ─▶ L0C ─Fixpipe─▶ GM
Vector： HBM ─▶ L2 ─MTE2─▶ UB ─▶ Vector ─MTE3─▶ GM
跨核：   AIC ─Fixpipe─▶ GM（经 L2 缓存） ─MTE2─▶ AIV 的 UB   （910B 起，两类核无直连）
```

三条容易记错的边界：Cube 的输入**不走 UB**；UB **不是 L1**；L0 **不直连 GM**，进出都要经过 L1 或 [Fixpipe](/npu-glossary/device-hardware/fixpipe)。

## 910A 与 910B 的差异

| 存储 | 910A | 910B | 变化 |
|---|---:|---:|---|
| L2 | 32 MB | 192 MB | 放大 6 倍 |
| L1 | 1 MB | 512 KB | 减半 |
| UB | 256 KB | 192 KB | 缩小 |
| L0A / L0B | 64 / 64 KB | 64 / 64 KB | 不变 |
| L0C | 256 KB | 128 KB | 减半 |

两代的取舍方向相反：910A 把单核存储做大（L1 1 MB、UB 256 KB、L0C 256 KB），910B 缩小单核存储、把 L2 从 32 MB 拉到 192 MB，用更大的共享缓存吸收 AIC/AIV 分离带来的跨核流量。容量数字的口径见 [芯片规格总表](/npu-glossary/specs)；310 的 L2 为 8 MB（公开资料），310P 未确认，其余容量未完整披露。

## 容量如何决定 tiling

以 910B 的 L0C 为例，FP32 累加要求：

```text
baseM × baseN × 4 B ≤ 128 KB   →   baseM × baseN ≤ 32768
```

所以 128×256 或 256×128 是常见上限，再大就要把 C 矩阵切块、分多次累加或分多次写出。

UB 的算法同理：192 KB 开双缓冲后每块约 96 KB，FP16 元素 2 字节，一块最多装约 4.9 万个元素。这只是理论上限，实际还要扣掉框架预留（见 [统一缓冲区](/npu-glossary/device-hardware/unified-buffer)，实际可用略小于 192 KB）和 32 B 对齐，不能拿 192 KB 直接除以元素大小当 `tileLength`。

## 显式管理

Ascend C 用 `TPipe` 统一管理片上内存，用 `TQue`（带同步的队列）和 `TBuf`（裸 buffer）申请：

```cpp
#include "kernel_operator.h"
using namespace AscendC;

// 骨架：xGm（GM 上的输入）、offset、tileBytes、tileLen 由 tiling 与 kernel 参数给出，
// 这里省略其定义，不能直接编译
TPipe pipe;
TQue<TPosition::VECIN, 1> inQue;      // UB 队列，分配 2 块即双缓冲
TBuf<TPosition::VECCALC> tmpBuf;      // UB 临时区

pipe.InitBuffer(inQue, 2, tileBytes);
pipe.InitBuffer(tmpBuf, tileBytes);

LocalTensor<half> x = inQue.AllocTensor<half>();
DataCopy(x, xGm[offset], tileLen);    // GM → L2 → UB，MTE2
inQue.EnQue(x);                        // 框架插入 MTE2 → V 的同步
```

要点只有三条：**队列里放 2 块就是双缓冲，可用容量减半**；**没有自动替换**，覆盖时机由 `EnQue`/`DeQue` 和 `FreeTensor` 决定；**容量倒推 tiling**，先算 UB/L0C 放得下多大的块，再决定搬运次数。

和 GPU 最大的差别也在这里：GPU 的 L1/L2 有硬件替换策略，容量不够只会变慢；shared memory 和昇腾的 UB 一样是程序员显式管理的 scratchpad，差别在于 CUDA 允许完全不用 shared memory 仍然算对（只是慢），而昇腾的 L1/UB/L0 是流水上绕不开的一环，放不下就是放不下，越界就是算错。好处是延迟可预测、流水可以手工排；代价是 tiling、双缓冲、同步都得自己写。

950 的 L1/UB/L0/L2 容量均未公开，公开资料只提到访存粒度从 512 B 细化到 128 B；迁移 910B 算子时必须查平台信息，不能沿用 192 KB / 128 KB 这套参数。

## 相关链接

- [L0 Buffer](/npu-glossary/device-hardware/l0-buffer)
- [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)
- [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [芯片规格总表](/npu-glossary/specs)
- CANN 基本架构（UB 192 KB / L1 512 KB / L0C 128 KB）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
