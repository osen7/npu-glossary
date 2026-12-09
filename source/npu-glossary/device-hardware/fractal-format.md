# 什么是分形格式（Zz/Zn/Nz）？

分形格式（fractal format）是昇腾把矩阵按 16×k0 切成小方块、再把块内元素连续存放的数据布局，目的是让 [Cube 计算单元](/npu-glossary/device-hardware/cube-unit) 能用「基址 + 固定 stride」取操作数。它不是一个格式而是一族：Atlas A2 上左矩阵在 L0A 用 **Zz**、右矩阵在 L0B 用 **Zn**、结果在 L0C 用 **Nz**；950 的左矩阵改用 **Nz**。

## ND 与 NZ

- **ND**：行优先，`[M, N]`，同一行的相邻元素在内存里相邻。
- **NZ**：先按 16×16 分块、块间按列优先，再按块内索引；同一个 16×16 块的 256 个元素连续存放。

官方给的转换公式是 `(M, N) → pad → (N1, M1, M0, N0)`，其中 `N1 = N/16`、`M1 = M/16`、`M0 = N0 = 16`，也就是 `[N/16, M/16, 16, 16]`：外层先走 `N1`（列方向的分块），再走 `M1`。

```text
ND：按行连续                  NZ：先分块，块间列优先
┌──────────────┐              ┌────┬────┐
│ row 0  →     │              │B00 │B01 │   内存顺序：B00 → B10 → B01 → B11
│ row 1  →     │      ──▶     ├────┼────┤   以 2×2 个 16×16 块为例
│ ...          │              │B10 │B11 │
└──────────────┘              └────┴────┘
```

## 三种分形布局：Zz、Zn、Nz

| 布局 | 用在哪 | 块内排布 |
|---|---|---|
| Zz | A 矩阵（L0A，A2/A3） | 行优先 |
| Zn | B 矩阵（L0B，A2/A3） | 列优先，相当于 16×16 块转置后存放 |
| Nz | L1 里的输入、L0C 的结果；950 的 A 矩阵 | 行优先 |

Zn 的关键是转置：Cube 一条指令同时取 A 的一行和 B 的一列，B 在 L0B 里按列排好，硬件才能用同一套 stride 读完两块。把 A、B 的布局搞反，结果可能不报错但算错，也可能被 tiling 的形状校验直接拦下。

## 分形块的尺寸与对齐

分形块在 L0A/L0B/L1 上的高度固定 16，宽度是 `32 B / sizeof(dtype)`——每种 dtype 一个块都正好 512 B：

| dtype | k0（块宽） | 块形状 | 字节数 |
|---|---:|---|---:|
| FP16 / BF16 | 16 | 16×16 | 512 B |
| FP32 | 8 | 16×8 | 512 B |
| INT8 | 32 | 16×32 | 512 B |

L0C 是唯一的例外：固定 16×16，FP32 时一块 1024 B。对齐粒度也跟着块走：L0A/L0B 512 B、L0C 64 B、L1/UB 32 B。所以 tiling 里 `baseM`/`baseK`/`baseN` 取 16 的倍数不只是「好看」——尾块不是 16 的倍数时，要么补零让 Cube 做无效计算，要么单独走慢路径。

## Cube 与分形布局

Cube 一条指令处理 16×16×k0：从 L0A 取一个 16×16 的 A 块、从 L0B 取一个 16×16 的 B 块。以 FP16 为例，一次 4096 次乘加；FP32 的 k0 是 8（2048 次），INT8 的 k0 是 32（8192 次）。

若 L1 里是 ND，一个 16×16 子块在内存里就是 16 段、每段 16 个元素、段间隔等于整行长度：`LoadData` 没法用固定 stride 取块，只能按行逐条给描述符。所以 GM → L1 由 MTE2 直接做 ND → NZ（`Nd2NzParams`），到 L1 已经是分形；[MTE1](/npu-glossary/device-hardware/mte) 再把 L1 的 NZ 转成 L0A 的 Zz、L0B 的 Zn，它不是纯拷贝。

「分形」这个名字的来历也在这里：整个矩阵被切成许多同样大小的方块，每一块内部又是同样的 16×16 结构，自相似地重复。

## 格式转换的代价

转换不产生计算价值，只产生搬运量。工程上有三种做法：

| 做法 | 在哪转 | 代价 |
|---|---|---|
| 权重离线预转 | 模型预处理阶段 | 多存一份 NZ 权重，多一次全量读写；推理时零开销 |
| 搬入时在线转 | MTE2 搬运过程中 | 不额外占 GM，但转换吃 MTE2 带宽，参数复杂、尾块要单独处理 |
| 先搬 UB 再用 Vector 转 | UB 里做重排 | 多一次 UB 往返和一次 `DataCopy`，只在没有硬件转换路径时用 |

在线转换用 `DataCopy` 的 ND → NZ 重载，参数结构体是 `Nd2NzParams`：

```cpp
// 骨架：省略 tiling、尾块与地址计算，不能直接编译；
// dstNzC0Stride / dstNzNStride 的单位是 CO_SIZE（32 B），不是分形块的 512 B
Nd2NzParams p;
p.ndNum = 1;              // 连续 ND 矩阵个数
p.nValue = tileM;         // 本次搬运行数
p.dValue = tileK;         // 每行元素数
p.srcDValue = K;          // 源矩阵整行长度（元素）
p.srcNdMatrixStride = 0;  // 多矩阵时相邻矩阵的间隔
// p.dstNzC0Stride / p.dstNzNStride 按目标 NZ 布局换算，单位 32 B

DataCopy(l1Dst, aGm[offset], p);   // ND → NZ，由 MTE2 执行
```

结论是：**每多转一次，就多一遍读写**。实践里权重离线转一次、激活在线转，并尽量让转好的 NZ 数据在 [L2](/npu-glossary/device-hardware/l2-buffer) 里被复用；对 910B 的 192 MB L2 来说，一层权重转完就丢是最亏的用法。950 的分形仍是 16×k0（k0 随 dtype 变），公开资料没有给的是每核吞吐、微架构实现和具体频率，这些要查对应 CANN 版本与平台信息。

## 相关链接

- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [L0 Buffer](/npu-glossary/device-hardware/l0-buffer)
- [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [存储层次](/npu-glossary/device-hardware/memory-hierarchy)

## 参考

- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
