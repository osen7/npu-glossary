# 什么是分块 (Tiling)？

分块（Tiling）是把大张量按片上存储容量切成小块、并决定这些块以什么顺序搬入和计算的过程；在昇腾上它是 host 侧算出来的一组参数，随 kernel 一起下发，而不是 kernel 里的一个循环。

## 为什么必须切

- **容量差几个数量级**：910B 的 HBM 是数十 GB 量级，而单核 [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer) 只有 192 KB（见[芯片规格总表](/npu-glossary/specs)）。一整块激活值放不进片上，搬运必须分次。
- **Cube 的输入还要再下一级**：[Cube 计算单元](/npu-glossary/device-hardware/cube-unit) 从 L0A/L0B 读操作数，大矩阵只能按 16×16 的分形反复"搬入—算—累加"。
- **切法决定性能与并行度**：块大小和顺序改变搬运次数、复用率，以及能不能开[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)；`blockDim` 个核各分多少数据，也是 tiling 的一部分。

## 容量约束怎么算

公式只有三条：Vector 侧 `队列数 × num × tileBytes ≤ UB`；Cube 侧 `baseM×baseN×sizeof(C) ≤ L0C`、`baseM×baseK×sizeof(A) ≤ L0A`、`baseK×baseN×sizeof(B) ≤ L0B`。三类参数各管一件事：切块尺寸（`baseM/baseN/baseK`，或 Vector 侧的 `tileBytes`）、核间划分（每核处理哪几块，多按边界前缀和切）、尾块处理（最后一块的有效长度与补值方式）。910B 上一组 FP16 输入、FP32 累加的算例：

| 项 | 计算 | 占用 | 双缓冲后 |
|---|---|---:|---|
| L0A | 128×64×2 B | 16 KB | 32 KB，L0A 装得下 |
| L0B | 64×256×2 B | 32 KB | 64 KB，正好占满 |
| L0C | 128×256×4 B | 128 KB | 已占满，没有第二份 |
| L1 | 16 KB + 32 KB | 48 KB | 96 KB，宽裕 |

这组 `baseM=128 / baseN=256 / baseK=64` 先撞的是 L0C：FP32 累加时 `baseM×baseN ≤ 32768`（128 KB ÷ 4 B），想给 L0C 留余量就把 baseN 减半。Vector 侧同样算得出来：三个 half 队列都开 num=2，`3×2×32 KB = 192 KB` 理论刚好占满，实际要留框架预留和尾块余量，落到 16–24 KB 更稳。这里的乘数是 `InitBuffer` 的 num，不是 `TQue` 的 depth。910A 与 910B 的 UB、L0C 都不同，一套 tile 不能跨代照抄。

## 从 host 到 kernel

host 侧按本次 shape 算好 tiling，写进一块 GM 空间，kernel 用宏取出来：

```cpp
extern "C" __global__ __aicore__ void matmul_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tilingGm)
{
    GET_TILING_DATA(tilingData, tilingGm);           // 结构体类型由算子工程/msopgen 生成
    TCubeTiling& tiling = tilingData.matmulTiling;   // 字段名同样来自工程模板

    using AType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using BType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;   // 无 bias 也要传

    TPipe pipe;
    Matmul<AType, BType, CType, BiasType> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
    mm.SetTensorA(aGm);
    mm.SetTensorB(bGm);
    mm.IterateAll(cGm);
}
```

*骨架：省略 `aGm`/`bGm`/`cGm` 的 `GlobalTensor` 构造、tiling 结构体定义、bias 与尾块（`SetTail`），不能直接编译；API 名称与调用顺序对齐 CANN 9.x。*

`TCubeTiling` 只是 Matmul 用的那一种 tiling 结构；Vector 算子的 tiling 通常是工程自己生成的结构体，字段名由模板决定，`.matmulTiling` 不能到处照抄。host 侧算 tiling 的输入是 shape、dtype、format 与平台核数，算完按结构体写进一块 GM；kernel 侧只读不算。tiling 是运行期数据：值变了只需重算并重新下发，不触发 kernel 重编译；只有结构体或字段变了，才要重新生成 host 侧代码并重编 kernel。

## 常见错误

- **只看 UB，不看 L0C**：Cube 算子先撞的往往是 L0C，按 UB 算出来的块一上 Cube 就超。
- **以为块越小越好**：块太小，搬运次数和每块的固定开销（指令、事件、地址计算）占比上升，吞吐反而降。
- **忽略对齐**：搬运字节数要满足 32 B（UB/L1）或 512 B（L1↔L0）的对齐，尾块单独处理，见[数据搬运 (Data Copy)](/npu-glossary/device-software/data-copy)。
- **动态 shape 只用最大档**：按最大 shape 定 tiling，小 shape 时容量和并行度都浪费；分档是常见折中。
- **以为 tiling 在 device 侧算**：切块循环在 kernel 里，但"切多大"是 host 的决策。

把这几条收在一起，tiling 是容量、对齐、并行度三者的联立解：先按 L0C 定 Cube 的 base 块，再按 UB 定 Vector 的 tile，最后用一次实测确认——参数合不合适，[msprof](/npu-glossary/host-software/msprof) 里的搬运与计算占比会直接给答案。

## 相关链接

- 下一跳：[内核 (Kernel)](/npu-glossary/device-software/kernel)
- 官方：CANN 基本架构（片上存储与搬运通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
