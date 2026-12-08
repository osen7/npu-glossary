# 什么是多 Core 并行？

多 Core 并行（Multi-Core Parallelism）是把一次计算切成若干份，分发到同一张 NPU 的多个 [AI Core](/npu-glossary/device-hardware/ai-core) 上同时执行。切分要回答三件事：切多大、每核拿哪几块、核间怎么交付。中间结果只能经 GM 交接（通常命中 L2），跨卡那一段由 [HCCL 集合通信](/npu-glossary/host-software/hccl) 接走。

## 两类核，以及 1:2 的数量关系

910B 起 AI Core 拆成 [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)：AIC 只留 [Cube 计算单元 (Cube Unit)](/npu-glossary/device-hardware/cube-unit)，AIV 只留 [Vector 计算单元 (Vector Unit)](/npu-glossary/device-hardware/vector-unit)。公开 SKU 的配比都是 1:2：

| SKU | AIC | AIV | `block_dim` 上限：纯 Vector | 纯 Cube | 融合 |
|---|---:|---:|---:|---:|---:|
| 910B1 | 24 | 48 | 48 | 24 | 24（AIC 数，AIV 按 1:2 展开） |
| 910B2 | 24 | 48 | 48 | 24 | 24 |
| 910B3 | 20 | 40 | 40 | 20 | 20 |
| 910B4 | 20 | 40 | 40 | 20 | 20 |

910B1 的 AIC 另有 25 核的说法，本表取 24（口径见[芯片规格总表](/npu-glossary/specs)）。910A 是 32 个同构核，没有 AIC/AIV 拆分；910C 为两颗 910B die 封装，公开报道 40–48 个 AIC，按 1:2 推算约 80–96 个 AIV，逐 SKU 的 AIV 数量没有单独公开；950 系列的核数与配比未公开。

## block_dim 数的是哪类核

`block_dim` 是 host 侧下发的核数，但它数哪一类核取决于 [内核 (Kernel)](/npu-glossary/device-software/kernel) 的启动类型，这是配核最容易错的一处：

- **纯 Vector**：数 AIV。按 AIC 数配，一半 Vector 核闲置。
- **纯 Cube**：数 AIC。按 AIV 数配会超发——910B1 设 48 会要 48 个 AIC。
- **Cube/Vector 融合**：数 AIC，AIV 由运行时按 1:2 展开（`KERNEL_TYPE_MIX_AIC_1_2`，host 设 10 就启 10 个 AIC + 20 个 AIV）。910B1 设 48 会要 48 AIC + 96 AIV，远超物理核数。

超过物理核数的部分不会带来额外并行，只让每个核分到更少的活。核数随 SKU 变，跨 SKU 的代码不要写死 24 或 48，用 `GetCoreNumAic()`/`GetCoreNumAiv()` 从平台信息取；三种启动类型的完整语义与示例见 [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)。

## 数据切分：按 tile，不按元素

切分的单位是 tile，不是元素——这是[分块 (Tiling)](/npu-glossary/device-software/tiling) 在 device 侧的落点。按元素均分时各核元素数相同，但起始地址不对齐（UB/L1 按 32 B）、tile 边界被切开，尾块长度也各不相同；按 tile 均分才能让各核的搬运次数和[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)节拍对齐。切完有两处尾巴，常被混为一谈：

- **尾核**：tile 总数除不尽核数时余数归谁。让最后一个核兜底，它要多算 `rem` 块（最多 `cores−1` 块，910B1 上最多 23 块），整体耗时由它决定；把余数摊给前 `rem` 个核，各核最多差一块。
- **尾块**：最后一个 tile 的有效长度不满。它影响搬运对齐与写回是否截断，与“哪个核多干”是两件事。

```cpp
// 骨架：按 tile 均分，余数摊给前 rem 个核；省略 TilingData 结构体定义与 host 侧写入，不能直接编译
uint32_t cores = GetBlockNum();            // = block_dim，host 侧已按启动类型配好
uint32_t idx   = GetBlockIdx();
uint32_t total = tilingData.totalTileNum;  // 字段名随算子工程
uint32_t base  = total / cores;
uint32_t rem   = total % cores;
uint32_t start = idx * base + (idx < rem ? idx : rem);
uint32_t count = base + (idx < rem ? 1 : 0);   // 余数摊给前 rem 个核，而不是压给最后一个核
for (uint32_t i = 0; i < count; ++i) {
    // DataCopy 搬第 start+i 块进 UB → Add/Relu → DataCopy 搬回 GM
}
```

`total < cores` 时 `base` 退化为 0，要把 `block_dim` 收敛到不超过 `total`，否则一半核启动后立刻空转。

均摊的收益可以算出来。4096×4096 的 FP16 矩阵按 256×256 切块，共 `(4096/256)² = 256` 块，在 24 个 AIC 上跑：`256 = 24×10 + 16`，兜底写法让最后一个核算 `10 + 16 = 26` 块、其余核各 10 块，整体耗时由这 26 块决定，比均摊的 10.7 块多出约 1.4 倍；摊余数写法下各核 10 或 11 块，只差一块。二维切分（先 M 后 N）还要让相邻 tile 落在同一批核上，中间结果才有机会留在 [L2 缓冲区 (L2 Buffer)](/npu-glossary/device-hardware/l2-buffer) 里，而不是真的往返 [HBM](/npu-glossary/device-hardware/hbm)。

## 核间协作只能走 GM

910B 的 [Fixpipe](/npu-glossary/device-hardware/fixpipe) 可以把 L0C 的结果搬到 GM，也可以搬到 L1；L0C → UB 自 950 起才有。AIC 侧没有 AIV 那块 [统一缓冲区 (Unified Buffer)](/npu-glossary/device-hardware/unified-buffer)，即便落到 L1 也到不了 AIV 的 UB。所以融合算子里 Cube 算完到 Vector 接手，必然是一次“落 GM、再搬进 UB”的往返，这条路径通常命中 192 MB 的 L2。

需要核间交接时才在交接点调 `SyncAll()`：它同步的是核，不是核内流水，只保证各核到达屏障点，不保证数据可见——标量写 GM 要先 `DataCacheCleanAndInvalid`，DMA 写 GM 要先等对应流水完成。该接口有软、硬两套原型，软同步要传 `gmWorkspace`/`ubWorkspace`，硬同步是否支持随产品与版本，见[同步 (Synchronization)](/npu-glossary/device-software/synchronization)。另外，公开架构资料里没有“AIC 直写 AIV 的 UB”这条通路，按有这条路来设计切分，读到的就可能是旧值。

## 跨卡那一段归 HCCL

`block_dim` 只管单卡内的核，跨卡由 rank 与通信域决定，两者是两套坐标。数据并行同步梯度走 AllReduce，张量并行多用 AllReduce/AllGather，流水并行用 Send/Recv，专家并行用 AlltoAll——都是 HCCL 的集合操作，不是“多开几个核”。带宽口径：910B 整机 8 卡 Fullmesh 双向 392 GB/s，910C 与 950DT 整机为 784 GB/s（910C 为公开报道、950DT 为华为产品文档，均为整机口径，见[芯片规格总表](/npu-glossary/specs)）。

多卡不会因为“核多了”就变快：通信量与参数量成正比，带宽不够时加卡不加速。卡间负载不均，本质上是尾核问题在跨卡尺度的复现——某张卡多算了最后一批，其余卡都在等它。

## 相关链接

- [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)
- [内核 (Kernel)](/npu-glossary/device-software/kernel)
- [分块 (Tiling)](/npu-glossary/device-software/tiling)
- [AI Core 利用率](/npu-glossary/perf/ai-core-utilization)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)

## 参考

- 华为 CANN《基本架构》（片上存储与搬运通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN《Ascend C API 参考》kernel type 取值说明（`KERNEL_TYPE_MIX_AIC_1_2` 与 `blockDim` 语义）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1beta1/API/ascendcopapi/atlasascendc_api_07_00003.html>
