# 什么是 AIC 与 AIV？

AIC（Cube 核）与 AIV（Vector 核）是 910B 起昇腾把矩阵计算和向量计算拆到两类独立 [AI Core](/npu-glossary/device-hardware/ai-core) 上的部署方式：AIC 只保留 [Cube 计算单元](/npu-glossary/device-hardware/cube-unit) 一条计算通路，AIV 只保留 [Vector 计算单元](/npu-glossary/device-hardware/vector-unit) 一条，两者没有直连数据通道，中间数据落到 GM，由 [L2](/npu-glossary/device-hardware/l2-buffer) 缓存吸收往返。

![910A 与 910B 的架构差异](npu-aic-aiv.svg)

> 910A 的 Cube/Vector 在同一核内；910B 拆成 AIC/AIV，跨核交付经 GM/L2。

## 从耦合到分离

910A 的一个 AI Core 里同时有 Cube、Vector、Scalar 三类单元，L1 与 [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer) 都在同一个核内，[MTE1](/npu-glossary/device-hardware/mte) 可以在 L1 和 UB 之间倒手——这是**耦合架构**。910B 把两类计算拆成两类核，各自只留自己需要的存储：

| | 910A（耦合） | 910B（分离） |
|---|---|---|
| 一个 AI Core 内 | Cube + Vector + Scalar | AIC：Cube + Scalar；AIV：Vector + Scalar |
| 单核存储 | L1 1 MB、UB 256 KB、L0C 256 KB | AIC：L1 512 KB、L0A/L0B 各 64 KB、L0C 128 KB；AIV：UB 192 KB |
| 核的数量关系 | 32 个同构核 | AIV 为 AIC 的 2 倍（910B1 24 + 48，910B3 20 + 40） |
| 跨单元数据 | L1 ↔ UB 由 MTE1 搬 | 只能经 GM（L2 缓存） |

公开资料没有说明这次拆分的设计动机，只给得出结果：两类核可以按不同配比堆数量（AIV 是 AIC 的两倍），代价是原本核内一次 MTE1 搬运就能完成的 Cube → Vector 交付，变成一次经 GM/L2 的往返。910C 是两颗 910B die 封装，AIC 为 40–48、AIV 为 80–96（公开报道），配比仍是 1:2。单核存储并没有变大——910B 把 L1 从 1 MB 缩到 512 KB、UB 从 256 KB 缩到 192 KB、L0C 从 256 KB 缩到 128 KB，把容量集中到 192 MB 的 L2 上。

## 交互只能走 GM

AIC 算完的结果在 L0C 里，910B 的 [Fixpipe](/npu-glossary/device-hardware/fixpipe) 只能把它搬到 GM（950 起另有 L0C → UB）。AIC 侧没有 AIV 那块 UB，所以跨核交付必须先落 GM，再由 AIV 用 `DataCopy`（MTE2）搬进自己的 UB。这条路径上的 GM 读写通常命中 L2：

```text
AIC:  L0C ──Fixpipe──▶ GM ─┐
                           ├─ L2 缓存这一来一回
AIV:  GM ──MTE2──▶ UB ─────┘
```

- 910B 的 L2 是 192 MB，910A 只有 32 MB；跨核往返尽量命中 L2，而不是真的读写 HBM。
- 切分数据时让 AIC 与 AIV 处理相邻 tile，中间结果才有机会留在 L2；两类核各算远隔的数据，命中率会掉下去。
- 不要假设存在「AIC 直写 AIV 的 UB」的通路：公开架构资料里没有这条通道。

## 编程：block_dim 按启动类型定

`block_dim` 是 host 侧下发的核数，语义取决于 kernel 类型。CANN 的 `KERNEL_TYPE_MIX_AIC_1_2`（Cube/Vector 融合算子）下，`block_dim` 指 **AIC 数**，AIV 由运行时按 1:2 展开：host 设 10 会启动 10 个 AIC + 20 个 AIV。按 AIV 数配会超发——910B1 设 48，会要 48 个 AIC + 96 个 AIV，超过物理核数。只有纯 Vector 启动模式才按 AIV 数配（910B1 为 48，910B3 为 40）。这一语义出自 CANN《Ascend C 算子开发指南》的 `KERNEL_TYPE_MIX_AIC_1_2` 一节，配核前先确认 kernel 类型。

```cpp
extern "C" __global__ __aicore__ void mixed_kernel(GM_ADDR x, GM_ADDR y)
{
    // 骨架：省略 tiling、队列初始化、事件与尾块处理，不能直接编译
    if ASCEND_IS_AIV {
        uint32_t idx = GetBlockIdx();   // 本 AIV 的编号
        // DataCopy 搬入 UB → Add/Relu → DataCopy 搬出
    }
    if ASCEND_IS_AIC {
        uint32_t idx = GetBlockIdx();   // 本 AIC 的编号，AIC 数 = block_dim
        // Matmul 从 L1/L0 取数，结果落 L0C
    }
}
```

核间同步用 `SyncAll()`，但它只保证各核到达屏障点，不保证数据可见：标量写 GM 要先调 `DataCacheCleanAndInvalid`，DMA（MTE3 或 Fixpipe）写 GM 要先等对应流水完成，再进屏障。省掉这一步，屏障之后读到的可能是旧值。

## 从 910A 迁移的注意事项

1. **核数参数要重算**：910A 是 32 个同构核；910B 融合算子按 AIC 数配（910B1 24、910B3 20），纯 Vector 按 AIV 数配（48 / 40），不是把 32 翻倍。
2. **L0C 减半**：910A 的 256 KB 变成 128 KB，FP32 累加时 `baseM × baseN` 上限从 65536 降到 32768，原 tiling 会放不下。
3. **不能再走 L1 → UB**：910A 靠 MTE1 把 L1 数据倒进 UB 给 Vector 用；910B 上这条路要改成落 GM、经 L2。
4. **并行方式变了**：910A 的 Cube 与 Vector 在同核里交替，靠 [Scalar](/npu-glossary/device-hardware/scalar-unit) 发事件；910B 是两类核各自成流水，靠核间同步与数据落盘协调。

## 950 的口径

华为未公开 950 的 AI Core 数量，也未确认 AIC/AIV 是否仍按 1:2 分离；公开材料只提到 SIMD/SIMT 双编程模式，以及 Fixpipe 新增 L0C → UB。迁移 910B 算子时不能套用 24 + 48 这套配比。

## 相关链接

- [AI Core](/npu-glossary/device-hardware/ai-core)
- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [Vector 计算单元](/npu-glossary/device-hardware/vector-unit)
- [L2 缓冲区](/npu-glossary/device-hardware/l2-buffer)
- [Fixpipe 流水](/npu-glossary/device-hardware/fixpipe)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
