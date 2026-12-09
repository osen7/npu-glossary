# 什么是统一缓冲区 (UB)？

统一缓冲区（Unified Buffer，UB）是 AI Core 内 Vector 和 Scalar 单元的工作区：Vector 的输入、输出、中间结果都放在 UB 上。它**不是 L1 Buffer**，两者是独立的物理存储。

## 容量与对齐

| 芯片 | UB 容量 | 对齐 |
|---|---:|---|
| Ascend 910A | 256 KB | 32 B |
| Ascend 910B | 192 KB | 32 B |
| Ascend 950/960 | 未公开 | 未公开 |

910B 的 UB 只有 192 KB，而且 Ascend C 框架会预留少量空间；实际可用略小于 192 KB。开双缓冲时，每个 buffer 的可用容量还要再减半。

## 数据流

```text
GM ──MTE2──▶ UB ──▶ Vector / Scalar ──▶ UB ──MTE3──▶ GM
                 ▲
                 └── MTE1（L1 → UB，仅耦合架构，如 910A）
```

- **搬入**：MTE2 从 GM 搬到 UB。
- **计算**：Vector 直接读写 UB；Scalar 用 UB 地址做控制。
- **搬出**：MTE3 从 UB 搬到 GM，或从 UB 搬到 L1。
- **L1 → UB**：仅耦合架构支持；910B 的 AIC/AIV 分离，跨核数据走 L2。

## 编程方式

UB 在 Ascend C 里用 `LocalTensor` 表示，通过 `TPipe`/`TQue` 申请：

```cpp
TPipe pipe;
TQue<TPosition::VECIN, 1> inQue;   // depth=1；双缓冲由 InitBuffer 的 num 控制
pipe.InitBuffer(inQue, 2, tileBytes);

LocalTensor<half> x = inQue.AllocTensor<half>();
DataCopy(x, xGm[offset], tileLen);
inQue.EnQue(x);
```

`TQue` 的模板参数 depth 是“连续入队次数”，与双缓冲无关，官方推荐 1；双缓冲由 `InitBuffer` 的 num 控制：num=1 单块，num=2 两块，UB 占用翻倍。

## 常见误解

- **“UB 就是 L1”**：错。L1 服务 Cube 的搬运链路，UB 服务 Vector/Scalar；容量也不同（910B：L1 512 KB，UB 192 KB）。
- **“UB 是自动缓存”**：错。UB 由程序员显式申请和搬运，没有自动替换。
- **“UB 越大越好”**：UB 容量固定，开大 tile 会挤掉双缓冲，反而降低吞吐。

## 名词冲突：UB ≠ UnifiedBus

在 950 的新闻里，`UB` 有时指华为的 **UnifiedBus（灵衢）互联协议**，不是 Unified Buffer。看到“UB 互联带宽 2 TB/s”时，说的是片间互联，不是片上缓冲区。本词典里：

- **UB / 统一缓冲区**：AI Core 内的 Vector 工作区；
- **UnifiedBus / 灵衢**：芯片间/超节点互联。

## 950 系列

950 的 UB 容量未公开。迁移 910B 算子时，必须用平台信息接口查询实际 UB 大小，不能假设还是 192 KB；同时 950 支持 FP8/FP4，同样字节数能放更多元素，tiling 需要重算。

## 相关链接

- [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)
- [Vector 计算单元](/npu-glossary/device-hardware/vector-unit)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [Ascend C](/npu-glossary/device-software/ascend-c)

## 参考

- 华为 CANN《存储单元》（MTE 1/2/3、UB/L1/L0 的分工）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
