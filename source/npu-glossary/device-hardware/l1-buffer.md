# 什么是 L1 Buffer？

L1 Buffer 是 AI Core 内服务 Cube 的通用中转存储：数据从 GM 搬进来先放 L1，再按分形块搬到 L0A/L0B。它**不是** Unified Buffer (UB)，两者是独立的物理存储。

## 容量

| 芯片 | L1 容量 | UB 容量（对比） |
|---|---:|---:|
| Ascend 910A | 1 MB | 256 KB |
| Ascend 910B | 512 KB | 192 KB |

310/310P 的 L1 容量未在公开架构文档中给出；950/960 未公开。不要把 L1 和 UB 的容量混着引用——这是旧版文档里最常见的错误之一。

## 数据流

```text
GM ──MTE2──▶ L1 ──MTE1──▶ L0A/L0B
 │             ▲
 └──MTE2──▶ UB └──MTE3── UB / GM
```

- **搬入**：MTE2 把 GM 数据搬到 L1（Cube 路径）或 UB（Vector 路径）。
- **L1 → L0**：MTE1 按 16×16 分形搬到 L0A/L0B。
- **L1 → UB**：MTE1 在耦合架构（如 910A）上支持；910B 的 AIC/AIV 分离，跨核要走 L2。
- **搬出**：MTE3 支持 UB → L1、L1 → GM。

## 编程方式

L1 在 Ascend C 里用 `TPosition::A1` 表示：

```cpp
// 骨架：GM → L1
LocalTensor<half> l1 = l1Queue.AllocTensor<half>();
DataCopy(l1, gm[offset], tileLen);
l1Queue.EnQue(l1);
```

L1 没有自动替换策略，不是 CPU 那种 cache；开多大、放什么、什么时候覆盖，都由程序决定。`Matmul` 高阶接口会在内部使用 L1，业务代码一般不需要直接申请 L1。

## 性能要点

- **L1 容量决定单次搬入的块大小**：块太大放不下，块太小搬运次数多。
- **L1 与 UB 分工**：Cube 的输入走 L1，Vector 的工作区走 UB；不要试图让 Vector 直接读 L1。
- **对齐**：L1 访问按 32 字节对齐；L0 按 512 字节对齐，搬运参数要满足。
- **双缓冲**：L1 通常开两块做 ping-pong，和 L0 的双缓冲一起构成 Cube 的流水。

## 950 系列

950 的 L1 容量和层级组织未公开。迁移 910B 算子时，不能假设 L1 还是 512 KB，必须用平台信息接口查询实际容量。

## 相关链接

- [L0 Buffer](/npu-glossary/device-hardware/l0-buffer)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)

## 参考

- 华为 CANN《存储单元》（MTE 1/2/3、UB/L1/L0 的分工）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
