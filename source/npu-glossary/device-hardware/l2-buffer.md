# 什么是 L2 Buffer？

L2 是多个 AI Core 共享的片上缓存，位于 AI Core 和 HBM 之间。它缓存 GM 数据、汇聚各核的访存请求，也是 910B 上 AIC 与 AIV 之间交换数据的必经之路。

## 容量

| 芯片 | L2 容量 | 说明 |
|---|---:|---|
| Ascend 310 | 8 MB | 公开资料，边缘 SoC；310P 未确认 |
| Ascend 910A | 32 MB | 全芯片共享 |
| Ascend 910B | 192 MB | 全芯片共享 |
| Ascend 910C | 未公开 | 双 die 封装 |
| Ascend 950/960 | 未公开 | 公开材料未给容量 |

**910B 的 L2 是 192 MB，不是 64 MB**；也不是“每核 2 MB”。L2 是全芯片共享资源，按容量除以核数没有意义。

## 作用

1. **缓存 GM**：AI Core 通过 MTE2 读 GM 时，数据会经过 L2；命中 L2 的访问延迟和带宽都优于 HBM。
2. **核间共享**：多个 AI Core 读同一份权重/激活时，L2 可以避免重复访问 HBM。
3. **AIC/AIV 交换**：910B 的 Cube 核和 Vector 核没有直连通道，数据经 L2 中转。
4. **带宽汇聚**：L2 的聚合带宽高于 HBM，能吸收多个核的突发请求。

## 编程方式

L2 对程序员基本透明，没有“申请 L2”的 API；它由硬件自动缓存。能间接影响 L2 行为的是：

- **访问顺序**：连续、可预测的地址流更容易命中。
- **数据复用**：把多次使用的权重放在一次 kernel 调用内复用，减少 HBM 往返。
- **核间切分**：让相邻 AI Core 处理相邻数据块，提高 L2 命中率。
- **避免抖动**：工作集远大于 L2 时，缓存会频繁换入换出。

## 性能要点

- **L2 不是万能缓存**：大模型训练的工作集通常远大于 192 MB，L2 只能缓解，不能消除 HBM 瓶颈。
- **L2 带宽 > HBM 带宽**：算子设计中尽量让数据在 L2 内被多次使用。
- **跨 die 代价**：910C 是双 die，跨 die 访问的延迟/带宽与片内不同；拓扑感知的切分很重要。
- **测量**：用 msprof 看 L2 命中率、HBM 读写带宽，不要凭感觉判断。

## 950 系列

950 的 L2 容量未公开。公开信息只提到 950 的 HBM 带宽（950PR 1.6 TB/s、950DT 4 TB/s）和 2 TB/s 互联；不要拿 910B 的 192 MB 去套 950。

## 相关链接

- [HBM 高带宽内存](/npu-glossary/device-hardware/hbm)
- [BIU 总线接口单元](/npu-glossary/device-hardware/bus-interface-unit)
- [AI Core](/npu-glossary/device-hardware/ai-core)
- [Roofline 模型](/npu-glossary/perf/roofline-model)

## 参考

- 华为 CANN《存储单元》（MTE 1/2/3、UB/L1/L0 的分工）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
