# 什么是 UnifiedBus（灵衢）？

UnifiedBus（中文名“灵衢”）是华为面向超节点的芯片间/机柜级互联协议，目标是让多张 NPU 像一台机器一样共享内存和通信。它和节点内的 HCCS、跨节点的 RoCE 不在一个层级，也不是片上缓冲区 UB。

## 三种互联的分工

| 名字 | 范围 | 作用 |
|---|---|---|
| HCCS | 节点内 | CPU–NPU、NPU–NPU 的缓存一致性互联 |
| RoCE | 节点间 | 跨机 RDMA，HCCL 的跨机路径 |
| UnifiedBus / 灵衢 | 机柜/超节点 | 更大规模的统一互联，支撑超节点统一编址 |

950 的芯片级片间互联带宽为 2 TB/s，960 为 2.2 TB/s，970 为 4.4 TB/s（见 [芯片规格总表](/npu-glossary/specs)）。这些数字和“整机 8 卡 Fullmesh 的 392/784 GB/s”不是同一口径：前者是芯片级互联，后者是整机聚合，不能互相换算。

## 和 UB 的区别

在 950 的新闻里经常看到“UB 带宽 2 TB/s”。这里的 UB 指 **UnifiedBus**，不是 [统一缓冲区 (Unified Buffer)](/npu-glossary/device-hardware/unified-buffer)。两者缩写相同、层级完全不同：

- **Unified Buffer**：AI Core 内、Vector/Scalar 用的片上 SRAM，910B 是 192 KB；
- **UnifiedBus**：芯片外、机柜级的互联协议，950 是 2 TB/s。

把“UB 2 TB/s”当成片上缓冲区带宽，会得出完全错误的容量/带宽结论。

## 超节点

华为同时推 Atlas 950 SuperPoD 超节点路线（8192 卡级别，2026 Q4），用系统级互联弥补单芯片差距。超节点的总算力/内存口径复杂，本文不把“8192 卡 × 单卡算力”直接相乘；具体数字以华为发布为准，厂商没有公开的项写“未公开”。

## 对开发者的影响

- **集合通信**：HCCL 会按拓扑选择 HCCS/RoCE/UnifiedBus 路径；跨超节点的通信仍然是瓶颈，不能假设“互联带宽大 = AllReduce 免费”。
- **统一编址**：超节点统一编址会改变内存语义和地址空间；写多卡程序时要确认当前 CANN 版本是否暴露了对应接口。
- **迁移**：910B 的 HCCS/RoCE 经验不能直接套到 950 的 UnifiedBus；拓扑、带宽、延迟都要重新测。

## 相关链接

- [HCCS 片间互联](/npu-glossary/device-hardware/hccs)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
