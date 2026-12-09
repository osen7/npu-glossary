# 什么是带宽利用率？

带宽利用率是“实际搬了多少字节”与“这段时间内存子系统理论上能搬多少字节”的比值。它回答的是“HBM/L2 有没有被喂饱”，而不是“算力有没有用满”。在昇腾上要分开看 HBM 带宽和 L2 带宽，两者的峰值和瓶颈点不同。

## 怎么算

```text
带宽利用率 = 实际读写字节数 / (统计时间 × 峰值带宽)
```

- **实际字节数**：从 msprof 的 HBM 读写计数器拿，不要拿张量大小代替；tiling 重复读、cache 未命中都会让实际流量大于张量。
- **峰值带宽**：910B 是 1.6 TB/s，950PR 1.6 TB/s、950DT 4 TB/s（见 [芯片规格总表](/npu-glossary/specs)）。
- **统计时间**：要覆盖整个 kernel 或整个迭代，不能只截一小段。

注意峰值是理论值，实际能到的比例受访问模式、L2 命中、bank 冲突、其他核竞争影响；不要拿“利用率 90%”当硬指标。

## 什么时候看它

- **Roofline 判断为带宽受限**：见 [带宽受限](/npu-glossary/perf/memory-bound)。
- **AI Core 忙碌但吞吐低**：可能是 MTE 在等 HBM，不是 Cube 在算。
- **融合/量化后性能没涨**：确认 HBM 流量真的降了，而不是只换了 dtype。

## 低利用率的常见原因

| 现象 | 原因 | 优化 |
|---|---|---|
| 小颗粒搬运多 | 每次 `DataCopy` 太短，请求开销占比高 | 合并成大块，按 32 B/512 B 对齐 |
| 跨步访问 | stride 大，有效字节占比低 | 改布局/分形，连续搬 |
| L2 命中低 | 工作集远大于 192 MB，反复换入换出 | 提高复用、切分数据让相邻核共享 |
| 重复读 | tiling 让同一块数据被多次搬入 | 增大 tile、算子融合、片上复用 |
| 写放大 | 非对齐写、读改写 | `DataCopyPad`、对齐尾块 |

## 和 AI Core 利用率的关系

两者不是替代关系：

- AI Core 利用率高 + 带宽利用率低：算力受限，继续压 Cube/Vector。
- AI Core 利用率低 + 带宽利用率高：带宽受限，优化搬运/复用。
- 两者都低：可能在等同步、等通信、或 kernel 之间有气泡，先看 timeline。

## 950 系列

950 的 HBM 带宽按 SKU 差异很大（950PR 1.6 TB/s、950DT 4 TB/s），而且 950 起支持 FP8/FP4；同一算子的字节数变了，带宽利用率的分子要按新 dtype 重算，不能拿 910B 的流量直接对比。

## 相关链接

- [带宽受限](/npu-glossary/perf/memory-bound)
- [AI Core 利用率](/npu-glossary/perf/ai-core-utilization)
- [Roofline 模型](/npu-glossary/perf/roofline-model)
- [msprof](/npu-glossary/host-software/msprof)
- [HBM 高带宽内存](/npu-glossary/device-hardware/hbm)

## 参考

- CANN《性能调优工具用户指南》（msprof 采集与指标口径）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/Profiling/atlasprofiling_16_0001.html>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
