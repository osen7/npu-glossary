# 什么是 AI Core 利用率？

AI Core 利用率回答的是“计算单元有多少时间在干活”。在 910B 上要拆成 AIC（Cube）和 AIV（Vector）两套来看，因为它们是两类独立的核；一个算子把 Cube 打满，不代表 Vector 也在忙，反之亦然。

## 忙碌不等于有用

msprof 的 timeline 里，一个核可能一直“忙”，但忙着等数据：

- **真忙**：Cube 在算矩阵乘、Vector 在执行指令；
- **假忙**：核在等 MTE2 搬入、等同步事件、等上一核的结果。

所以利用率要跟流水指标一起看：Cube 忙但 MTE2 空闲，可能是 tiling 太小；Cube 和 MTE2 都忙但吞吐低，可能是 L0C/L1 容量不够、双缓冲没开。

## 怎么采

用 msprof 打开 AI Core 和流水指标：

```bash
msprof --application="python run.py" --output=./prof_out \
       --ai-core=on --aic-metrics=PipeUtilization --sys-hardware=on
```

具体开关名和指标名随 CANN 版本变化，以所用版本的《性能调优工具用户指南》为准；不要拿某篇博客的计数器名当 API。

## 低利用率的常见原因

| 现象 | 可能原因 | 先查什么 |
|---|---|---|
| kernel 之间有大空隙 | 主机下发慢、同步过多、图被切碎 | timeline 空隙、stream 同步 |
| 尾核拖长 | 数据切分不均、M 太小 | block_dim 与尾块 |
| Cube 忙但吞吐低 | tiling 太小、L0C 放不下、双缓冲没开 | L0C 容量、baseM/baseN |
| Vector 忙但慢 | UB 不够、Cast 太多、标量开销 | UB 预算、指令类型 |
| 所有流水都低 | 带宽受限、锁竞争、通信等待 | HBM 带宽、HCCL |

## 怎么提

1. **先判断瓶颈类型**：用 [Roofline](/npu-glossary/perf/roofline-model) 看是带宽还是算力受限，再进 timeline。
2. **加大 tile**：在容量允许范围内把块调大，摊薄固定开销；同时给双缓冲留余量。
3. **开双缓冲**：把 `InitBuffer` 的 num 设为 2，让 MTE2/MTE3 与计算重叠。
4. **均衡切分**：按 AIV/AIC 的实际数量切，尾核单独处理，别让一个核吃剩余全部。
5. **减少同步**：能靠队列依赖满足的，不加 `PipeBarrier`/`SetWait`。
6. **融合**：减少 kernel 数和中间结果 HBM 往返，见 [算子融合](/npu-glossary/device-software/operator-fusion)。

不要把“利用率 80%”当目标：不同算子、不同 shape、不同代的核数都不一样；能解释清楚“哪条流水在等、为什么等”比一个百分比有用。

## 950 系列

950 的 AI Core 数量、AIC/AIV 配比未公开，SIMT 模式还引入线程级指标；910B 的“AIC/AIV 利用率”经验不能直接套。迁移时先确认 msprof 在 950 上暴露了哪些流水/线程指标，再定优化目标。

## 相关链接

- [性能瓶颈分析](/npu-glossary/perf/performance-bottleneck)
- [带宽利用率](/npu-glossary/perf/bandwidth-utilization)
- [Roofline 模型](/npu-glossary/perf/roofline-model)
- [msprof](/npu-glossary/host-software/msprof)
- [AI Core](/npu-glossary/device-hardware/ai-core)

## 参考

- CANN《性能调优工具用户指南》（msprof 采集与指标口径）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/Profiling/atlasprofiling_16_0001.html>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
