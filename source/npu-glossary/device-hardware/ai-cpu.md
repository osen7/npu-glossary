# 什么是 AI CPU？

AI CPU 是昇腾 SoC 内部的一组通用 CPU 核（昇腾 310 上是 8 个 Cortex-A55，910 系列集成多核 TaiShan），用于运行**不适合 Cube/Vector 的算子**和部分控制逻辑。它不在 AI Core 内部，也不等同于 AI Core 里的 Scalar 单元。

## 它负责什么

- **AI CPU 算子**：控制密集、动态 shape、非规则访存、部分数据预处理/后处理算子。
- **图执行中的辅助工作**：shape 推导、算子调度中的控制逻辑等。
- **与 AI Core 协作**：AI CPU 准备参数/地址，AI Core 执行密集计算；两者通过共享内存和任务队列交互。

不负责的事情也要说清楚：HCCL 集合通信由主机侧通信库和 runtime 驱动，跨片路由由互联硬件完成，不是“AI CPU 负责 HCCL 路由”。

## 与 Scalar 单元的区别

| | Scalar 单元 | AI CPU |
|---|---|---|
| 位置 | AI Core 内部 | SoC 内的通用 CPU 集群 |
| 作用 | 单个算子内的循环/分支/地址计算 | 运行独立算子、控制密集任务 |
| 编程 | Ascend C 编译器生成 | AI CPU 算子（C++）/图引擎调度 |
| 数量级 | 每个 AI Core 一个 | 数核到十几核 |

## 编程接口

主机侧通过 AscendCL/GE 提交任务，AI CPU 算子在图执行时被调度；没有一个叫 `acl.rt.launch_kernel` 的 Python API 可以直接“把任务发给 AI CPU”。常见的开发方式是：

1. 用框架（PyTorch/MindSpore）或 GE 构图；
2. 不支持的算子落到 AI CPU 算子实现；
3. 由 CANN 的图引擎决定在 AI Core 还是 AI CPU 上执行。

## 性能考量

- **细粒度算子会压垮 AI CPU**：大量小算子、频繁 shape 变化会增加调度开销，优先做算子融合。
- **动态 shape 有代价**：能静态化的 shape 尽量静态化。
- **减少主机同步**：频繁 `aclrtSynchronizeStream` 会让 AI CPU 和 AI Core 都等主机。
- **AI CPU 不适合重计算**：它的算力远低于 Cube/Vector，只适合控制类工作。

## 950 系列

华为公开的 950 资料集中在算力、内存、互联和 SIMD/SIMT 编程模型，没有披露 AI CPU 的核数或微架构；本文不推测。

## 相关链接

- [AI Core](/npu-glossary/device-hardware/ai-core)
- [Scalar 计算单元](/npu-glossary/device-hardware/scalar-unit)
- [CANN](/npu-glossary/host-software/cann)
- [AscendCL](/npu-glossary/host-software/ascendcl)

## 参考

- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 昇腾 310 产品页（渠道设备，22/16 TOPS 与 LPDDR4X 规格）：<https://www.hiascend.com/poweredbyascend/hardware/anqing>
