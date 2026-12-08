# README

```text
 ███╗   ██╗██████╗ ██╗   ██╗
 ████╗  ██║██╔══██╗██║   ██║
 ██╔██╗ ██║██████╔╝██║   ██║
 ██║╚██╗██║██╔═══╝ ██║   ██║
 ██║ ╚████║██║     ╚██████╔╝
 ╚═╝  ╚═══╝╚═╝      ╚═════╝
        GLOSSARY
```

我们写这份术语表，是因为昇腾的资料分散在 CANN 文档、芯片规格、算子开发指南和全联接大会路线图里：查一个“UB 到底多大”，可能要在三份文档之间来回跳；看一个“MTE2 是什么”，很容易被中文博客里的错误定义带偏。

这份词典想做的，是把 **硬件层次 → 软件栈 → 性能指标** 串成一条线：从 [达芬奇架构](/npu-glossary/device-hardware/davinci-architecture) 的 Cube/Vector/Scalar，到 [MTE](/npu-glossary/device-hardware/mte) 的三条搬运通路，再到 [Ascend C](/npu-glossary/device-software/ascend-c) 的 TQue/流水，最后落到 [Roofline](/npu-glossary/perf/roofline-model) 和 msprof 的瓶颈判断。所有页面互相链接，可以顺着读，也可以按需跳。

## 怎么读

- **先看数字**：[芯片规格总表](/npu-glossary/specs) 是全书唯一的事实来源，310/310P/910A/910B/910C/950PR/950DT/960/970/980 的算力、内存、带宽、互联都在这里，并标明官方/公开报道/未公开。
- **硬件线**：达芬奇架构 → AI Core → Cube/Vector/Scalar → MTE → L0/L1/L2/UB → HBM → BIU。
- **软件线**：Ascend C → 算子 → Tiling → 流水线/双缓冲 → 数据搬运 → 同步。
- **主机线**：CANN → AscendCL → Runtime/Driver → HCCL → ATC/msprof。
- **性能线**：Roofline → 算术强度 → 带宽受限/算力受限 → 延迟隐藏 → 瓶颈分析。
- **关心 950**：直接看 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)，以及规格总表里的 960/970/980 路线图。

## 与 gpu-glossary 的关系

本项目的**结构、写作风格和“超文本术语表”的组织方式**参考了 [gpu-glossary](https://github.com/modal-labs/gpu-glossary) 及其中文翻译 [gpu-glossary-zh](https://github.com/miter6/gpu-glossary-zh)（MIT）。但内容不是翻译：GPU 的 SM/Warp/Tensor Core 与昇腾的 AI Core/AIC/AIV/Cube 不是一一对应，凡是不能直接类比的概念，本词典会明确写“不能硬套”，而不是换一个词继续讲。

## 版本与口径

- 当前版本：2026-12。
- **官方**：华为/CANN 文档明确给出的参数。
- **公开报道**：华为全联接大会及主流媒体报道，附日期与链接。
- **未公开**：厂商未披露，本文不填数字；950 的 AI Core 数量、L1/UB 容量、Cube 分形等都属于这一类。
- 代码示例基于 CANN 9.x 的 Ascend C 接口；标注“骨架”的示例省略了 tiling、workspace 和尾块处理，不能直接编译。

## 贡献

欢迎提交 Issue/PR 纠错或新增词条。新增前请先读 [编写规范](/npu-glossary/contributors)，至少保证：数字有出处、代码对齐官方 API、不写推测。还没写的词条在 [roadmap](/npu-glossary/roadmap) 里。

## 许可

MIT License。
