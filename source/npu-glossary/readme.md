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

这份词典覆盖 69 个内容页，想做的，是把 **硬件层次 → 软件栈 → 性能指标** 串成一条线：从 [达芬奇架构](/npu-glossary/device-hardware/davinci-architecture) 的 Cube/Vector/Scalar，到 [MTE](/npu-glossary/device-hardware/mte) 的三条搬运通路，再到 [Ascend C](/npu-glossary/device-software/ascend-c) 的 TQue/流水，最后落到 [Roofline](/npu-glossary/perf/roofline-model) 和 msprof 的瓶颈判断。所有页面互相链接，可以顺着读，也可以按需跳。

## 怎么读

- **先看数字**：[芯片规格总表](/npu-glossary/specs) 是全书唯一的事实来源，310/310P/910A/910B/910C/950PR/950DT/960/970/980 的算力、内存、带宽、互联都在这里，每行标明官方/发布会/公开报道/社区整理/未公开。
- **硬件线**：达芬奇架构 → AI Core / AIC-AIV → Cube/Vector/Scalar / SIMD-SIMT → MTE / Fixpipe → L0/L1/L2/UB → HBM / HiBL-HiZQ → BIU / HCCS / UnifiedBus。
- **软件线**：Ascend C → 算子 / Kernel → Tiling → 内存管理 / 张量 → 流水线/双缓冲 → 数据搬运 / 同步 → 算子融合 / 调度。
- **主机线**：CANN → AscendCL → Runtime/Driver → HCCL → ATC / 算子库 / 编译器 / 量化 / 调试 → msprof。
- **性能线**：Roofline → 算术强度 → 带宽/算力受限 → 延迟隐藏 → 利用率 → 量化 → 访存/局部性/流水线/多核 → 瓶颈分析。
- **关心 950**：直接看 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)，以及规格总表里的 960/970/980 路线图。

## 与 gpu-glossary 的关系

本项目的**结构、写作风格和“超文本术语表”的组织方式**参考了 [gpu-glossary](https://github.com/modal-labs/gpu-glossary) 及其中文翻译 [gpu-glossary-zh](https://github.com/miter6/gpu-glossary-zh)（MIT）。但内容不是翻译：GPU 的 SM/Warp/Tensor Core 与昇腾的 AI Core/AIC/AIV/Cube 不是一一对应，凡是不能直接类比的概念，本词典会明确写“不能硬套”，而不是换一个词继续讲。

## 版本与口径

- 当前版本：2026-12。
- **官方**：华为/CANN 文档或华为产品页，链接可直接点开。
- **发布会**：华为全联接大会公布，但本文引用媒体转述，不是 datasheet。
- **公开报道**：媒体/分析文章，非华为正式规格。
- **社区整理**：伙伴/社区参数表，无单一官方来源。
- **未公开**：厂商未披露，本文不填数字；950 的 AI Core 数量、L1/UB 容量、Cube 分形等都属于这一类。
- 代码示例基于 CANN 9.x 的 Ascend C 接口；标注“骨架”的示例省略了 tiling、workspace 和尾块处理，不能直接编译。

## 贡献

欢迎提交 Issue/PR 纠错或新增词条。新增前请先读 [编写规范](/npu-glossary/contributors)，至少保证：数字有出处、代码对齐官方 API、不写推测。本阶段 roadmap 已清空，后续增补按 issue 驱动，见 [roadmap](/npu-glossary/roadmap)。

## 许可

MIT License。
