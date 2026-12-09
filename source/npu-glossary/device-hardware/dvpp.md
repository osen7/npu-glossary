# 什么是 DVPP？

DVPP（Digital Vision Pre-Processing，数字视觉预处理）是昇腾 310/310P 这类边缘/推理 SoC 上的图像视频硬件模块，负责解码、编码、缩放、裁剪、色域转换等“喂给 AI Core 之前”的处理。它不在 AI Core 内部，也不是通用 CPU 的软件库。

## 它做什么

| 功能 | 典型输入 → 输出 | 用途 |
|---|---|---|
| 视频解码 | H.264/H.265 码流 → YUV | 摄像头/视频流接入 |
| 视频编码 | YUV → H.264/H.265 | 推理结果回传 |
| 图片解码 | JPEG → YUV/RGB | 图片推理 |
| 缩放/裁剪 | YUV/RGB → 目标尺寸 | 对齐模型输入 |
| 色域转换 | YUV ↔ RGB | 前后处理 |

这些操作是固定功能硬件，功耗和吞吐都比在 AI Core/CPU 上做更划算；但可编程性低，只支持有限的格式和尺寸。

## 在流水中的位置

```text
摄像头/文件 → DVPP 解码 → DVPP 缩放/裁剪 → AI Core 推理 → DVPP 编码/回写
```

310 可以在没有独立主机的情况下独立接一路视频跑完推理，DVPP 和 AI CPU 是关键：DVPP 把视频流变成模型输入，AI CPU 处理 NMS、动态 shape 之类的非规整逻辑，AI Core 只做规整的卷积/矩阵乘。

## 编程接口

主机侧通过 AscendCL 的 DVPP 接口操作，常见的有：

- `acldvppMalloc` / `acldvppFree`：DVPP 用的 device 内存；
- `acldvppCreateChannel` / `acldvppDestroyChannel`：创建/销毁 DVPP 通道；
- `acldvppJpegDecodeAsync`：JPEG 解码；
- `acldvppVpcResizeAsync` / `acldvppVpcCropAsync`：缩放/裁剪；
- `acldvppCreatePicDesc` / `acldvppSetPicDescData`：描述图片的内存、宽高、格式。

这些接口是异步的，结果要在 stream 上同步后再交给 AI Core；具体参数和格式支持随 CANN 版本变化，以对应版本的《DVPP API 参考》为准。

## 310/310P 与 910 的差异

- 310/310P：DVPP 是标配，面向摄像头、边缘盒子、视频解析卡。
- 910：公开框图以 AI Core、AI CPU、HBM、HCCS 为主，DVPP 是否集成未公开；不要因为 310 有 DVPP 就假设 910 也有。
- 950：公开材料没有披露 DVPP，本文不推测。

## 性能要点

- **格式对齐**：DVPP 输出格式（YUV420SP、RGB888 等）要和模型输入一致，否则还要一次转换。
- **尺寸对齐**：缩放后的宽高尽量是 16 的倍数，减少 AI Core 的尾块补零。
- **通道数**：多路视频要规划 DVPP 通道和内存，通道不够会串行。
- **同步**：DVPP 异步任务和推理任务在同一 stream 上排队，别在中间插不必要的同步。

## 相关链接

- [NPU SoC](/npu-glossary/device-hardware/npu-soc)
- [AI CPU](/npu-glossary/device-hardware/ai-cpu)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [CANN](/npu-glossary/host-software/cann)

## 参考

- Atlas 300I Pro 产品页（310P，140 TOPS / 70 TFLOPS / 24 GB）：<https://www.hiascend.com/hardware/accelerator-card?tag=300I-Pro>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
