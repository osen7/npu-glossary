# 什么是 CANN？

CANN（Compute Architecture for Neural Networks）是华为昇腾的异构计算软件栈，向上对接 PyTorch、MindSpore、TensorFlow 等框架，向下管理 AI Core/CPU、内存、流和集合通信。它覆盖运行时、算子库、集合通信和驱动接口，但分层和术语与通用加速栈不同。

![CANN 软件栈](npu-cann-stack.svg)

> 从框架到设备的六层，以及 ATC、编译器、HCCL、msprof、算子库/AMCT 的位置。

## 分层

```text
框架/应用：PyTorch、MindSpore、自研推理服务
              │
图引擎/算子库：GE、NN、ATB、AOE
              │
编程接口：AscendCL（ACL）
              │
运行时：Runtime（stream/event/memory/device）
              │
驱动/固件
              │
昇腾硬件（310/910B/910C/950）
```

| 组件 | 作用 |
|---|---|
| AscendCL | 主机侧 C/C++ API，管理设备、上下文、流、内存、模型和执行 |
| GE | 图引擎，负责图编译、优化、切分和执行 |
| Runtime | 流、事件、内存、设备管理 |
| HCCL | 多卡/多机集合通信 |
| 算子库 | NN、BLAS、ATB 等预置算子 |
| ATC | 模型转换工具（ONNX/Caffe/TensorFlow → om） |
| msprof | 性能分析 |
| msopgen | 算子工程生成 |

## 一次推理经过哪些层

1. 框架把模型转成图/算子；
2. GE 做图优化、算子融合、内存规划；
3. AscendCL 把任务下发到 device 的 stream；
4. Runtime 把 kernel/搬运任务排到 AI Core、AI CPU、MTE；
5. 完成后通过 stream/event 同步回主机。

## 版本

- CANN 8.x：910B/910C 的常用版本。
- CANN 9.x：延续 910B/910C 支持，并增加 950 系列、SIMD/SIMT、FP8/FP4 等新特性。
- 具体版本矩阵（芯片 × 驱动 × 框架）以华为官方发布为准；跨版本升级要先看兼容性说明。

## 常见误区

- **CANN 不是驱动**：驱动是更底层的设备管理，CANN 在其上。
- **AscendCL 不是通用 runtime 的等价物**：对象模型（device/context/stream）相似，但 API 和行为不同。
- **TBE 不是 CANN 的全部**：TBE 只是算子开发的一种方式，CANN 还包括图引擎、运行时、通信库和工具链。
- **版本必须写清楚**：同一个 API 在 CANN 8.x/9.x 之间可能变化，文档不标版本等于没写。

## 950 系列

950 需要支持该芯片的 CANN 9.x。950 的新特性（FP8/FP4、SIMD/SIMT、128 B 访存粒度、自研 HBM）都依赖新版本的编译器和运行时；用 910B 的 CANN 版本跑 950 是不行的。

## 相关链接

- [AscendCL](/npu-glossary/host-software/ascendcl)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [Ascend C](/npu-glossary/device-software/ascend-c)
- 华为 CANN 文档：<https://www.hiascend.com/document>
