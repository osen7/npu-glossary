# 什么是 AscendCL？

AscendCL（Ascend Computing Language）是 CANN 提供的主机侧 C/C++ API，用来管理设备、上下文、流、内存、模型和算子执行。它相当于昇腾的“运行时 API 层”，向上被框架/GE 调用，向下落到 Runtime 和驱动。

## 对象模型

| 对象 | 作用 | 典型 API |
|---|---|---|
| Device | 物理/逻辑设备 | `aclrtSetDevice`、`aclrtResetDevice` |
| Context | 设备上的执行上下文 | `aclrtCreateContext`、`aclrtDestroyContext` |
| Stream | 异步任务队列 | `aclrtCreateStream`、`aclrtSynchronizeStream` |
| Event | 流间/流内同步 | `aclrtCreateEvent`、`aclrtRecordEvent`、`aclrtStreamWaitEvent` |
| Memory | device 内存 | `aclrtMalloc`、`aclrtFree`、`aclrtMemcpy` |
| Model | 离线模型（om） | `aclmdlLoadFromFile`、`aclmdlExecute` |
| Kernel | 单算子执行 | `aclrtLaunchKernel`（版本相关） |

## 最小流程

```c
#include "acl/acl.h"

aclInit(NULL);
aclrtSetDevice(0);

aclrtStream stream;
aclrtCreateStream(&stream);

void *devPtr = NULL;
aclrtMalloc(&devPtr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(devPtr, bytes, hostPtr, bytes, ACL_MEMCPY_HOST_TO_DEVICE);

// 方式一：执行离线模型
// aclmdlExecute(modelId, inputDataset, outputDataset);

// 方式二：下发单算子 kernel（接口随版本变化）
// aclrtLaunchKernel(funcHandle, blockDim, l2ctrl, stream, args, argsSize, NULL, NULL);

aclrtSynchronizeStream(stream);

aclrtFree(devPtr);
aclrtDestroyStream(stream);
aclrtResetDevice(0);
aclFinalize();
```

这是**流程示意**：错误码检查、`aclmdlCreateDesc`/`aclmdlDataset` 的创建、kernel 参数打包都省略了，不能直接编译。

## 同步与异步

- `aclrtMemcpy` 默认同步；带 `Async` 的版本按 stream 异步。
- `aclrtSynchronizeStream(stream)` 等整个流完成；`aclrtSynchronizeDevice()` 等所有流。
- 频繁同步会毁掉流水线；能用 event 就用 event，不要每步都 synchronize。
- 主机内存建议用 pinned memory（`aclrtMallocHost`）提高 H2D/D2H 带宽。

## 性能要点

1. **多流并发**：不同 stream 的 kernel 可以重叠，但要注意依赖和资源竞争。
2. **批量下发**：小算子逐个下发会被主机/驱动开销拖死，优先融合或批量。
3. **内存复用**：频繁 `aclrtMalloc/Free` 会产生碎片和同步开销，用内存池/预分配。
4. **避免 D2H 回读**：训练/推理循环里不要每步把 loss/输出拷回主机。
5. **测量**：用 msprof 看 stream 利用率、H2D/D2H 带宽、kernel 间隔。

## 与 CUDA Runtime 的差异

- 对象模型相似（device/context/stream/event），但 API 名称、错误码、内存类型不同。
- AscendCL 的模型加载（om）是昇腾特有的一层；CUDA 没有对应的“离线模型”概念。
- 昇腾的 kernel 启动接口和参数打包方式与 CUDA `<<<>>>` 不同，不能照搬。

## 950 系列

950 的 AscendCL 接口以 CANN 9.x 文档为准；旧代码要检查 kernel launch、内存类型、低精度数据格式相关接口是否变化。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [Ascend C](/npu-glossary/device-software/ascend-c)
- 华为 CANN 文档：<https://www.hiascend.com/document>
