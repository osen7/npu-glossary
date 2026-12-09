# 什么是 Cube 计算单元？

Cube 计算单元是昇腾 AI Core 里负责矩阵乘加的硬件模块。它以 16×16×16 的“分形”（fractal）为基本计算粒度：一个 Cube 指令完成 `C = A × B + C`，其中 A、B 是 16×16 的输入块，C 是 16×16 的累加结果，共 4096 次乘加（MAC）。

## 数据从哪来

- **A 矩阵**：L0A Buffer，64 KB；
- **B 矩阵**：L0B Buffer，64 KB；
- **C 矩阵**：L0C Buffer，910A 为 256 KB，910B 为 128 KB。

Cube 不直接读 UB。正确路径是 `GM → L2 → L1 → L0A/L0B → Cube → L0C → Fixpipe → GM`（950 起另支持 L0C → UB）。L1 是 Cube 的输入中转，UB 是 Vector 的工作区，两者不能混用。

## 算力口径

| 芯片 | FP16 算力 | 说明 |
|---|---:|---|
| Ascend 310 | 8–11 TFLOPS | 整芯片，2 个 AI Core |
| Ascend 910A | 256 TFLOPS | 整芯片，32 个 AI Core |
| Ascend 910B1 | 414 TFLOPS | 整芯片，24 个 AIC |
| Ascend 910B3 | 313 TFLOPS | 整芯片，20 个 AIC |
| Ascend 950PR/DT | FP8 1 PFLOPS / FP4 2 PFLOPS | 整芯片，AI Core 数未公开 |

“单核 256 TFLOPS”“910B 单核 512 TFLOPS”都是把整芯片数字安到了单核上，属于常见误传。按 910A 计算，256 TFLOPS / 32 核 ≈ 8 TFLOPS/Core。

## 编程接口

Ascend C 用 `Matmul` 高阶接口，由框架负责 L1/L0 搬运和双缓冲；不要手写 `LoadL0A` 之类的“伪 API”。

```cpp
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

using AType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;

constexpr int32_t M = 1024;
constexpr int32_t K = 1024;
constexpr int32_t N = 1024;

extern "C" __global__ __aicore__ void matmul_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tilingGm)
{
    TPipe pipe;
    TCubeTiling tiling;   // 骨架：实际工程用 host 侧 tiling 数据填充

    GlobalTensor<half> aGm;
    GlobalTensor<half> bGm;
    GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer((__gm__ half*)a, M * K);
    bGm.SetGlobalBuffer((__gm__ half*)b, K * N);
    cGm.SetGlobalBuffer((__gm__ float*)c, M * N);

    Matmul<AType, BType, CType, BiasType> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
    mm.SetTensorA(aGm);
    mm.SetTensorB(bGm);
    mm.IterateAll(cGm);
}
```

这段是**骨架**：省略了 `GET_TILING_DATA`、workspace 大小、bias 和尾块处理，不能直接编译运行；但 API 名称和调用顺序与 CANN 9.x 的 Ascend C 一致。

## Tiling 与双缓冲

- **L0C 约束**：`baseM × baseN × sizeof(C) ≤ L0C 容量`。910B 的 L0C 是 128 KB，FP32 累加时 `baseM × baseN ≤ 32768`。
- **对齐**：M/N/K 尽量取 16 的倍数；尾块要单独处理，否则 Cube 会补零做无效计算。
- **双缓冲**：`Matmul` 会根据 tiling 自动做 L1/L0 的 ping-pong；手写流水时才需要自己开两块 buffer。
- **搬运与计算重叠**：把 K 维切块，让 MTE2 搬下一块的同时 Cube 算当前块。

## 950 系列

950PR/DT 在 Cube 侧新增 FP8、MXFP8、HiF8、MXFP4、HiF4 等低精度格式，整芯片 FP8 算力 1 PFLOPS、FP4 2 PFLOPS；AI Core 数量、Cube 分形尺寸和每核算力未公开。

## 相关链接

- [AI Core](/npu-glossary/device-hardware/ai-core)
- [L0 Buffer](/npu-glossary/device-hardware/l0-buffer)
- [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)

## 参考

- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
