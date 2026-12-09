# 什么是 Ascend C？

Ascend C 是华为昇腾的算子开发语言/编程模型，基于 C++ 语法，提供对 AI Core 计算单元、片上存储和搬运流水的显式控制。它是 CANN 6.0 之后主推的设备侧算子开发方式。

## 在软件栈中的位置

```text
PyTorch / MindSpore / TensorFlow
              │
        算子库 / 图引擎
              │
   Ascend C 算子（本页）  ←→  TBE（存量/高层 DSL）
              │
        bisheng / ccec 编译器
              │
           AI Core
```

Ascend C 不是脚本语言，也不是通用并行编程语言的移植；它就是 C++ 加上一组 Ascend C API、编译属性和内存空间标记。

## 最小 kernel 结构

```cpp
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TILE_BYTES = 16 * 1024;

extern "C" __global__ __aicore__ void add_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t total)
{
    // 1. TPipe 管理 UB 缓冲区
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueX, inQueY;   // depth=1；num=2 才是双缓冲
    TQue<TPosition::VECOUT, 1> outQueZ;
    pipe.InitBuffer(inQueX, 2, TILE_BYTES);
    pipe.InitBuffer(inQueY, 2, TILE_BYTES);
    pipe.InitBuffer(outQueZ, 2, TILE_BYTES);

    GlobalTensor<half> xGm, yGm, zGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, total);
    yGm.SetGlobalBuffer((__gm__ half*)y, total);
    zGm.SetGlobalBuffer((__gm__ half*)z, total);

    // 2. 按核切分，3. 搬入-计算-搬出
    // 完整示例见 Vector 计算单元页面
}
```

`__global__` 表示 kernel 入口，`__aicore__` 表示在 AI Core 上执行；参数用 `GM_ADDR`，不是 `GlobalTensor`。这两点是新手最容易写错的。

## 内存空间

| Ascend C 标记 | 对应存储 | 用途 |
|---|---|---|
| `TPosition::GM` | HBM | 全局张量 |
| `TPosition::VECIN` / `VECOUT` | UB | Vector 输入/输出队列 |
| `TPosition::VECCALC` | UB | 临时计算 buffer |
| `TPosition::A1` | L1 | Cube 输入中转 |
| `TPosition::A2` / `B2` | L0A / L0B | Cube 左右矩阵 |
| `TPosition::CO1` | L0C | Cube 结果 |
| `TPosition::CO2` | 结果 C（GM/UB 随产品） | Fixpipe 输出 |

用 `LocalTensor<T>` 表示片上存储，用 `GlobalTensor<T>` 表示 GM。不要把 `LocalTensor` 当成“任意片上指针”——它的位置由 `TQue`/`TBuf` 的分配决定。

## 搬运与同步

- **搬入**：`DataCopy(dstLocal, srcGlobal[offset], count)`，由 MTE2 执行。
- **搬出**：`DataCopy(dstGlobal[offset], srcLocal, count)`，由 MTE3 执行。
- **L1 → L0**：`LoadData`，由 MTE1 执行。
- **L0C → GM**：`Fixpipe`，由 Fixpipe 流水执行；950 起另支持 L0C → UB。

同步优先用 `TQue`：

```cpp
LocalTensor<half> x = inQueX.AllocTensor<half>();
DataCopy(x, xGm[offset], tileLen);
inQueX.EnQue(x);          // 框架插入 MTE2 → V 的同步
...
LocalTensor<half> y = inQueX.DeQue<half>();
```

手动同步才用：

```cpp
PipeBarrier<PIPE_V>();     // 同一流水内
SetFlag<HardEvent::MTE2_V>(eventId);
WaitFlag<HardEvent::MTE2_V>(eventId);
```

`barrier(PIPE_V)`、`LoadL0A`、`StoreL0C` 不是 Ascend C 的 API；`MatMul(ubC, ubA, ubB, ...)` 也是错的，Cube 的输入在 L0A/L0B。

## 矩阵乘

矩阵乘用 `Matmul` 高阶接口，由框架管理 L1/L0 搬运和双缓冲：

```cpp
using AType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;

Matmul<AType, BType, CType, BiasType> mm;
REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
mm.SetTensorA(aGm);
mm.SetTensorB(bGm);
mm.IterateAll(cGm);
```

这是骨架：tiling、workspace、bias、尾块都要按实际算子补。完整示例见 [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)。

## 编译与工程

- 编译器：`bisheng`/`ccec`（随 CANN 版本变化）。
- 算子工程：可用 `msopgen` 生成骨架，再填 kernel 和 tiling。
- 动态库：算子编译成 `.so`，由框架/GE 加载。
- 版本：代码要注明 CANN 版本；950 需要 CANN 9.x，SIMD/SIMT 相关接口以对应版本文档为准。

## 性能要点

1. **先算容量**：UB 192 KB（910B）、L0C 128 KB（910B），tiling 从容量倒推。
2. **再做双缓冲**：把 `InitBuffer` 的 num 设为 2（不是改 `TQue` 的 depth），让 MTE2/MTE3 和计算重叠。
3. **减少 Scalar 开销**：循环内少做除法/取模，地址预计算。
4. **对齐**：UB 32 B、L0 512 B，尾块单独处理。
5. **测量**：用 msprof 看 MTE2/MTE3/Vector/Cube 的忙碌与等待，不要凭感觉调。

## 相关链接

- [Vector 计算单元](/npu-glossary/device-hardware/vector-unit)
- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [CANN](/npu-glossary/host-software/cann)
- [TBE 算子开发](/npu-glossary/device-software/tbe)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
