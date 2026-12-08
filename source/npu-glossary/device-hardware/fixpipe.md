# 什么是 Fixpipe 流水？

Fixpipe 是 [AI Core](/npu-glossary/device-hardware/ai-core) 里把 [Cube 计算单元](/npu-glossary/device-hardware/cube-unit) 的累加结果从 [L0C](/npu-glossary/device-hardware/l0-buffer) 搬出的独立硬件流水，流水标识为 `PIPE_FIX`。搬出的同时可以顺带做量化、类型转换和格式转换，所以它不是一条「纯搬运」流水。目的地随产品不同：910B 只能到 GM（或 L1），950PR/950DT 另支持到 [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)。

## 设计动机

- **L0C 太小**：910B 的 L0C 只有 128 KB（910A 为 256 KB），一个 tile 算完必须尽快清空，否则下一块没有地方累加。
- **L0C 里的数据不能直接用**：Cube 的累加结果是内部布局（16×16 分形）和较高精度（通常 FP32），下游的 Vector 或 GM 要的是行优先 ND 布局、FP16/BF16/INT8。若不在这里转，就得在 UB 里再写一遍 `Cast` 和重排循环。
- **它有独立流水**：Fixpipe 与 `PIPE_MTE2`、`PIPE_MTE3`、`PIPE_V` 并行——Cube 算当前块、Fixpipe 搬上一块、MTE2 搬下一块，Cube / Fixpipe / MTE2 三者可以同时在跑。

L0C 是按核计的一块累加器：Cube 每算完一个 `baseM × baseN` 的块，Fixpipe 就要把它搬走腾地方。搬得慢，Cube 就停；这也是它必须做成独立流水、而不是复用 MTE3 的原因。

```text
GM ──MTE2──▶ L1 ──MTE1──▶ L0A/L0B ──▶ Cube ──▶ L0C ──Fixpipe──▶ GM（910B）
                                                        │
                                                        ├─ 量化 / 类型 / 格式转换
                                                        └─▶ UB（950 起）
```

## 搬出时顺带做的三种转换

| 转换 | 典型方向 | 说明 |
|---|---|---|
| 量化 | FP32 → INT8 / INT16 | 带 scale 的定点化，按量化模式缩放，省掉 Vector 里的乘加 |
| 类型转换 | FP32 → FP16 / BF16 | 不带 scale 的精度收窄，用于纯精度对齐的场景 |
| 格式转换 | NZ → ND | 把分形布局还原成行优先，GM 上的下游算子才能按普通下标读 |

三件事都在搬出的路上完成，不额外占一次 UB 往返。反过来说，**不要在 Fixpipe 之后再用 Vector 手工做一遍转换**：同一个张量转两次，等于多花一遍搬运带宽。

量化的 scale 也不是 kernel 里现算的：host 侧 tiling 把每层的 scale 算好，随 `TilingData` 传进 kernel，Fixpipe 按参数执行。用 Vector 在 UB 里再乘一遍 scale，等于把已经融合的活重新拆开，既多一次读写，又多一次同步。

## 产品差异：910B 与 950

| | 910B（Atlas A2/A3） | 950PR / 950DT |
|---|---|---|
| 通道 | L0C → GM、L0C → L1 | 另有 L0C → UB |
| 参数结构体 | `FixpipeParamsV220` | `FixpipeParamsArch3510` |
| UB 输出开关 | 无 | `FixpipeConfig` 里 `isToUB = true` |

两套参数不能混用：拿 V220 去配 UB 目标，或拿 Arch3510 去配 910B，都不是合法组合。`TPosition::CO2` 的官方含义是「存放整块结果 C 矩阵」，物理映射随产品是 GM 或 UB，不能一概当成 UB。950 是否支持 FP8/FP4 的搬出量化，以对应 CANN 版本的接口说明为准。

## PIPE_FIX 与 AscendC::Fixpipe

Ascend C 里 L0C → GM 的搬出接口是 `AscendC::Fixpipe`，对应流水标识 `PIPE_FIX`。下面按 910B 的路径写：

```cpp
#include "kernel_operator.h"

using namespace AscendC;

// 骨架：省略 tiling、y/baseM/baseN、事件 ID、stride 计算与尾块处理，不能直接编译
TPipe pipe;
TBuf<TPosition::CO1> l0cBuf;            // CO1 = L0C
pipe.InitBuffer(l0cBuf, baseM * baseN * sizeof(float));

LocalTensor<float> l0c = l0cBuf.Get<float>();

GlobalTensor<float> dstGlobal;          // 搬出目标，地址由 tiling 分配
dstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), baseM * baseN);

FixpipeParamsV220 params;
params.mSize = baseM;
params.nSize = baseN;
// srcStride / dstStride / quantPre 按 tile 形状、原矩阵行数与量化模式填

Fixpipe(dstGlobal, l0c, params);        // L0C → GM，走 PIPE_FIX
PipeBarrier<PIPE_FIX>();                // 等这块搬出完成
```

实际工程里很少手写这段：`Matmul` 高阶接口在 `IterateAll` 时按 tiling 把 L0C 结果写到 GM；UB 输出是 950 才谈的路径。只有在做 Cube + Vector 手工融合、或需要自定义量化时，才需要直接调 `Fixpipe`。

同步也要按流水分开看：`TQue` 的自动同步覆盖的是 MTE / Vector 那几条流水，管不到 Fixpipe。Fixpipe 的完成要么用 `PipeBarrier<PIPE_FIX>()`，要么用 `SetFlag`/`WaitFlag` 显式登记事件。一个典型的手工顺序是：Cube 算完 → `Fixpipe` 搬出 L0C → 等 `PIPE_FIX` → 下游再动这块数据。顺序对、事件选对，几条流水才叠得起来。

## 与 MTE3 的区别

| | Fixpipe | MTE3 |
|---|---|---|
| 源 | L0C | UB、L1 |
| 目的 | GM、L1（950 另含 UB） | GM、L1 |
| 流水标识 | `PIPE_FIX` | `PIPE_MTE3` |
| 能否量化 / 换格式 | 能 | 不能，只搬字节 |
| 典型接口 | `Fixpipe` | `DataCopy` |

两条流水的差别不只是「从哪搬到哪」：Fixpipe 出口带转换单元，MTE3 是通用搬出通道。因此**等错流水会白等**——Cube 算完要等 `PIPE_FIX`，Vector 算完要等 `PIPE_MTE3`；把 `PIPE_FIX` 当成「第四条 MTE」也是错的，MTE1/2/3 是搬运引擎的三条通路，Fixpipe 是 Cube 结果侧的专用出口。

## 相关链接

- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [L0 Buffer](/npu-glossary/device-hardware/l0-buffer)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [Ascend C](/npu-glossary/device-software/ascend-c)
- 华为 CANN《存储单元》：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
