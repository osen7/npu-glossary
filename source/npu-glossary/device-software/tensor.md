# 什么是张量 (Tensor)？

在 Ascend C 里，张量不是“一个多维数组”这么简单，而是**数据指针 + shape + dtype + 数据排布 + 所在存储空间**的组合。同一块数据，放在 GM 上叫 `GlobalTensor`，放在 UB/L1/L0 上叫 `LocalTensor`；两者的读写方式、对齐要求和生命周期都不同。

## 两种视图

| 类型 | 所在存储 | 典型来源 | 访问方式 |
|---|---|---|---|
| `GlobalTensor<T>` | GM/HBM | kernel 参数 `GM_ADDR` | `SetGlobalBuffer` 绑定，`DataCopy` 整块搬 |
| `LocalTensor<T>` | UB / L1 / L0 | `TQue::AllocTensor`、`TBuf::Get` | `Add`/`Mul`/`Matmul` 等直接读写 |

`GlobalTensor` 不是“可以随便下标访问的数组”：逐元素读写会退化成标量访问，主路径应该是 `DataCopy` 整块搬进 `LocalTensor`，算完再搬出。`LocalTensor` 也不是“任意片上指针”，它的位置由 `TQue`/`TBuf` 的 `TPosition` 决定。

## TPosition 决定数据在哪

| 标记 | 存储 | 用途 |
|---|---|---|
| `GM` | HBM | 全局输入输出 |
| `VECIN` / `VECOUT` / `VECCALC` | UB | Vector 输入/输出/临时区 |
| `A1` | L1 | Cube 输入中转 |
| `A2` / `B2` | L0A / L0B | Cube 左右矩阵 |
| `CO1` | L0C | Cube 结果 |
| `CO2` | 结果 C（GM/UB 随产品） | Fixpipe 输出 |

把 `LocalTensor` 从 UB 传到 L0A 不能靠赋值，必须走 `LoadData`；把 L0C 的结果搬到 GM/UB 要走 `Fixpipe`。这些边界由硬件通路决定，不是 API 风格问题。

## shape、dtype 与排布

- **shape**：逻辑维度；tiling 按 shape 切块。
- **dtype**：half/float/bfloat16/int8 等；950 起还有 FP8/FP4/HiF8/HiF4。
- **排布**：ND（行优先）或 NZ（分形）；Cube 的操作数在 L0 上按 Zz/Zn/Nz 组织，详见 [分形格式](/npu-glossary/device-hardware/fractal-format)。
- **对齐**：UB 32 B、L1 32 B、L0A/L0B 512 B、L0C 64 B；`DataCopy` 的长度按字节对齐，不对齐会被截断。

同一个张量换个排布，shape 不变但搬运参数和 tiling 全变；所以“张量”在昇腾语境里必须把 format 一起说，不能只报 shape。

## 代码骨架

```cpp
#include "kernel_operator.h"
using namespace AscendC;

// 骨架：省略 tiling 与尾块处理，不能直接编译
GlobalTensor<half> xGm;
xGm.SetGlobalBuffer((__gm__ half*)x, total);

TQue<TPosition::VECIN, 1> inQue;
pipe.InitBuffer(inQue, 2, tileBytes);   // num=2 双缓冲

LocalTensor<half> xLocal = inQue.AllocTensor<half>();
DataCopy(xLocal, xGm[offset], tileLen); // GM → UB
inQue.EnQue(xLocal);

LocalTensor<half> yLocal = inQue.DeQue<half>();
Add(yLocal, yLocal, yLocal, tileLen);  // UB 上计算
inQue.FreeTensor(yLocal);
```

`GlobalTensor` 的 `SetGlobalBuffer` 只绑定地址和长度，不拷贝数据；真正的搬运动作是 `DataCopy`，由 MTE2/MTE3 执行。

## 常见错误

- **把 `LocalTensor` 当全局数组**：越界不会帮你检查，直接踩坏相邻 buffer。
- **忽略 format**：GM 上是 ND，却按 NZ 的 stride 搬，结果错但不一定报错。
- **跨空间赋值**：`LocalTensor a = globalTensor;` 不是搬运，编译不过或行为不符合预期。
- **忘记对齐**：尾块不是 32 B 倍数时用 `DataCopyPad`，不要硬搬。

950 的 SIMT 模式引入了线程/线程块语义，张量的“每线程视图”与 910B 的 SIMD 不同；迁移时不能直接把 910B 的 `LocalTensor` 用法套过去，具体以 CANN 9.x 的 SIMT 文档为准。

## 相关链接

- [内存管理](/npu-glossary/device-software/memory-management)
- [数据搬运 (Data Copy)](/npu-glossary/device-software/data-copy)
- [分形格式 (ND/NZ)](/npu-glossary/device-hardware/fractal-format)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [Ascend C](/npu-glossary/device-software/ascend-c)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
- 华为 CANN《存储单元》（MTE 1/2/3、UB/L1/L0 的分工）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
