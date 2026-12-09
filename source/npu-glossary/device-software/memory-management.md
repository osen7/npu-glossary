# 什么是内存管理 (Memory Management)？

Ascend C 的内存管理是“在 kernel 里不 malloc，所有片上 buffer 由 `TPipe` 在初始化阶段一次性划好，运行期只做复用和同步”。这条约束决定了 tiling 的写法：先算容量，再开 buffer，最后排流水。

## 三层对象

| 对象 | 作用 | 生命周期 |
|---|---|---|
| `TPipe` | 统一管理 UB/L1 上的 buffer 分配 | kernel 全程 |
| `TQue` | 带同步的队列，适合搬入/搬出 | `Init` 时分配，循环里 `Alloc/Free` |
| `TBuf` | 裸 buffer，适合临时结果 | 同上，但不同步 |

`TPipe` 不是“内存池”，它只是把 `InitBuffer` 请求的块从 UB/L1 里划出来；没有运行期扩容，也没有垃圾回收。buffer 数量、每块大小在 `InitBuffer` 时定死，后面只能重复用。

## 最小写法

```cpp
#include "kernel_operator.h"
using namespace AscendC;

// 骨架：省略 tiling 读取、尾块与错误处理，不能直接编译
TPipe pipe;
TQue<TPosition::VECIN, 1> inQue;     // depth=1；num=2 才是双缓冲
TBuf<TPosition::VECCALC> tmpBuf;

pipe.InitBuffer(inQue, 2, tileBytes);   // 两块输入
pipe.InitBuffer(tmpBuf, tileBytes);     // 一块临时区

for (uint32_t off = start; off < end; off += tileLen) {
    LocalTensor<half> x = inQue.AllocTensor<half>();
    DataCopy(x, xGm[off], tileLen);     // MTE2 搬入
    inQue.EnQue(x);
    // ... DeQue、计算、EnQue、搬出 ...
    inQue.FreeTensor(x);
}
```

`AllocTensor` 在队列里没有空闲块时会阻塞，直到 `FreeTensor` 归还；这正是双缓冲“最多领先一块”的来源，不是错误。

## 容量怎么算

910B 单核 UB 192 KB、L1 512 KB、L0C 128 KB。Vector 算子常见的预算是：

```text
输入队列 2 块 + 输出队列 2 块 + 临时的 TBuf ≤ UB 可用量
```

三个 half 队列都开 num=2、每块 32 KB 时，`3 × 2 × 32 KB = 192 KB` 正好占满，实际还要扣框架预留和尾块余量，落到 16–24 KB 更稳。Cube 侧的 L0A/L0B/L0C 约束见 [Tiling](/npu-glossary/device-software/tiling) 和 [L0 Buffer](/npu-glossary/device-hardware/l0-buffer)。

## workspace 不是 UB

Matmul 等接口需要一块 GM workspace，host 侧按 tiling 的 `workspaceSize` 申请，kernel 侧用 `GetSysWorkSpacePtr()` 取；它不在 UB 里，也不占 `InitBuffer` 的预算。把 workspace 当 UB 算容量，是 tiling 对不上时的常见原因。

## 常见错误

- **UB 超了**：三个队列都按双缓冲开，tile 还按单缓冲估，运行期 `InitBuffer`/`AllocTensor` 失败。
- **忘记 Free**：只 `AllocTensor` 不 `FreeTensor`，队列耗尽后 kernel 卡死。
- **把 depth 当双缓冲**：改 `TQue` 模板参数不会多出 buffer，要改 `InitBuffer` 的 num。
- **workspace 没留**：Matmul 的 `workspaceSize` 为 0 或偏小，运行时报错或结果错。

950 的 UB/L1/L0 容量未公开，迁移 910B 算子时要用平台信息接口查实际值，不能沿用 192 KB / 128 KB。

## 相关链接

- [张量 (Tensor)](/npu-glossary/device-software/tensor)
- [Tiling 分块](/npu-glossary/device-software/tiling)
- [双缓冲](/npu-glossary/device-software/double-buffering)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [Ascend C](/npu-glossary/device-software/ascend-c)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
