# 什么是 MTE 搬运引擎？

MTE（Memory Transfer Engine，存储/内存搬运引擎）是 AI Core 里负责数据搬运的硬件单元。它和 Cube/Vector 一样是独立流水，可以在计算的同时搬运下一块数据。

> **重要纠正**：MTE 不是 Matrix Multiply Engine，也不是“矩阵乘法单元的第 1/2/3 代”。MTE1、MTE2、MTE3 是同一条搬运体系里的三条**并行的数据通路**，910A/910B 上同时存在。

## 三条通路

| 单元 | 搬运方向 | 流水标识 | 典型接口 |
|---|---|---|---|
| MTE1 | L1 → L0A/L0B；L1 → UB（仅耦合架构，如 910A） | `PIPE_MTE1` | `LoadData` |
| MTE2 | GM → L1、L0A/L0B、UB | `PIPE_MTE2` | `DataCopy` |
| MTE3 | UB → GM、L1 → GM、UB → L1 | `PIPE_MTE3` | `DataCopy` |
| Fixpipe | L0C → GM，可做量化/格式转换；950 起支持 L0C → UB | `PIPE_FIX` | `Fixpipe` |

记法：**MTE2 搬进来，MTE3 搬出去，MTE1 在 L1/L0 之间倒手**。Cube 的矩阵乘本身不是 MTE 做的，`PIPE_MTE2` 也不是矩阵乘法流水。

## 数据通路

```text
GM ──MTE2──▶ L1 ──MTE1──▶ L0A/L0B ──▶ Cube ──▶ L0C ──Fixpipe──▶ GM（950: UB）
 │
 └──MTE2──▶ UB ──▶ Vector ──MTE3──▶ GM
```

- Cube 路径：MTE2 把数据从 GM 搬到 L1，MTE1 再从 L1 搬到 L0A/L0B。
- Vector 路径：MTE2 直接搬到 UB，算完由 MTE3 搬回 GM。
- 910B 上 AIC 和 AIV 分离，跨核数据要经过 L2，不能假设 UB 直连。

## 代码示例

### 用 TQue 自动同步（推荐）

```cpp
TQue<TPosition::VECIN, 1> inQue;   // depth=1；num=2 才是双缓冲
pipe.InitBuffer(inQue, 2, tileBytes);

LocalTensor<half> x = inQue.AllocTensor<half>();
DataCopy(x, xGm[offset], tileLen);   // MTE2
inQue.EnQue(x);                      // 框架插入 MTE2 → V 的同步

LocalTensor<half> y = inQue.DeQue<half>();
Add(y, y, y, tileLen);               // Vector
inQue.FreeTensor(y);
```

### 手动事件同步

```cpp
event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
SetFlag<HardEvent::MTE2_V>(eventId);
WaitFlag<HardEvent::MTE2_V>(eventId);
```

手动同步只在不用 `TQue`、或需要细粒度控制时使用；事件 ID 不能随便取，按官方示例用 `FetchEventID`。

## 常见误解

- **“MTE3 是 910B 才有的第三代矩阵引擎”**：错。MTE3 是搬出流水，910A 也有；910B 的差异在 AIC/AIV 分离和容量，不是“MTE 换代”。
- **“`PIPE_MTE2` 等矩阵乘完成”**：错。`PIPE_MTE2` 是搬入流水，等它只能保证数据到了，不能保证 Cube 算完。
- **“MTE 支持 INT4/稀疏”**：MTE 只负责搬数据，低精度和稀疏是计算单元/指令的能力，别把特性安到搬运引擎上。

## 950 系列

华为公开材料没有披露 950 的 MTE 细节；能确定的是 950 支持 FP8/FP4、SIMD/SIMT 和 2 TB/s 互联，但搬运流水是否仍叫 MTE1/2/3、每核带宽多少，均未公开。写 950 算子时以 CANN 9.x 的 API 文档为准。

## 相关链接

- [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)
- [L0 Buffer](/npu-glossary/device-hardware/l0-buffer)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [Ascend C](/npu-glossary/device-software/ascend-c)
- 华为 CANN《存储单元》（MTE1/2/3 定义）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
