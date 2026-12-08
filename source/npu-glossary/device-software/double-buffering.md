# 什么是双缓冲 (Double Buffering)？

双缓冲（Double Buffering，ping-pong）是给同一条数据流准备两块 buffer，让"搬第 n+1 块"和"算第 n 块"同时进行；在 Ascend C 里它由 `InitBuffer(que, num, len)` 的 **num=2** 打开，与 `TQue` 的模板参数无关，代价是可用容量减半。

## ping-pong 怎么工作

```text
buffer A：  M2 搬块 0 → V 算块 0 → M3 写块 0 → M2 搬块 2
buffer B：               M2 搬块 1 → V 算块 1 → M3 写块 1
```

块 0 在 A 里计算时，MTE2 已经把块 1 搬进 B；块 0 算完，Vector 转去 B，MTE2 回来覆盖 A。能覆盖 A 的条件是"块 0 的计算已完成"——搬出写的是输出队列的 buffer，与输入 buffer A 无关，不必等 MTE3 写完。这条依赖由 `EnQue`/`DeQue` 插入的事件保证，不需要手写 `SetFlag`。两块轮流用，从外面看 MTE2 和 Vector 就一直在忙，[流水线 (Pipeline)](/npu-glossary/device-software/pipeline) 里那种"搬等算、算等搬"的气泡被填掉。

## 代价是容量减半

| 队列配置（每块 32 KB） | num=1（单缓冲） | num=2（双缓冲） |
|---|---:|---:|
| 1 个输入队列 | 32 KB | 64 KB |
| 2 个输入 + 1 个输出 | 96 KB | 192 KB |

910B 单核 [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer) 是 192 KB，Vector 算子通常要两个输入队列加一个输出队列，`3 × 2 × tileBytes ≤ 192 KB` 把每块压到 32 KB，再扣掉框架预留和尾块余量，取 16–24 KB 更稳。910A 的 UB 更大，同一套 32 KB 的 tiling 搬过去还有余量；反过来把 910A 的参数拿到 910B 上会溢出（两代容量见[芯片规格总表](/npu-glossary/specs)）。Cube 侧同理：L0B 只有 64 KB，`baseK×baseN×sizeof(B)` 一旦开双缓冲就可能占满。

双缓冲不是免费的，它用容量换重叠；搬运次数不变，变的是等待。容量不够时先缩 tile，而不是关掉双缓冲。

## 代码骨架

```cpp
// 骨架：省略 tiling 读取、workspace 与尾块对齐，不能直接编译
TQue<TPosition::VECIN, 1> inQueX, inQueY;    // depth=1：只限制连续 EnQue 的次数
TQue<TPosition::VECOUT, 1> outQueZ;
pipe.InitBuffer(inQueX, 2, TILE_LEN * sizeof(half));   // num=2：这才是双缓冲
pipe.InitBuffer(inQueY, 2, TILE_LEN * sizeof(half));
pipe.InitBuffer(outQueZ, 2, TILE_LEN * sizeof(half));

for (uint32_t off = start; off < end; off += TILE_LEN) {
    uint32_t n = (end - off < TILE_LEN) ? (end - off) : TILE_LEN;  // 尾块
    CopyIn(off, n);    // MTE2：AllocTensor + DataCopy + EnQue
    Compute(n);        // Vector：DeQue + 计算 + EnQue
    CopyOut(off, n);   // MTE3：DeQue + DataCopy + FreeTensor
}
```

`TQue` 的第二个模板参数是 depth，即一次可以连续 `EnQue` 几次，官方推荐写 1，不推荐 ≥2。buffer 的份数由 `InitBuffer` 的 num 决定，两者分工不同：num 管"有几块可以轮换"，depth 管"同一时刻最多有几块排着队等人取"。把 depth 当双缓冲开关，是这套接口最常见的读法错误。

循环里没有显式等待，重叠由 num 与 `EnQue`/`DeQue` 完成（事件语义见[同步 (Synchronization)](/npu-glossary/device-software/synchronization)）。`AllocTensor` 在两块都被占用时不会失败，而是阻塞到有空闲块，于是生产者最多领先消费者一块——这就是 num=2 足够的原因，也让"三段各持一块"与"把 depth 开到 3"变成两回事。`DataCopy` 的长度量纲是元素，对齐要看字节：`n * sizeof(half)` 为 32 B 的倍数（half 时 n 取 16 的倍数），尾块用 `DataCopyPad`。

Cube 路径照同一思路做：L1 里放两份 A/B 块，MTE1 搬第 n+1 块时 Cube 算第 n 块，L0A/L0B 的份数同样看申请了多少块，而不是看模板参数。

## 常见错误

- **同步过度**：`TQue` 已经插了 MTE2→Vector 的事件，又手写一对 `SetFlag`/`WaitFlag` 或每块加 `PipeBarrier`，重叠被拆回串行。
- **只申请不归还**：`InitBuffer` 给了两块，却只对一部分 tensor 调 `FreeTensor`，队列耗尽后 `AllocTensor` 一直阻塞。
- **尾块没处理**：最后一块小于 tile，`DataCopy` 可能越界或搬进脏数据，且这次预取本就落空，见[数据搬运 (Data Copy)](/npu-glossary/device-software/data-copy)。
- **容量超了**：三个队列全按双缓冲申请，tile 却仍按单缓冲估，运行期申请 UB 时直接失败——编译期不校验容量。
- **只开输入不开输出**：输出单缓冲时 MTE3 先挡住 Compute，Compute 拖延又反过来压住下一轮 MTE2，气泡只消掉一半。

## 相关链接

- 下一跳：[分块 (Tiling)](/npu-glossary/device-software/tiling)
- 官方：TPipe-TQue 框架编程范式（`InitBuffer` 的 num 与双缓冲）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_paradigm.md>
