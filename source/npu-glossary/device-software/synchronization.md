# 什么是同步 (Synchronization)？

同步（Synchronization）是让 AI Core 里不同硬件流水按依赖顺序执行的机制，[Ascend C](/npu-glossary/device-software/ascend-c) 用三层接口覆盖这些依赖：`TQue` 的 `EnQue`/`DeQue` 管跨流水，`PipeBarrier` 管同一流水内部，`SetFlag`/`WaitFlag` 配 `HardEvent` 做手动事件同步。

## TQue 的 EnQue / DeQue

```cpp
LocalTensor<half> x = inQue.AllocTensor<half>();   // 申请一块 buffer
DataCopy(x, xGm[off], n);                          // MTE2 搬入
inQue.EnQue(x);                                    // 记录"这块搬完了"

LocalTensor<half> xin = inQue.DeQue<half>();       // 消费者侧等同一事件
LocalTensor<half> z = outQue.AllocTensor<half>();
Adds(z, xin, 1.0f, n);                             // Vector 计算
outQue.EnQue(z);                                   // 交给 MTE3
inQue.FreeTensor(xin);

LocalTensor<half> zout = outQue.DeQue<half>();
DataCopy(zGm[off], zout, n);                       // MTE3 搬出
outQue.FreeTensor(zout);
```

`EnQue` 记的是生产者事件，`DeQue` 在消费者侧等同一个事件，两者必须配对。事件 ID 由框架从 TPipe 的事件池里分配，不需要也不应该写死。buffer 的份数另算，由 `InitBuffer` 的 num 决定：num=2 时队列里两块 buffer 交替，生产者搬第 n+1 块不必等消费者用完第 n 块；num=1 时 `AllocTensor` 必须等上一块 `FreeTensor`，流水退回串行（机制见[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)）。`AllocTensor` 拿到的那块落在 [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)，只有 `FreeTensor` 之后才能被下一轮复用。用 `TQue` 就不要在同一处再手写 `SetFlag`/`WaitFlag`，否则等于把框架插好的重叠拆掉。

## PipeBarrier：同一流水内

同一个流水里的指令按序发射，但执行有延迟，写后读同一块 UB 时可能读到旧值。`PipeBarrier<PIPE_V>()` 保证前面的 Vector 指令都完成后再往下走，典型场景是"先算完临时结果，再覆盖同一块 buffer"。`PipeBarrier<PIPE_ALL>()` 会等所有流水，代价更高，只在收尾或调试时用。

它**不是跨流水的栅栏**：想让"MTE2 搬完"变成"Vector 能算"，得用事件。也没有 `barrier()` 这种带流水参数的 C 函数，只有 `PipeBarrier<PIPE_V>()` 这样的模板调用。

## SetFlag / WaitFlag 与 HardEvent

不用 `TQue`、或需要自己控制粒度时才手写事件。`HardEvent` 的命名是"从 A 流水到 B 流水"：A 的操作做完才 `SetFlag`，B 的操作之前 `WaitFlag`，一对事件夹住的是一段真实工作，而不是两句空调用。

| HardEvent | 语义 | 典型场景 |
|---|---|---|
| `MTE2_V` | MTE2 完成 → Vector 开始 | 搬入后计算 |
| `V_MTE2` | Vector 完成 → MTE2 开始 | 复用输入 buffer 前 |
| `MTE3_V` | MTE3 完成 → Vector 开始 | 搬出后复用输出 buffer |
| `V_MTE3` | Vector 完成 → MTE3 开始 | 算完才能搬出 |
| `MTE1_MTE2` / `MTE2_MTE1` | L1 与 L0 之间的接力 | 手写 Cube 流水 |

```cpp
event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
DataCopy(x, xGm[off], n);                 // 生产者：MTE2 搬入
SetFlag<HardEvent::MTE2_V>(eventId);      // 搬完之后置位
WaitFlag<HardEvent::MTE2_V>(eventId);     // 消费者：Vector 之前等待
Adds(z, x, 1.0f, n);                      // 等到了才算
```

事件 ID 不要写死 0/1/2：硬件事件数量有限，`TQue` 内部也在用，写死会和框架抢同一个 ID。统一用 `FetchEventID` 从 TPipe 取，随用随还。

## 加同步的判断顺序

1. **跨流水**（MTE2、Vector、MTE3、Cube 之间）→ 事件：优先 `TQue`，其次 `SetFlag`/`WaitFlag`。
2. **同一流水内**覆盖同一块 buffer → `PipeBarrier<PIPE_V>()`；不同流水之间用它无效。
3. **多核之间**要对齐阶段 → `SyncAll()`，它同步的是核，不是核内流水。该接口有软、硬两套原型，软同步要传 `gmWorkspace`/`ubWorkspace` 且部分产品不支持硬同步，用前查对应版本的支持列表。分离架构下 AIC 与 AIV 是两类核，跨核只能走 [AIC/AIV](/npu-glossary/device-hardware/aic-aiv) 之间的 L2 通路，核内同步管不到它。
4. **不加**：能靠 buffer 份数和依赖自然满足的，就别加；每多一次同步，就多一次流水停顿。该不该加，最终看 [msprof](/npu-glossary/host-software/msprof) 里流水是忙碌还是等待。

910B 的核内没有线程，也就没有 `__syncthreads` 那种"块内线程对齐"可言；950 的 SIMT 模式另有线程块内同步语义，接口与 910B 不同，细节以对应版本的 API 参考为准。要看这些同步在整条流水里落在哪，回到[流水线 (Pipeline)](/npu-glossary/device-software/pipeline) 的三段式即可。

## 相关链接

- 下一跳：[数据搬运 (Data Copy)](/npu-glossary/device-software/data-copy)
- 官方：TPipe-TQue 框架编程范式（EnQue/DeQue 与事件机制）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_paradigm.md>
