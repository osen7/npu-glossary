# 什么是流水线 (Pipeline)？

流水线（Pipeline）指 AI Core 里多条硬件流水在事件同步的约束下重叠执行：[MTE2](/npu-glossary/device-hardware/mte) 负责搬入，[MTE1](/npu-glossary/device-hardware/mte) 在 L1 与 L0 之间倒手，Cube 或 Vector 计算，Fixpipe 与 MTE3 搬出。一个算子能不能"搬算重叠"，取决于流水怎么排、buffer 有几份。

![三段流水与双缓冲](../device-hardware/npu-pipeline.svg)

> `InitBuffer` 的 num=2 让 MTE2、Vector、MTE3 重叠（`TQue` 的 depth 保持 1）；气泡通常来自同步过频、tile 太小或尾块未对齐。

## 三段式：CopyIn / Compute / CopyOut

绝大多数 Ascend C 算子都能拆成这三段，每段跑在不同的硬件上：

| 段 | 执行单元 | 典型接口 | 数据流 | 依赖 |
|---|---|---|---|---|
| CopyIn | MTE2 | `DataCopy` | GM → UB（Vector）或 L1（Cube） | 这块 buffer 已被上一轮释放 |
| Compute | Vector，或 Cube + MTE1 + Fixpipe | `Add`/`Mul`/`Cast`，或 `Matmul` | UB，或 L1 → L0 → L0C | CopyIn 完成 |
| CopyOut | MTE3 | `DataCopy` | UB → GM | Compute 完成 |

三段用的是不同硬件，所以理论上可以同时进行。实际能不能重叠只看一件事：有没有第二块 buffer 让下一段先开工。三段依次调用、每一步都等上一步结束，就是单缓冲——任何时刻只有一条流水在忙，另外两条在等。

## buffer 份数决定重叠多少

这里要分清两个参数。`TQue` 的第二个模板参数是 depth，只限制连续 `EnQue` 的次数，官方推荐 1；buffer 的份数由 `InitBuffer(que, num, len)` 的 num 决定，num=1 是单缓冲，num=2 是双缓冲。`EnQue`/`DeQue` 的同步语义见[同步 (Synchronization)](/npu-glossary/device-software/synchronization)。

```text
num=1（单缓冲）：每轮只有一条流水在动
  MTE2   ├▓▓┤        ├▓▓┤        ├▓▓┤
  Vector      ├░░┤        ├░░┤        ├░░┤
  MTE3             ├▒▒┤        ├▒▒┤        ├▒▒┤

num=2（双缓冲）：下一块的搬入压在当前块的计算上
  MTE2   ├▓▓├▓▓├▓▓├▓▓┤
  Vector    ├░░├░░├░░├░░┤
  MTE3          ├▒▒├▒▒├▒▒┤
```

num=2 时，`CopyIn` 先把第 n+1 块搬进第二块 buffer，`Compute` 同时在算第 n 块；`EnQue`/`DeQue` 负责在两者之间插入"搬完了"和"这块用完了"的事件。再往上加份数收益有限：UB 只有 192 KB（见[芯片规格总表](/npu-glossary/specs)），每多一份都在挤占块大小，而三段各持一块已经能交错起来，num=2 就够——"三段各持一块"不等于"depth 要开到 3"。

Cube 路径可以照同一套理解：MTE2 把块搬进 L1，MTE1 再往 L0 递，Cube 算完由 Fixpipe 写回，L1 与 L0 各有几份决定这条链能不能叠起来。

## 气泡从哪来

- **依赖串行**：没有第二块 buffer，Compute 必须等 CopyIn 整个结束，MTE3 又要等 Compute，两条搬运流水空转。
- **份数不够**：`InitBuffer` 只分配一份，或者三个队列都按 num=1 申请，重叠无从发生。
- **tile 太小**：每块都要付一次指令发射、事件记录和地址计算，块越小固定开销占比越高。
- **尾块**：最后一块不满，搬运和计算都变短，流水出现长短不齐的空档。
- **同步过频**：每块都 `PipeBarrier` 或手写一对 `SetFlag`/`WaitFlag`，等于把并行压回串行。
- **Scalar 开销**：循环里的除法、取模、分支让 Scalar 成为独立的第三处瓶颈，MTE2 和 Vector 都在等它发指令。
- **跨核依赖**：910B 的 AIC 与 AIV 分离，Cube 的结果要经 L2 才能给 Vector 用，这段等待没法用核内双缓冲盖掉。

## 怎么把气泡盖住

1. **先把 `InitBuffer` 的 num 设为 2**，让下一块搬入压在当前块计算上；代价是 UB 预算减半，见[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)。
2. **给 CopyOut 单独一个输出队列**，让 MTE3 与下一轮 MTE2 并行；搬入和搬出不抢同一条流水。
3. **把块调到容量上限附近**：块大则固定开销摊薄，但要给双缓冲和尾块留余量，约束见[分块 (Tiling)](/npu-glossary/device-software/tiling)。
4. **用 msprof 定位**：看 MTE2/MTE3/Vector/Cube 各自的忙碌与等待，确认哪条流水在等。910B 的纯 SIMD 模式没有靠多 warp 切换掩盖延迟的机制，气泡只能靠 buffer 和排布消掉；950 起有 SIMT，那是另一套线程语义（见 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)）。

## 相关链接

- 下一跳：[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)
- 官方：TPipe-TQue 框架编程范式（SIMD 三段式与队列）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_paradigm.md>
