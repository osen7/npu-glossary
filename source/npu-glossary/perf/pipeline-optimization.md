# 什么是流水线优化？

流水线优化（Pipeline Optimization）是在已经拆成 CopyIn / Compute / CopyOut 三段的算子里，调整 buffer 份数、tile 大小、同步点与尾块处理，把“搬等算、算等搬”的气泡（bubble）填掉。它不改变三段的结构，只改三段怎么衔接：[流水线 (Pipeline)](/npu-glossary/device-software/pipeline) 讲结构是什么，[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering) 讲 ping-pong 为什么有效，本页只讲参数怎么定、气泡去哪找。

## 调参顺序：份数、tile、同步

顺序不能乱。份数决定能不能重叠，tile 决定重叠得划不划算，同步决定重叠有没有被自己拆掉；先动后面的，前面的问题会一直盖着。

| 参数 | 在哪改 | 取值 | 改错的后果 |
|---|---|---|---|
| buffer 份数 | `InitBuffer(que, num, len)` 的 num | 双缓冲取 2 | num=1 时三段严格串行，怎么调 tile 都没用 |
| `TQue` depth | `TQue<TPosition, N>` 的模板参数 | 1（官方推荐） | 当成双缓冲开关，改了不产生任何重叠 |
| tile 大小 | [分块 (Tiling)](/npu-glossary/device-software/tiling) 的 `tileBytes`，Cube 侧 `baseM/baseN/baseK` | 按 UB/L0C 反推后取上限附近 | 太小固定开销占比高，太大第二份放不下 |
| 同步点 | `EnQue`/`DeQue`、`PipeBarrier`、`SetFlag`/`WaitFlag` | 能不加就不加 | 每块都栅栏，等于把并行压回串行 |

份数看 `InitBuffer` 的 num、depth 保持 1，两者的分工与容量反推见[双缓冲](/npu-glossary/device-software/double-buffering)与[分块 (Tiling)](/npu-glossary/device-software/tiling)，本页只补判断顺序：先确认 num=2（没有它，三段严格串行，怎么调 tile 都没用），再把 tile 缩到第二份放得下，最后才动同步点。份数加上去、tile 缩下来，单块搬运时间变短，重叠才真正发生。

## 气泡定位：看哪条流水在等

气泡不会自己报名字，只能从流水状态反推。用 [msprof](/npu-glossary/host-software/msprof) 的 `PipeUtilization` 看 MTE2/MTE1/Cube/Fixpipe/MTE3 各自的忙碌与等待，再按下表对号：

| 现象 | 推断 | 先动哪个参数 |
|---|---|---|
| MTE2 忙、Vector 间歇空闲 | 搬入没预取上，或 tile 太大 | 份数 → tile 大小 |
| Vector 忙、MTE3 排队 | 输出单缓冲，写回挡住计算 | 给输出队列单独开 num=2 |
| 各流水都低、核间空隙大 | 在等下发或等通信，不是流水问题 | 融合小算子、查 `SyncAll` |
| 每块之间都有等长空档 | 同步过频或 Scalar 开销 | 去掉多余 `PipeBarrier`、简化循环里的除法取模 |
| 只有收尾一段变慢 | 尾块不满，搬运与计算都变短 | `DataCopyPad` + 有效长度截断 |

“各流水都低”这行最容易被误读成“优化没生效”。如果 HBM 实测带宽远低于 1.6 TB/s（口径见[芯片规格总表](/npu-glossary/specs)）、Cube 与 Vector 也都不忙，时间根本没花在搬算上，加份数不会有任何变化，该去[性能瓶颈](/npu-glossary/perf/performance-bottleneck)里换一类判断。

尾块是主循环里最规律的一处一次性气泡（prologue 那次预取同样只发生一次，靠提前发出去盖掉）：主块走整块循环，尾块单独一支，用 `DataCopyPad` 补零搬入、只算有效长度、按有效字节写回（见[访存连续性](/npu-glossary/perf/memory-coalescing)）；不要为了省掉这支分支把 tile 调小到能整除所有 shape，那等于用整体的固定开销换一次整齐。

## 落到代码里的三处

第一处是份数（三个队列都写 num=2），第二处是 prologue 的预取，第三处是循环里“先发下一块、再算当前块、最后交出去”的顺序：

```cpp
// 骨架：两输入一输出都开 num=2，3 × 2 × 16 KB = 96 KB，占 192 KB UB 的一半
// 省略尾块分支、多核切分、tiling 读取；不能直接编译
constexpr uint32_t TILE_BYTES = 16 * 1024;
constexpr uint32_t TILE_LEN   = TILE_BYTES / sizeof(half);

TPipe pipe;
TQue<TPosition::VECIN, 1> inQueX, inQueY;   // 模板参数 depth=1
TQue<TPosition::VECOUT, 1> outQue;
pipe.InitBuffer(inQueX, 2, TILE_BYTES);     // num=2：这个 2 才是双缓冲
pipe.InitBuffer(inQueY, 2, TILE_BYTES);
pipe.InitBuffer(outQue, 2, TILE_BYTES);     // 输出也两份，MTE3 才不挡下一轮

// prologue：第 0 块的两个输入先发出去，第一轮循环才不用空等
LocalTensor<half> x0 = inQueX.AllocTensor<half>();
LocalTensor<half> y0 = inQueY.AllocTensor<half>();
DataCopy(x0, xGm[0], TILE_LEN);
DataCopy(y0, yGm[0], TILE_LEN);
inQueX.EnQue(x0);
inQueY.EnQue(y0);

for (uint32_t i = 0; i < nTiles; ++i) {
    if (i + 1 < nTiles) {                   // 先发下一块：MTE2 与下面的计算重叠
        LocalTensor<half> xn = inQueX.AllocTensor<half>();
        LocalTensor<half> yn = inQueY.AllocTensor<half>();
        DataCopy(xn, xGm[(i + 1) * TILE_LEN], TILE_LEN);
        DataCopy(yn, yGm[(i + 1) * TILE_LEN], TILE_LEN);
        inQueX.EnQue(xn);
        inQueY.EnQue(yn);
    }
    LocalTensor<half> x = inQueX.DeQue<half>();      // 再取第 i 块来算
    LocalTensor<half> y = inQueY.DeQue<half>();
    LocalTensor<half> out = outQue.AllocTensor<half>();
    Mul(out, x, y, TILE_LEN);
    Relu(out, out, TILE_LEN);
    inQueX.FreeTensor(x);
    inQueY.FreeTensor(y);
    outQue.EnQue(out);                      // 交给 MTE3，与下一轮 MTE2 重叠

    LocalTensor<half> res = outQue.DeQue<half>();
    DataCopy(zGm[i * TILE_LEN], res, TILE_LEN);
    outQue.FreeTensor(res);
}
```

少一个输入队列，两份 buffer 被 x、y 各占一份，就没有第三份留给下一块预取，MTE2 只能等这一轮算完；输出只留一份，MTE3 会先挡住下一次计算。两种写法都只消掉一半气泡。需要自己控制粒度时才用事件，且别拿 `PipeBarrier` 顶替：

```cpp
event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
DataCopy(x, xGm[off], n);          // MTE2
SetFlag<HardEvent::MTE2_V>(evt);   // 搬完置位
WaitFlag<HardEvent::MTE2_V>(evt);  // Vector 侧等同一事件
Relu(y, x, n);
PipeBarrier<PIPE_V>();             // 只同步 Vector 流水内部，当不了跨流水栅栏
```

最后一条边界：910B 上 AIC 与 AIV 是两类核，Cube 的结果要经 GM 才能到 AIV 的 UB，这一来一回由 192 MB 的 [L2 Buffer](/npu-glossary/device-hardware/l2-buffer) 缓存（见 [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)）。这段等待在核内加多少份 buffer 都盖不住，只能靠核间切分让中间结果留在 L2。跨核用 `SyncAll()`，但它只保证各核到齐、不保证数据可见；软同步要传 `gmWorkspace`/`ubWorkspace`，部分产品不支持硬同步，用前查版本支持列表（见[同步 (Synchronization)](/npu-glossary/device-software/synchronization)）。DMA 写 GM 要先等对应流水完成再进屏障。

## 相关链接

- [流水线 (Pipeline)](/npu-glossary/device-software/pipeline)
- [双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)
- [同步 (Synchronization)](/npu-glossary/device-software/synchronization)
- [访存优化](/npu-glossary/perf/memory-optimization)
- [延迟隐藏](/npu-glossary/perf/latency-hiding)

## 参考

- 芯片 UB/L0C/L2 容量口径：本站[芯片规格总表](/npu-glossary/specs)
- 华为 CANN《TPipe-TQue 编程范式》（`InitBuffer` 的 num 与双缓冲）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_paradigm.md>
- 华为 CANN《msprof 数据总表字段说明》（流水忙碌度指标）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/Profiling/atlasprofiling_16_0059.html>
