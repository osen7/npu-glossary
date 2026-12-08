# 什么是延迟隐藏？

延迟隐藏（Latency Hiding）指在一个操作等待结果的时间里，让另一条互不依赖的流水继续执行，把这段“等待”从总耗时里抹掉。昇腾 NPU 上最典型的形式，是搬运与计算重叠。

## occupancy 在昇腾上不适用

在 NVIDIA GPU 上，延迟隐藏主要靠线程级并行：一个 SM 里驻留多个 warp，某个 warp 因长延迟访存停顿时，调度器立刻切到另一个就绪 warp。衡量“有多少活可以切”的指标叫 occupancy，即驻留 warp 数占硬件上限的比例。

这套描述搬到昇腾上不成立：

- 910A/910B 的 [Vector 计算单元](/npu-glossary/device-hardware/vector-unit) 是 SIMD，没有 warp，也就没有“驻留 warp 数”这个概念；
- AI Core 的并行度由 `block_dim` 与 tiling 决定，一个核上跑的是显式的搬入—计算—搬出循环，不是一大堆可切换的线程；
- 950 起支持 SIMT，但公开资料没有给出与 occupancy 对应的调度模型、阈值或指标名，不能照搬。

所以描述昇腾上“延迟藏得好不好”，用两个可测的量：

| 指标 | 含义 | 怎么看 |
|---|---|---|
| AIV 利用率 | 910B1 的 48 个 AIV 里有多少在执行有效计算 | 部分核空闲，说明切分不均或 `block_dim` 配小了 |
| 流水忙碌度 | MTE2/MTE1/Cube/Fixpipe/MTE3 各自的忙碌周期占比 | msprof `--ai-core=on --aic-metrics=PipeUtilization` 下按流水看；公开文档只给到流水级指标，没有单核利用率时用各核耗时反推 |

这两个量说的是“硬件真的在干什么”，比一个抽象的占用率更直接。AIV 利用率低、流水也都不忙，说明在等下发或等通信；AIV 忙而 Cube 闲，说明工作在 Vector 侧。

## 流水重叠与双缓冲

```text
单缓冲：MTE2 搬 → Cube 算 → MTE3 写        总时间 ≈ 三段之和
双缓冲：MTE2 搬 tile1  ┐
        Cube 算 tile0  ├ 同时进行          总时间 ≈ max(搬运, 计算)
        MTE3 写 tile-1 ┘
```

单缓冲时三条流水严格串行，每段都要等前一段结束；双缓冲让“搬下一块”和“算当前块”同时进行，总时间退化到搬运与计算中较大的那个。这一步通常是收益最大的几步之一，代价是可用片上容量减半——`InitBuffer` 的 num=2 就意味着两份 buffer，910B 单核 UB 一共只有 192 KB。

要掩盖的延迟越长，需要同时在途的操作就越多，这是利特尔定律（Little's Law）：`在途操作数 ≈ 延迟 × 吞吐`。tile 切得太小，在途操作数不够，延迟藏不住；tile 太大，UB 放不下第二份，深度只能退回 1。这也是[带宽受限](/npu-glossary/perf/memory-bound)的算子常常先卡住的地方。

```cpp
// 骨架：num=2 的双缓冲（TQue 模板 depth=1），先搬 tile0，循环里搬 i+1 的同时算 i
// 省略 TPipe/Tensor 初始化、nTiles 计算、多核切分与尾块；不能直接编译
TPipe pipe;
TQue<TPosition::VECIN, 1> inQue;
GlobalTensor<half> xGm;                      // 由调用方 SetGlobalBuffer 指向 GM 输入
constexpr uint32_t TILE_LEN = 8192;          // 每块 16 KB 的 FP16
pipe.InitBuffer(inQue, 2, TILE_LEN * sizeof(half));

LocalTensor<half> first = inQue.AllocTensor<half>();
DataCopy(first, xGm[0], TILE_LEN);           // 预取 tile0
inQue.EnQue(first);

for (uint32_t i = 0; i < nTiles; ++i) {
    if (i + 1 < nTiles) {
        LocalTensor<half> next = inQue.AllocTensor<half>();
        DataCopy(next, xGm[(i + 1) * TILE_LEN], TILE_LEN);  // MTE2：搬第 i+1 块
        inQue.EnQue(next);
    }
    LocalTensor<half> cur = inQue.DeQue<half>();            // FIFO 取出第 i 块
    Relu(cur, cur, TILE_LEN);                // Vector：算第 i 块，与上面的搬入重叠
    inQue.FreeTensor(cur);                   // 归还 buffer，下一轮可复用
}
```

关键是顺序：**先把 i+1 的 `DataCopy` 发出去，再 `DeQue` 算 i**。反过来，在一轮里把 `AllocTensor → DataCopy → EnQue → DeQue → 计算 → FreeTensor` 写全，`TQue` 的 num=2 也不会产生任何重叠——那只是串行加了一个队列。

需要手动控制时，用 `SetFlag`/`WaitFlag` 配 `FetchEventID` 指定事件（见 [MTE 搬运引擎](/npu-glossary/device-hardware/mte)）；用 `PipeBarrier<PIPE_V>()` 只能同步同一条流水内部，不能用来等搬运完成。

## 增大并行度

单核内的重叠有上限，继续挖要靠并行度：

- **按算子类型配核**：910B1 是 24 个 AIC + 48 个 AIV（取[规格总表](/npu-glossary/specs)口径，另有 25/50 的说法）；纯 Vector 按 AIV 数、纯 Cube 按 AIC 数、融合算子按 AIC+AIV 组合数配，超过物理核数不会带来额外并行。
- **每核要有多块**：总在途请求 ≈ 核数 × 每核未完成的 tile 数。每核只分到一块，双缓冲就没有第二块可搬。
- **让不同流水干不同的活**：Cube 与 Vector 是两条独立流水，AIC/AIV 分离后可以让矩阵乘和逐元素处理分在不同核上同时跑，跨核数据经 192 MB [L2 Buffer](/npu-glossary/device-hardware/l2-buffer) 中转。
- **减少下发开销**：小算子逐个下发时，算子之间的空隙也是延迟；融合、批处理、图模式都是在压缩这类空隙。

边界要说清：延迟隐藏不增加 HBM 总带宽。如果算子已经带宽受限，重叠只能帮你把带宽吃满，不会让时间低于“字节数 ÷ 带宽”这个下限。同理，它也不能把[算力受限](/npu-glossary/perf/compute-bound)的算子变快——那要改的是有效计算量。

## 相关链接

- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [算力受限](/npu-glossary/perf/compute-bound)
- [性能瓶颈](/npu-glossary/perf/performance-bottleneck)

## 参考

- 华为 CANN《TPipe-TQue 编程范式》：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_paradigm.md>
- 利特尔定律：<https://en.wikipedia.org/wiki/Little%27s_law>
