# 什么是访存优化？

访存优化（Memory Access Optimization）指在不改变算子语义的前提下，压掉从 [HBM 高带宽内存](/npu-glossary/device-hardware/hbm) 搬到片上、再写回 HBM 的字节数，或让同一批字节在片上被多用几次——它改的是数据走的路，不是计算量。

## 先把流量拆成三笔账

要不要做访存优化，先别看 msprof 的利用率百分比，先把字节数出来。一个算子该搬多少字节可以从 shape 与 dtype 直接算，除以 910B 的 1.6 TB/s（口径见[芯片规格总表](/npu-glossary/specs)）就是这段时间的理论下限。实测贴着下限，说明带宽已被吃满，能动的只剩字节数；实测离下限很远，瓶颈在流水、同步或下发，这时候压流量没有用。

三笔账要分开算，对应的手段完全不同：

| 字节类型 | 从哪来 | 能做什么 |
|---|---|---|
| 必读 | 输入张量、权重，每个元素至少要读一次 | 低精度、去掉多余输入 |
| 重复读 | tiling 让同一块被多次搬入、reduce 类算子分两遍读、多核各读一份权重 | 片上缓存、算子融合、L2 复用 |
| 写放大 | FP32 中转张量、非对齐写、读改写 | 直接写目标 dtype、避免 FP32 中转、按对齐一次写满 |

重复读最容易被漏掉。以 softmax、LayerNorm 这类“先统计再归一化”的算子为例，朴素实现把输入读两遍：第一遍求 max/均值/方差，第二遍才算结果。FP16 下每元素是 2 B 读两次加 2 B 写一次，共 6 B；把一块 tile 留在 [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer) 里，第二遍不再回 HBM，就只剩 2 B 读加 2 B 写，共 4 B。这是字节账，不是加速比——省下的流量能不能变成时间，还要看流水有没有被填满。

## 融合与低精度：直接改字节数

融合省掉的是中间张量的往返，但在 910B 上要算清省到哪一层。[Cube 计算单元](/npu-glossary/device-hardware/cube-unit) 的结果在 L0C，910B 的 [Fixpipe](/npu-glossary/device-hardware/fixpipe) 只能把 L0C 搬到 GM 或 L1；[AIV (Vector 核)](/npu-glossary/device-hardware/aic-aiv) 读不到 AIC 的 L1，所以对跨核交付来说这条路等价于落 GM，由 [L2 Buffer](/npu-glossary/device-hardware/l2-buffer) 吸收这一来一回，AIV 再用 MTE2 把结果搬进自己的 UB。MatMul 后接 BiasAdd、Gelu 这类融合，中间结果仍要走一次 GM，省下的是 HBM 往返与 kernel 启动，不是零成本。950 起 Fixpipe 增加了 L0C → UB 的通路，这一段才真正短一截（口径见[算子融合](/npu-glossary/device-software/operator-fusion)）。

纯 Vector 侧的融合没有这个限制，中间结果可以一直留在 UB 上：

```cpp
// 骨架：z = relu(x * y + x)，一个 tile 只碰三次 GM
// 省略 tiling 循环、多核切分、尾块与 32 B 对齐；不能直接编译
constexpr uint32_t TILE_BYTES = 16 * 1024;

extern "C" __global__ __aicore__ void fused_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t total)
{
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueX, inQueY;   // depth 写 1；双缓冲看 InitBuffer 的 num
    TQue<TPosition::VECOUT, 1> outQueZ;
    TBuf<TPosition::VECCALC> tmpBuf;             // 中间结果待在 UB，不落 GM
    pipe.InitBuffer(inQueX, 2, TILE_BYTES);
    pipe.InitBuffer(inQueY, 2, TILE_BYTES);
    pipe.InitBuffer(outQueZ, 2, TILE_BYTES);
    pipe.InitBuffer(tmpBuf, TILE_BYTES);         // 临时 buffer 也占 UB

    GlobalTensor<half> xGm, yGm, zGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, total);
    yGm.SetGlobalBuffer((__gm__ half*)y, total);
    zGm.SetGlobalBuffer((__gm__ half*)z, total);

    uint32_t tileLen = TILE_BYTES / sizeof(half);
    LocalTensor<half> tmp = tmpBuf.Get<half>();

    LocalTensor<half> a = inQueX.AllocTensor<half>();
    LocalTensor<half> b = inQueY.AllocTensor<half>();
    DataCopy(a, xGm[0], tileLen);                // MTE2 搬入，整条链只读这一次
    DataCopy(b, yGm[0], tileLen);
    inQueX.EnQue(a);
    inQueY.EnQue(b);

    LocalTensor<half> va = inQueX.DeQue<half>();
    LocalTensor<half> vb = inQueY.DeQue<half>();
    LocalTensor<half> out = outQueZ.AllocTensor<half>();
    Mul(tmp, va, vb, tileLen);                   // Vector：中间结果写 tmpBuf
    Add(out, tmp, va, tileLen);                  // 接着用，不回 HBM
    Relu(out, out, tileLen);
    outQueZ.EnQue(out);
    inQueX.FreeTensor(va);
    inQueY.FreeTensor(vb);

    LocalTensor<half> res = outQueZ.DeQue<half>();
    DataCopy(zGm[0], res, tileLen);              // MTE3 搬出，只写这一次
    outQueZ.FreeTensor(res);
}
```

低精度是另一把刀，效果直接落在字节上：FP16 换 FP8，同一个张量的字节数减半；再换 FP4 再减半。但 910B 的 Cube 支持 FP16/BF16/INT8，FP8/FP4 是 950 起才有的能力（见[量化](/npu-glossary/perf/quantization)），所以在 910B 上“换低精度”通常指走 INT8，而不是想当然地写 FP8。它也是唯一会改变数值结果的手段，放在最后做。

## Tiling、L2 复用与对齐：改访问方式

第三类手段不动字节总数，只动访问的形状。每块的大小（[分块 (Tiling)](/npu-glossary/device-software/tiling) 里的 `tileBytes`）不是自由参数，它由 UB 容量反推：910B 单核 UB 是 192 KB，两个输入队列加一个输出队列都开双缓冲，再算上示例里那份临时 buffer，预算就是 `(3 × 2 + 1) × tileBytes ≤ 192 KB`，每块上限约 27 KB；扣掉框架预留与尾块余量，落到 16–24 KB 更稳，本页示例取 16 KB，实占 112 KB。漏算临时 buffer 是这里的常见错误：只按队列算、还把 tile 顶到 32 KB，运行期申请 UB 时就会失败。切得太碎，搬运次数和每块的同步开销会涨回来；切得太大，第二份放不下，双缓冲直接失效。

L2 是这层优化的第二个抓手。910B 的 L2 是 192 MB、全芯片共享，不是每核 2 MB；让相邻的 AI Core 处理相邻 tile，一块数据就能在 L2 里被多次命中，各核处理相隔很远的数据则会把 192 MB 迅速冲掉。工作集远大于 L2 时（大模型训练是常态），这项收益明显缩水，所以它是“缓解”，不是“消除”。

对齐是最后一道关，过不了就是静默少搬：

| 目标存储 | 对齐 | 说明 |
|---|---|---|
| UB / L1 | 32 B | 逐元素算子最常踩 |
| L0A / L0B | 512 B | 按 16×16 分形搬运 |
| L0C | 64 B | FP32 累加值搬出 |

`DataCopy` 的 count 乘元素大小不满足对齐时，会按对齐粒度向下取整且不报错；尾块要单独用 `DataCopyPad` 补零搬入、按有效长度写回，细节见[访存连续性](/npu-glossary/perf/memory-coalescing)。布局同理：同一个逻辑矩阵用 ND 还是分形排布（GM→L1 是 NZ，L1→L0A/L0B 再转成 Zz/Zn），决定一次搬运能覆盖多少有效字节，也决定 MTE2 要不要在线做一次 ND→NZ 转换、`LoadData` 能不能按 16×16 整分形取块。

三笔账、两把刀（融合与低精度）、三个形状参数（tile、L2 复用含核间切分、对齐）合起来才算完整的访存优化。单独做任何一项都容易互相抵消：融合后 live tensor 变多，UB 里可能放不下双缓冲；tile 调大让 L2 命中变好，却先撞上 L0C 的容量上限。

## 相关链接

- [带宽受限](/npu-glossary/perf/memory-bound)
- [数据局部性](/npu-glossary/perf/data-locality)
- [算子融合](/npu-glossary/device-software/operator-fusion)
- [分块 (Tiling)](/npu-glossary/device-software/tiling)
- [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)

## 参考

- 华为 CANN《基本架构》（UB 192 KB / L1 512 KB / L0C 128 KB 与搬运通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN《DataCopy 接口》（对齐行为与 `DataCopyPad`）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0102.html>
