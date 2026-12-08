# 什么是数据局部性？

数据局部性（Data Locality）指一份数据在被逐出缓存或搬离片上之前被尽量多次使用：同一块反复用是时间局部性，相邻地址一起用是空间局部性。在昇腾上它衡量的不是某个“命中率”数字，而是“这份数据从 [HBM 高带宽内存](/npu-glossary/device-hardware/hbm) 搬到片上，一共服务了多少次计算”。

## 两种局部性，两个抓手

| 类型 | 含义 | 昇腾上的抓手 | 失效时的表现 |
|---|---|---|---|
| 时间局部性 | 同一块数据在短时间内被多次使用 | 权重常驻 UB 或 L1、把多次使用挪进同一个 kernel | 每用一次就回 HBM 读一次 |
| 空间局部性 | 相邻地址的数据被同一次搬运覆盖 | 连续大块 `DataCopy`、相邻核处理相邻[分块 (Tiling)](/npu-glossary/device-software/tiling)、按分形搬运 | 一次只搬几十字节，事务多、有效字节占比低 |

[L2 Buffer](/npu-glossary/device-hardware/l2-buffer) 是唯一由硬件自动缓存的层级；[L1 Buffer](/npu-glossary/device-hardware/l1-buffer)、[统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)、[L0 Buffer](/npu-glossary/device-hardware/l0-buffer) 都没有自动替换策略，放什么、什么时候覆盖，全由你的 `DataCopy` 与 `FreeTensor` 决定（层次关系见 [NPU 存储层次](/npu-glossary/device-hardware/memory-hierarchy)）。所以时间局部性在昇腾上不是“等缓存命中”，而是“主动把数据留住”：把权重搬进 UB 就一次不换，把中间结果留在片上就不落 GM。这里有个容量前提：910B 单核 UB 只有 192 KB、L1 512 KB（见[芯片规格总表](/npu-glossary/specs)），整份权重放得下才谈得上“常驻”；放不下就按 `baseK`/`baseN` 分块，复用退化为 L2 命中，或靠增大 batch 摊薄每次搬入的成本。这也是与 GPU 最容易搞混的地方——GPU 的 L1 有硬件替换，写错了只是慢；昇腾的 UB 里没搬进来的数据，根本不在那儿。

## 权重复用与 tile 相邻

decode 阶段的线性层是权重复用的极端例子：batch=1 的 GEMV 每生成一个 token 都要把整份权重读一遍，[算术强度](/npu-glossary/perf/arithmetic-intensity)只有 1 FLOPs/Byte，所以提高复用只有两条路：让一份权重服务更多 token（增大 batch，或连续处理多块激活），或让多个核共享权重在 L2 里的同一份副本（`4096²` FP16 权重的字节账与时间下限见[带宽受限](/npu-glossary/perf/memory-bound)）。

tile 相邻是空间局部性的落点。910B 的 L2 是 192 MB、全芯片共享，而 AIC 与 AIV 之间没有直连通道：Cube 的结果先落 GM、由 L2 吸收这一来一回，再被 AIV 用 MTE2 搬进 UB（见 [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)）。让两类核处理相邻 tile，中间结果才有机会留在 L2；让它们各算相隔很远的数据，这条“经 L2 交换”就退化成真的读写 HBM。

```cpp
// 骨架：以逐元素乘法示意“一份片上数据被多轮取用”；Matmul 的复用逻辑相同
// 前提：wLen ≥ xLen，且 W_TILE_BYTES 加其余队列放得进 192 KB UB
// 省略 tiling、尾块、权重 ND→NZ 的转换；不能直接编译
TPipe pipe;
TQue<TPosition::VECIN, 1> wQue, xQue;
TQue<TPosition::VECOUT, 1> yQue;
pipe.InitBuffer(wQue, 1, W_TILE_BYTES);   // 权重整个循环不换，一份就够
pipe.InitBuffer(xQue, 2, X_TILE_BYTES);   // 激活每轮都换，两份才盖得住搬运
pipe.InitBuffer(yQue, 2, X_TILE_BYTES);

LocalTensor<half> w = wQue.AllocTensor<half>();
DataCopy(w, wGm[0], wLen);                 // 整轮只搬这一次
wQue.EnQue(w);
LocalTensor<half> wKeep = wQue.DeQue<half>();   // 取到后不 Free，一直复用

for (uint32_t i = 0; i < nTiles; ++i) {
    LocalTensor<half> x = xQue.AllocTensor<half>();
    DataCopy(x, xGm[i * xLen], xLen);
    xQue.EnQue(x);
    LocalTensor<half> xin = xQue.DeQue<half>();
    LocalTensor<half> y = yQue.AllocTensor<half>();
    Mul(y, xin, wKeep, xLen);              // 同一份权重服务第 i 块激活
    yQue.EnQue(y);
    xQue.FreeTensor(xin);
    LocalTensor<half> yout = yQue.DeQue<half>();
    DataCopy(yGm[i * xLen], yout, xLen);
    yQue.FreeTensor(yout);
}
wQue.FreeTensor(wKeep);
```

这段用逐元素 `Mul` 只示意“同一份片上数据被多轮取用”，不代表线性层就是逐元素乘：Matmul 的权重常驻 L1、由 `Iterate` 反复读，份数的判断完全一样。`wQue` 的 num=1 也不是“忘了开双缓冲”：这份数据在整个循环里都不变，第二份只会白占 UB。份数跟着“换不换”走，不跟着“快不快”走；`TQue` 的模板参数是 depth（官方推荐 1），不控制份数。整份权重放不下 UB 时，`wQue` 里装的是当前 `baseK`/`baseN` 分块，`num=1` 仍然成立，只是复用范围缩到这一块。

## L2 192 MB 不是无限缓存

192 MB 听起来很大——比 910A 的 32 MB 大 6 倍——但它有三个硬边界：全芯片共享、被所有核的读写流一起挤占、容量固定且不可申请。910B 的 HBM 是 32/64 GB 量级（口径见[芯片规格总表](/npu-glossary/specs)），64 GB 就是 192 MB 的三百多倍；工作集一换，L2 只能留住“最近用过的那一段”，命中率随之下降。判断不能靠猜：msprof 加 `--sys-hardware=on` 看 HBM 实际读写字节，再加 `--ai-core=on --aic-metrics=PipeUtilization` 看 MTE2/MTE3 的忙碌度（见 [msprof](/npu-glossary/host-software/msprof)）；HBM 流量接近张量大小、搬运流水又贴着峰值，就说明复用没有发生。

也不要把它类比成 GPU 的 shared memory。shared memory 是块内线程共享、由程序员在 kernel 里分配的 scratchpad，按 block 划分；L2 是硬件自动缓存，没有“申请 L2”的 API，也没有“每个 block 分到多少 L2”这种配额。昇腾上真正对应 scratchpad 的是 UB：单核私有、必须显式 `DataCopy` 搬入、910B 上 192 KB，比 L2 小三个数量级。把这两个数字混着用，tiling 一定算错。

换到 950 要重新认识这份缓存：950 的 L2 容量未公开，公开资料只提到 HBM 带宽（950PR 1.6 TB/s、950DT 4 TB/s）与访存粒度从 512 B 细化到 128 B（见 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)）。按 192 MB 调好的核间切分不能直接搬过去，得按实测的 L2 命中率重排。

## 相关链接

- [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)
- [NPU 存储层次](/npu-glossary/device-hardware/memory-hierarchy)
- [访存优化](/npu-glossary/perf/memory-optimization)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [AIC 与 AIV](/npu-glossary/device-hardware/aic-aiv)

## 参考

- 华为 CANN《存储单元》：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
- 华为 CANN《基本架构》（L1/UB/L0 的显式搬运与容量）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
