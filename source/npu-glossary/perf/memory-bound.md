# 什么是带宽受限？

带宽受限（Memory Bound）指算子的耗时由内存带宽而不是算力决定：当[算术强度 (Arithmetic Intensity)](/npu-glossary/perf/arithmetic-intensity)低于芯片平衡点时，[Cube](/npu-glossary/device-hardware/cube-unit) 算得再快也没用，数据来不及从 [HBM 高带宽内存](/npu-glossary/device-hardware/hbm) 搬上来。

![Roofline 示意：带宽受限落在左侧斜坡上](../device-hardware/npu-roofline.svg)

> 示意图，未按比例；改编自 Williams、Waterman、Patterson (2008)。

## 症状：三个证据一起看

单个利用率数字很容易骗人，带宽受限要靠几条证据交叉确认：

| 观察项 | 带宽受限的表现 |
|---|---|
| 算术强度 | 低于平衡点：910B1（FP16）约 259、950DT（FP8）约 250，其余 SKU 与口径见[算术强度](/npu-glossary/perf/arithmetic-intensity)页 |
| HBM 实测带宽 | 接近标称值（910B 1.6 TB/s、950DT 4 TB/s、960DT 9.6 TB/s） |
| 流水状态 | MTE2/MTE3 长期排队，Cube/Vector 有明显的空闲窗口 |
| 算子形态 | 逐元素、归一化、激活、softmax、batch=1 的 GEMV、纯权重加载 |

看到 Cube 忙碌率低就断定“算力没喂饱、该优化计算”，是这一章最常见的误判：带宽受限时 Cube 本来就在等数据，加算力只会让它等得更久。用 msprof 的 timeline 看 MTE2/MTE3 是否持续忙碌、HBM 读写是否顶到峰值，比看一个百分比可靠。

## 优化手段

| 手段 | 做什么 | 代价 / 边界 |
|---|---|---|
| 算子融合 | 相邻小算子合成一个 kernel，中间结果留在 UB，不落 HBM | kernel 变大，UB 压力上升 |
| Tiling | 按 UB/L1 容量切块，让片上复用最大化 | 切太碎会增加搬运次数与同步开销 |
| L2 复用 | 多核读同一份权重/激活，尽量命中 910B 的 192 MB L2 | 工作集远大于 L2 时基本无效 |
| 减少读写 | 原地更新、去掉 FP32 中转张量、避免多余转置 | 受算子语义限制 |
| 低精度 | FP16 → FP8，字节数减半、AI 翻倍；FP4 再减半 | 要校准，精度损失需评估 |
| 提高批大小 | 每个权重字节服务更多 token，把 AI 抬到平衡点以上 | 受显存容量与延迟指标约束 |

按性价比排序，通常先融合、再 tiling、最后才动精度——精度是唯一会改变数值结果的选项。

融合为什么有效，可以按字节数直接算。`z = relu(x + y)`，FP16：拆成两个算子时，`add` 读 x、读 y、写中间结果共 6 B/元素，`relu` 再读中间结果、写 z 共 4 B/元素，合计 10 B/元素；融合成一个 kernel 只需读 2 个张量、共 4 B，加写 1 个张量、2 B，合计 6 B/元素，HBM 流量降到 60%。FLOPs 还是 2 次/元素，计算复杂度没变，省下来的全是带宽。

```cpp
// 骨架：z = relu(x + y)，一块 tile 的搬入 / 计算 / 搬出
// 省略 tiling 循环、尾块对齐、多核边界；不能直接编译
constexpr uint32_t TILE_BYTES = 16 * 1024;

extern "C" __global__ __aicore__ void add_relu_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t total)
{
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueX, inQueY;
    TQue<TPosition::VECOUT, 1> outQue;
    pipe.InitBuffer(inQueX, 2, TILE_BYTES);
    pipe.InitBuffer(inQueY, 2, TILE_BYTES);
    pipe.InitBuffer(outQue, 2, TILE_BYTES);

    GlobalTensor<half> xGm, yGm, zGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, total);
    yGm.SetGlobalBuffer((__gm__ half*)y, total);
    zGm.SetGlobalBuffer((__gm__ half*)z, total);

    uint32_t tileLen = TILE_BYTES / sizeof(half);
    uint32_t perCore = total / GetBlockNum();
    uint32_t offset = GetBlockIdx() * perCore;

    LocalTensor<half> a = inQueX.AllocTensor<half>();
    LocalTensor<half> b = inQueY.AllocTensor<half>();
    DataCopy(a, xGm[offset], tileLen);      // MTE2
    DataCopy(b, yGm[offset], tileLen);      // MTE2
    inQueX.EnQue(a);
    inQueY.EnQue(b);

    LocalTensor<half> va = inQueX.DeQue<half>();
    LocalTensor<half> vb = inQueY.DeQue<half>();
    LocalTensor<half> out = outQue.AllocTensor<half>();
    Add(out, va, vb, tileLen);              // Vector
    Relu(out, out, tileLen);                // Vector：结果在 UB 上直接接着算
    outQue.EnQue(out);
    inQueX.FreeTensor(va);
    inQueY.FreeTensor(vb);

    LocalTensor<half> res = outQue.DeQue<half>();
    DataCopy(zGm[offset], res, tileLen);    // MTE3
    outQue.FreeTensor(res);
}
```

`block_dim` 要按 AIV 数配（910B1 是 24 个 AIC / 48 个 AIV，取[规格总表](/npu-glossary/specs)口径，另有 25/50 的说法），并按核把 `total` 切分干净；上面只完成了一块 tile，循环体和尾块处理写在骨架省略的部分里。

## 例子：同一个 GEMV 在 910B 与 950 上

取 `N=K=4096` 的 FP16 权重矩阵做 batch=1 的 GEMV，也就是 decode 阶段的一个线性层：

- 权重字节数 = `4096² × 2 ≈ 33.6 MB`，每生成一个 token 都要完整读一遍；
- 计算量 = `2 × 4096² ≈ 33.5 MFLOP`；
- AI = 1 FLOPs/Byte，远低于 910B1 的 259。

时间下限完全由带宽给出：`33.6 MB ÷ 1.6 TB/s ≈ 21 µs`，而 `33.5 MFLOP ÷ 414 TFLOPS ≈ 0.08 µs`——算力只占千分之四，剩下全是等待。

换成 950 就能看出两代产品的定位差异：

| 芯片 | 带宽 | 这份权重的加载下限 | 对 decode 的意义 |
|---|---:|---:|---|
| Ascend 910B1 | 1.6 TB/s | 约 21 µs | 基线 |
| Ascend 950PR | 1.6 TB/s | 约 21 µs | 带宽没变，decode 不会更快；1 PFLOPS 主要留给 Prefill |
| Ascend 950DT | 4 TB/s | 约 8.4 µs | 带宽 2.5×，decode 的延迟下限同比下降 |

这就是“提高算力不解决问题”的量化版本：950PR 的 1 PFLOPS 是 FP8 口径，910B1 的 414 TFLOPS 是 FP16 口径，两者不能直接比大小；同精度下的算力提升另算，但这个算子始终是 21 µs。平衡点越高，落进带宽受限的算子越多——950PR 的 625 来自“算力翻倍、带宽不变”，它对带宽的敏感度比 910B1 更高。

还有一个反向判据：带宽受限的时间下限是可以算出来的，就是 `字节数 ÷ 带宽`。如果实测比这个下限慢好几倍，那多半不是带宽受限，而是下发开销、同步空泡或小算子调度在拖时间，这种情况再优化访存也没用，得去看[性能瓶颈](/npu-glossary/perf/performance-bottleneck)里的其他分类。

反过来，实测贴着下限跑，说明带宽已经被吃满，方向就只剩两个：少搬（融合、低精度、L2 复用）或者换带宽更高的芯片。这也是 Decode 场景更认 950DT 的 4 TB/s、而不是 950PR 算力的原因。

## 相关链接

- [算术强度](/npu-glossary/perf/arithmetic-intensity)
- [算力受限](/npu-glossary/perf/compute-bound)
- [Roofline 模型](/npu-glossary/perf/roofline-model)
- [性能瓶颈](/npu-glossary/perf/performance-bottleneck)

## 参考

- 芯片带宽与算力口径：本站[芯片规格总表](/npu-glossary/specs)
- msprof timeline 数据总表字段说明（CANN 8.5.0）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/Profiling/atlasprofiling_16_0059.html>
