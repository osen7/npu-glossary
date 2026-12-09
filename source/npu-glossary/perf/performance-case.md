# 如何做一次端到端性能分析？

[端到端性能分析 (End-to-End Performance Analysis)](/npu-glossary/perf/performance-bottleneck) 是先把一个算子的字节账和[算术强度 (Arithmetic Intensity)](/npu-glossary/perf/arithmetic-intensity) 折算成理论下限、再用 [msprof](/npu-glossary/host-software/msprof) 的实测数据确认瓶颈落在哪条流水上的过程。本页用一个 decode 阶段的线性层走完这条链路。**全文数字都是算例与理论下限，不是任何机器上的实测值。**

## 第一步：先算出字节账和两个下限

取 decode 阶段的一个线性层：权重 FP16、`N=K=4096`、`batch=1`。它每生成一个 token，都要把整份权重从 [HBM 高带宽内存 (HBM)](/npu-glossary/device-hardware/hbm) 完整读一遍。

| 量 | 算式 | 结果（算例下限） |
|---|---|---:|
| 权重字节数 | `4096² × 2 B` | 约 33.6 MB |
| 计算量 | `2 × 4096²` | 约 33.5 MFLOP |
| 算术强度 | `33.5e6 ÷ 33.6e6` | 约 1 FLOPs/Byte |
| 带宽下限 | `33.6 MB ÷ 1.6 TB/s` | 约 21 µs |
| 计算下限 | `33.5 MFLOP ÷ 414 TFLOPS` | 约 0.08 µs |

算力口径取 910B1 的 FP16 414 TFLOPS、带宽 1.6 TB/s（见[芯片规格总表](/npu-glossary/specs)）。两个下限差约 260 倍：21 µs 里，Cube 理论上只忙 0.4%，其余时间都在等数据。算术强度 1 与 910B1 的平衡点 259 差两个多数量级，结论直接落在[带宽受限 (Memory Bound)](/npu-glossary/perf/memory-bound) 一侧。

这笔账只计了权重：输入向量约 8 KB、输出同量级，不到 33.6 MB 的千分之一；与实测对照时要补上这两笔。

## 第二步：确认瓶颈在 HBM，而不是算力

判据不是“Cube 忙不忙”，而是“什么变，21 µs 才跟着变”。把 910B1 换成 950DT 的 4 TB/s，同一份权重的加载下限降到约 8.4 µs；把权重从 FP16 换成 INT8，字节数减半，下限降到约 10.5 µs。反过来，把算力换成更高口径，21 µs 纹丝不动——时间不由算力给出。

批大小会同时改两边。`batch=B` 时权重字节不变、计算量按 B 线性增长，计算下限（算例）依次是：B=1 约 0.08 µs、B=8 约 0.65 µs、B=64 约 5.2 µs、B=256 约 21 µs。带宽下限始终是 21 µs，到 B≈259（正好是平衡点）两条线追平，再往上瓶颈才换到算力侧。

```cpp
// 骨架：把 batch=1 的 GEMV 交给 Cube，按 Matmul 高阶接口写
// 省略 host 侧 TCubeTiling 计算、workspace 申请、M=1 按 16×16×16 分形的补齐与 SetTail、多核切分；不能直接编译
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;
using AType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;

extern "C" __global__ __aicore__ void gemv_kernel(
    GM_ADDR x, GM_ADDR w, GM_ADDR y, GM_ADDR tilingGm)
{
    TPipe pipe;
    TCubeTiling tiling;   // 骨架省略：从 tilingGm 读出 tiling 到这里的细节
    GlobalTensor<half> xGm, wGm;
    GlobalTensor<float> yGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, 4096);
    wGm.SetGlobalBuffer((__gm__ half*)w, 4096 * 4096);
    yGm.SetGlobalBuffer((__gm__ float*)y, 4096);

    Matmul<AType, BType, CType, CType> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
    mm.SetTensorA(xGm);     // 激活 1×4096
    mm.SetTensorB(wGm);     // 4096×4096 的权重
    mm.IterateAll(yGm);     // 经 Fixpipe 搬出
}
```

Cube 的最小计算粒度是 16×16×16 分形，M=1 要补齐到分形边界再算，多出来的是无效计算；这是 GEMV 在 Cube 上“算得快但用不上”的另一半原因——不是算力不够，是这点活不值得动用矩阵单元。

## 第三步：四条优化路径，只看预期趋势

四条路径改的量不同，趋势也不同；下表给方向与量级，不是加速比承诺。

| 手段 | 改哪个量 | 预期趋势 | 边界 |
|---|---|---|---|
| 增大 batch | 分子随 B 线性增长，分母几乎不变 | 单 token 摊到的权重字节按 1/B 下降；21 µs 这个下限本身不动 | B 到 259 附近计算下限追平带宽下限，瓶颈换边；受显存容量与延迟指标约束 |
| [权重量化 (Quantization)](/npu-glossary/perf/quantization) | 分母减半 | 下限随字节近似等比下降，INT8 约 10.5 µs | 910B 的 Cube 支持 FP16/BF16/INT8，FP8/FP4 是 950 起；反量化与精度损失要单独核 |
| [算子融合 (Operator Fusion)](/npu-glossary/device-software/operator-fusion) | 访问形状：kernel 数与中间张量 | kernel 间空隙与中间结果往返变少；这一层的 33.6 MB 不变 | 910B 的 Fixpipe 只到 GM/L1，Cube→Vector 的中间结果仍要过一次 GM |
| L2 复用 | 访问形状：重复读的命中率 | 多核读同一份权重时，HBM 实测字节低于“字节数 × 核数” | 单层 33.6 MB 小于 [L2 Buffer](/npu-glossary/device-hardware/l2-buffer) 的 192 MB，但整模型权重远大于 L2，逐层流式读会把 L2 冲掉 |

四条里最容易误判收益的是 L2 复用。**单层 33.6 MB 装得下 192 MB 的 L2，不等于权重能常驻 L2**：decode 逐层往前走，每层都带来自己那份权重，前一层会被换出，跨 token 复用基本不成立。L2 真正吸收的是多个核、多个 tile 对同一份数据的重复读；batch=1 按 N 切分给各核，每核读的是不同列，本来就不重复，此时 L2 帮不上忙。

融合同理：把残差相加、归一化并进同一个 kernel，省的是几个 kernel 的启动与中间张量往返；中间张量只有几十 KB，对 33.6 MB 没有影响。它的收益要看端到端——这一层若已贴着 21 µs，融合只能压掉下限之外的开销。

## 第四步：用 msprof 验证三组证据

```bash
# CANN 8.x；开关名与指标名随版本变化，以《性能调优工具用户指南》为准
msprof --application="python run.py" --output=./prof_out \
       --ai-core=on --aic-metrics=PipeUtilization --sys-hardware=on
```

采完对着三组证据看，缺一组都可能判错：

| 观察项 | 怎么读 | 算例下的预期 |
|---|---|---|
| HBM 实际读写字节 | 与 33.6 MB 比 | 明显高出 → 重复读、没对齐或写放大；贴着 33.6 MB → 已经到下限 |
| MTE2 忙碌度 | GM→片上的搬入流水 | 应接近饱和；长期空闲说明 [tiling](/npu-glossary/device-software/tiling) 太碎或同步点在等 |
| MTE3 忙碌度 | 片上→GM 的搬出流水 | 这个 shape 输出只有几 KB，接近空闲是正常的，不是缺陷 |
| AI Core 利用率 | AIC 与 AIV 分开看 | Cube 忙碌率极低属于**预期**，不是要修的问题 |

[MTE 搬运引擎 (Memory Transfer Engine)](/npu-glossary/device-hardware/mte) 的忙碌度比 AI Core 利用率更早给出答案：带宽受限时，MTE2 会持续排队，而 Cube 大段空转。看到 Cube 空闲就去加算力、调 tiling，是这条链路上最常见的误判。

反过来，如果实测比 21 µs 慢好几倍，且 HBM 字节远低于 33.6 MB，那就不是带宽受限，而是下发开销、同步空泡或小算子调度在拖时间，得回到[性能瓶颈分析](/npu-glossary/perf/performance-bottleneck)里换一个分支查。

## 这个算例的边界

- 全篇是理论下限：不含 kernel 下发、tiling 迭代、尾块对齐、同步空泡，也不含频率与功耗墙。
- 414 TFLOPS 与 1.6 TB/s 是标称峰值，实际可达值更低；[AI Core 利用率](/npu-glossary/perf/ai-core-utilization) 也不该拿固定百分比当目标。
- 结论随带宽走、不随算力走：同样的权重放到 4 TB/s 的 950DT 上是约 8.4 µs。
- 本页没有实测数字：要看一台机器的真实表现，按第四步采一次，用实测字节替换 33.6 MB、实测带宽替换 1.6 TB/s 重算下限。

## 相关链接

- [算术强度](/npu-glossary/perf/arithmetic-intensity)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [性能瓶颈分析](/npu-glossary/perf/performance-bottleneck)
- [msprof](/npu-glossary/host-software/msprof)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 华为 CANN《性能调优工具用户指南》（msprof 采集开关与指标口径）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/Profiling/atlasprofiling_16_0001.html>
- 华为 CANN《基本架构》（Cube 分形粒度与 L1/L0C 容量）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
