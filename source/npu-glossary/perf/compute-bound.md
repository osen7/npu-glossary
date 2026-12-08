# 什么是算力受限？

算力受限（Compute Bound）指算子的耗时下限由峰值算力决定：当算术强度高于芯片平衡点时，瓶颈在 [Cube](/npu-glossary/device-hardware/cube-unit) 或 [Vector 计算单元](/npu-glossary/device-hardware/vector-unit) 的运算流水上，而不是数据搬运上。

## 症状：算力受限长什么样

| 观察项 | 算力受限的表现 |
|---|---|
| 算术强度 | 高于平衡点：910B1（FP16）约 259、950DT（FP8）约 250、960DT（FP8）约 208；口径见[算术强度](/npu-glossary/perf/arithmetic-intensity)页 |
| 计算单元 | Cube 忙碌率接近打满，空闲周期很少；Vector 算子则表现为指令发射连续 |
| HBM 带宽 | 明显低于标称值，MTE2 有稳定的空闲窗口 |
| 算子形态 | 大矩阵乘、卷积、prefill 阶段的注意力、批量大的 GEMM |
| 换算力的反应 | 换更低精度或更高算力的 SKU，时间同比下降 |

最后一条是最硬的判据：真的算力受限，把 FP16 换成 FP8、或者换到算力更高的芯片，时间会跟着降；如果换了没变，瓶颈就不在算力。

## 优化手段

| 手段 | 做什么 | 注意 |
|---|---|---|
| 提高 Cube 利用率 | baseM/baseN 取 16 的倍数、K 维切块让 MTE2 与 Cube 重叠、把 L0C 用满 | L0C 128 KB 决定 baseM×baseN 的上限 |
| 提高 Vector 利用率 | 向量化长度取满、减少标量循环、访存连续 | Vector 主要受 UB 带宽与指令发射率限制 |
| 减少无效计算 | 尾块用 `DataCopyPad` 或掩码按有效长度计算，padding 不写回；去掉重复的归一化 | M/N/K 尽量取 16 的倍数，硬件补零也是要花周期的 |
| Tiling | 提高每块数据的片上复用，减少等搬运的停顿 | 切太细会让搬运与同步开销吃掉收益 |
| 低精度 | FP16 → FP8/FP4，同样的 Cube 周期算更多元素 | 950 的 1 PFLOPS 是 FP8 口径，FP16 未单独公布 |

第一行值得单独算一遍。910B 的 L0C 是 128 KB，FP32 累加时：

```text
baseM × baseN × sizeof(FP32) ≤ 128 KB
→ baseM × baseN ≤ 32768，例如 128 × 256
```

块再大，一次矩阵乘就要拆成多轮累加，Cube 的流水会频繁启停；块太小，每次搬入的数据不够喂满流水，MTE2 的请求数又上去了。tiling 的目标是把 L0C 用满，同时让 L1 放得下 K 维的双缓冲。

尾块也要算进来：M/N 不是 16 的倍数时，用 `DataCopyPad` 或掩码按有效长度计算，padding 只负责让搬运对齐、不参与累加也不写回。补零和截断的具体做法见[访存连续性](/npu-glossary/perf/memory-coalescing)。

## 不要把所有问题都归为算力

“Cube 没打满 = 算力不够”是最容易走偏的一步，它会让你去换芯片、换精度，而真正的问题在原地不动。以下五种情况，Cube 忙碌率都很低，但没有一种该按算力受限处理（展开见[性能瓶颈](/npu-glossary/perf/performance-bottleneck)）：

- **同步空泡**：`SetFlag`/`WaitFlag` 或 `TQue` 用法不当，Cube 在等事件而不是算不动。特征是 Cube 与 MTE 同时低，timeline 上是大段空隙。先查[延迟隐藏](/npu-glossary/perf/latency-hiding)，再谈算力。
- **搬运粒度太碎**：每块只搬几百字节，事务数爆炸，Cube 一直在等下一块。这是访存问题，去看[访存连续性](/npu-glossary/perf/memory-coalescing)。
- **Scalar 成为串行段**：循环里做除法、取模、分支，标量流水排满，Cube 和 Vector 都闲着。地址预计算、去掉循环内分支即可，与算力无关。
- **并行度不足**：`block_dim` 没按算子类型配——纯 Vector 要用 AIV 数、纯 Cube 用 AIC 数、融合算子用 AIC+AIV 组合数（910B1 是 24 个 AIC / 48 个 AIV，取[规格总表](/npu-glossary/specs)口径，另有 25/50 的说法）；配错会超发或让一半核闲着。也可能是 M 太小，切不出足够多的 block，尾核拖长整体时间。
- **等通信**：多卡训练时 timeline 上有大段 HCCL 等待，单卡算力再高也用不上。

判断顺序建议是：先看 timeline 上 Cube 到底在等谁（数据、事件、还是核），再看单核算力有没有吃满，最后才怀疑峰值算力本身。Roofline 判据给的是“理论上该是什么受限”，不是“实测一定是什么受限”。

还要把 Cube 受限与 Vector 受限分开。Cube 受限看矩阵乘利用率，手段是 tiling、L0C 复用、K 维切块；Vector 受限看 UB 带宽与指令发射率，手段是向量化长度、减少标量循环、连续访存。昇腾没有 GPU 那种统一的“算力利用率”口径，把两者合成一个百分比，结论会失真。

## 相关链接

- [带宽受限](/npu-glossary/perf/memory-bound)
- [算术强度](/npu-glossary/perf/arithmetic-intensity)
- [延迟隐藏](/npu-glossary/perf/latency-hiding)
- [性能瓶颈](/npu-glossary/perf/performance-bottleneck)

## 参考

- 片上存储容量、AIC/AIV 数量与算力口径：本站[芯片规格总表](/npu-glossary/specs)
- 华为 CANN《硬件实现：基本架构》（UB/L1/L0C 容量与分工）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
