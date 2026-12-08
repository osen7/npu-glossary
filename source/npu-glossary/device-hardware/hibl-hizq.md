# 什么是 HiBL / HiZQ？

HiBL 与 HiZQ 是华为为 [Ascend 950 系列 (Ascend 950)](/npu-glossary/device-hardware/ascend-950) 自研的两套[高带宽内存 (HBM)](/npu-glossary/device-hardware/hbm) 子系统，在 950 上替代 910A 所用的 HBM2 与 910B 所用的 HBM2e：950PR 配 HiBL 1.0，950DT 配 HiZQ 2.0。两者的容量与带宽见下表，数字出自华为全联接大会 2025，属发布会口径、本文引用媒体转述（[芯智讯](https://zhidx.com/p/504914.html)），逐项来源级别见[芯片规格总表](/npu-glossary/specs)。除此之外，华为没有公开它们的内部结构。

## 两个版本，两组数字

| | 950PR | 950DT |
|---|---|---|
| 内存 | HiBL 1.0 | HiZQ 2.0 |
| 容量 | 128 GB | 144 GB |
| 带宽 | 1.6 TB/s | 4 TB/s |
| 定位 | 推理 Prefill、推荐 | 推理 Decode、训练 |

算力、片间互联与上市时间不随内存子系统变，见 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)；950DT 于 2026-08 上线华为云（[报道](https://ai.zol.com.cn/1195/11955311.html)，原计划 2026 Q4）。

## 定位：一个省成本，一个要带宽

两个 SKU 使用同一计算核心，FP8/FP4 算力相同，公开资料里最大的差异就在内存子系统。

- **950PR + HiBL 1.0**：面向推理 Prefill 与推荐系统。Prefill 一次处理整段 prompt，算力密集、访存相对规整，带宽不是这一档的瓶颈（对照[带宽受限](/npu-glossary/perf/memory-bound)）；这一档对成本更敏感，华为的说法是用自研内存摆脱对 HBM3e/HBM4e 的依赖、降低成本。
- **950DT + HiZQ 2.0**：面向 Decode 与训练。Decode 每生成一个 token 都要把权重和 KV cache 读一遍，带宽直接决定 token 速率；训练还要更大的容量放激活与优化器状态，所以既要 144 GB 也要 4 TB/s。

版本号只到“1.0 / 2.0”这一层。公开资料没有说明 HiBL 与 HiZQ 是同一条产品线的两代，还是面向不同场景的两条并行路线，也没有说 HiZQ 是 HiBL 的继任者；能确认的只有容量、带宽和配套的 SKU。把 2.0 读成“第二代”属于推测。

## 容量与带宽各自约束什么

**容量**决定一张卡上能同时放下什么：参数、KV cache、激活值、优化器状态共享这 128 / 144 GB。950DT 比 950PR 多 16 GB，对长上下文 Decode 和大模型训练都是余量，但大模型仍要靠张量并行、流水并行、ZeRO 这类策略切分。

**带宽**决定数据供不供得上。Decode 是典型的[带宽受限 (Memory Bound)](/npu-glossary/perf/memory-bound) 场景，平衡点能直接说明这一点：950PR 约 625 FLOPs/Byte、950DT 约 250，算法与其余 SKU 见 [Roofline 模型 (Roofline Model)](/npu-glossary/perf/roofline-model)。算术强度落在平衡点以下的算子，加算力没用，先减访存。

按公布的容量与带宽把整块内存扫一遍，950PR 是 `128 GB ÷ 1.6 TB/s ≈ 80 ms`，950DT 是 `144 GB ÷ 4 TB/s ≈ 36 ms`。这只是时间量级参考，不是任何真实算子的下界：真实下界按这次计算实际读写的字节数算——比如 decode 每步几十 MB 的权重除以带宽，量级是几十微秒（算法见[带宽受限](/npu-glossary/perf/memory-bound)），访存总量再按实际复用率折算。

## 没变的部分：仍然过 L2 与 MTE

换的是片外颗粒和内存子系统，不是访问路径。计算单元依然不直连主存：

```text
HiBL / HiZQ（片外主存）
   ├─MTE2─▶ L1 ─MTE1─▶ L0A/L0B ─▶ Cube ─▶ L0C ─Fixpipe─▶ GM（950 起可到 UB）
   └─MTE2─▶ UB ─▶ Vector ─MTE3─▶ GM
```

两条路径都先经 [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)（多 AI Core 共享的硬件缓存，不能直接申请）。搬入由 [MTE 搬运引擎 (MTE)](/npu-glossary/device-hardware/mte) 的 MTE2 负责；Cube 路径的矩阵从 L1 再经 MTE1 进 L0A/L0B，结果由 [Fixpipe](/npu-glossary/device-hardware/fixpipe) 从 L0C 搬出；Vector 路径的结果由 MTE3 从[统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer) 搬回 GM。片上那层仍是 L1、UB 与 L0，950 的容量未公开。所以“HiBL 是片上缓存”“HiZQ 当 L1 用”都不成立——它们是片外主存，和 910B 的 HBM2e 在层次里的位置一样。

未公开的还有：DRAM 颗粒的堆叠层数与堆叠方式、TSV 与基底 die 的细节、封装形式、接口位宽与引脚速率、是否兼容 JEDEC 的 HBM 接口、访问延迟、功耗、ECC 细节、每 stack 容量。本词典的 [HBM](/npu-glossary/device-hardware/hbm) 页把 960/970 记为 HBM，但没注明代际，也没说它们是否属于 HiBL/HiZQ 之外的另一代，这一点本文不推断。同理，HiZQ 2.0 不能按 HBM4 反推：架构未公开，位宽与层数都不该按 JEDEC 标准去套。

## 相关链接

- 下一跳：[Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- [高带宽内存 (HBM)](/npu-glossary/device-hardware/hbm)
- 官方：华为 CANN《存储单元》（片上存储与片外内存的分层）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
