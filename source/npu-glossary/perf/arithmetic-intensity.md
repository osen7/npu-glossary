# 什么是算术强度？

算术强度（Arithmetic Intensity，AI）是算子每从 [HBM 高带宽内存](/npu-glossary/device-hardware/hbm) 搬运一个字节所完成的浮点运算次数，单位是 FLOPs/Byte。它决定算子在 [Roofline 模型](/npu-glossary/perf/roofline-model) 上落在带宽斜坡还是算力平台，是 Roofline 分析要先算的量。

![Roofline 示意：横轴为算术强度，纵轴为可达性能](../device-hardware/npu-roofline.svg)

> 示意图，未按比例；改编自 Williams、Waterman、Patterson (2008)。

## 定义与公式

```text
AI     = FLOPs / Bytes                     # 计算量 ÷ HBM 实际访存字节数
上限   = min(峰值算力, AI × 内存带宽)        # Roofline 不等式
平衡点 = 峰值算力 / 内存带宽                 # 斜坡与平台的分界
```

算这个比值有三条约定：

1. **FLOPs 按乘加各算一次**：`M×N×K` 的矩阵乘是 `2×M×N×K`；逐元素算子按元素数 × 每元素运算数算，`relu` 就是每元素 1 次比较。
2. **Bytes 按 HBM 的实际流量算，不是张量大小**。tiling 让同一块数据被重复读三次，就要算三次；命中 910B 那块 192 MB [L2 Buffer](/npu-glossary/device-hardware/l2-buffer) 的部分，不再计入 HBM 流量。
3. **精度要配套**。峰值用 FP16 口径，字节数就按 FP16 算。换成 FP8 时分子（FLOPs）不变、分母（字节数）减半，AI 翻倍；同时峰值算力要换成 FP8 口径，平衡点按新口径重算。

分子是“算得动多少”，分母是“喂得进多少”。AI 高说明算子吃算力，AI 低说明它吃带宽——两个方向的优化手段完全不同，先分清再动手。

## 矩阵乘与逐元素：差约四千倍

`M=N=K=4096` 的 FP16 矩阵乘：

- FLOPs = `2 × 4096³ ≈ 137 GFLOP`
- 最少访存 = 读 A、读 B（各 `4096² × 2 B ≈ 33.6 MB`）+ 写 C（FP32，`4096² × 4 B ≈ 67 MB`）≈ 134 MB
- AI ≈ `137e9 / 134e6 ≈ 1022 FLOPs/Byte`

同一颗 910B1 上的 `y = relu(x)`（FP16）：每元素读 2 B、写 2 B、算 1 次比较，AI = `1 / 4 = 0.25`。

1022 与 0.25 差约四千倍（三个半数量级），结论也正好相反。前者在 910B1（平衡点约 259）上算力受限，理论上能逼近峰值；后者在任何一代芯片上都带宽受限，把它的 tiling 调得再精细也不会变快，因为瓶颈根本不在算力。

差别来自缩放方式：矩阵乘计算量 O(N³)、访存 O(N²)，AI 随 N 线性增长；逐元素算子是 O(N) 对 O(N)，AI 恒定在“1 除以两倍的元素字节数”的量级——relu 读写各 2 B，所以是 0.25。这就是大模型里矩阵乘能吃满算力，而归一化、激活、残差相加只能在带宽上做文章的原因。

还有一层容易忽略：**全局 AI 是算子的属性，块内 AI 是 tiling 的属性**。把上面的矩阵乘切成 C 的 `baseM×baseN` 块，K 维再按 L1 容量切成 `K_tile` 逐段搬入——910B 的 L1 只有 512 KB，`128×4096×2 B` 的整段 K 就有 1 MB，放不下，`K_tile` 必须由 L1 容量反推。对每个 K 段，块内 AI = `baseM×baseN / (baseM+baseN)`（FP16 下 `K_tile` 被约掉），这个式子对逐段搬入同样成立。按 L0C 128 KB 反推，`baseM×baseN ≤ 32768`；取 16 的倍数如 `128×256`，块内 AI 只有约 85，`176×176` 也只有约 88，都低于平衡点 259。

也就是说，单看一块 tile 自己的搬运与计算，它永远是带宽受限的；全局那个 1022 能成立，靠的是同一份 A/B 被多个块复用时命中 192 MB 的 L2。这解释了大矩阵乘为什么对切分顺序这么敏感：切得好，L2 把重复读吸收掉；切得差，HBM 流量按块数翻倍，实测的有效 AI 就从 1022 掉到 85 这个量级。

## 平衡点表

平衡点 = 峰值算力 ÷ 内存带宽，算一次可以长期复用：

| 芯片 | 算力口径 | 峰值算力 | 带宽 | 平衡点（FLOPs/Byte） |
|---|---|---:|---:|---:|
| Ascend 910A | FP16 | 256 TFLOPS | 1.2 TB/s | 约 213 |
| Ascend 910B1 | FP16 | 414 TFLOPS | 1.6 TB/s | 约 259 |
| Ascend 950PR | FP8 | 1 PFLOPS | 1.6 TB/s | 约 625 |
| Ascend 950DT | FP8 | 1 PFLOPS | 4 TB/s | 约 250 |
| Ascend 960DT | FP8 | 2 PFLOPS | 9.6 TB/s | 约 208 |

参数口径见[芯片规格总表](/npu-glossary/specs)，其余 SKU 也在该页。这张表有三个结论：

- **平衡点整体在往上走**：910A 的 213 → 910B1 的 259 → 950PR 的 625。算力涨得比带宽快，同一个算子迁移过去更容易掉进带宽受限。
- **带宽补上来，平衡点就回落**：950DT 用 4 TB/s 拉回 250，960DT 用 9.6 TB/s 拉到 208。950PR 的带宽仍是 1.6 TB/s，所以它比 DT 更需要省带宽。
- **口径不能混**：950 的 1 PFLOPS 是 FP8 整芯片数字，拿 FP16 的 AI 去比 625 是错的；反过来，同一个算子换成 FP8 后字节数减半、AI 翻倍，也要重算。

一个粗糙但好用的换算：对 `N=K=4096` 的层、只计权重读取时，FP16 GEMV 的 AI 数值约等于批大小（每个权重字节被复用 B 次）。按这个粗算，910B1 上要 batch≈259 才够到平衡点——这就是 batch=1 的推理天然带宽受限的原因；真算时还要加上激活与输出的字节，门槛只会更低。展开见[带宽受限 (Memory Bound)](/npu-glossary/perf/memory-bound)。

## 相关链接

- [Roofline 模型](/npu-glossary/perf/roofline-model)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [算力受限](/npu-glossary/perf/compute-bound)

## 参考

- Williams、Waterman、Patterson《Roofline: An Insightful Visual Performance Model for Multicore Architectures》(2008)：<https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf>
- 本页芯片参数与平衡点：本站[芯片规格总表](/npu-glossary/specs)
