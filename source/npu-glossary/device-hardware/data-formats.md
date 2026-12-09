# 什么是低精度数据格式 (Low-Precision Data Format)？

低精度数据格式是用比 FP32 更少的位宽编码一个数的浮点或整数格式；昇腾用它压每个数的字节数，换带宽和 [Cube 计算单元 (Cube Unit)](/npu-glossary/device-hardware/cube-unit) 的算力。910B 只支持 FP16、BF16、INT8，950 起增加 FP8、MXFP8、HiF8、MXFP4、HiF4；HiF8/HiF4 是华为自研格式，公开资料没有完整位布局。

## 格式速查

分档规律是「字节数减半、指数与尾数重新分配」。字节数为编码长度，不含填充：

| 格式 | 字节/元素 | 典型指数/尾数 | 动态范围或精度特点 | 典型用途 |
|---|---:|---|---|---|
| FP16 | 2 B | 5 / 10 | 最大 65504，最小规格化 6.1e-5，易上溢 | 910B 训练/推理主力 |
| BF16 | 2 B | 8 / 7 | 范围同 FP32，有效位两三位十进制 | 大模型训练，省 loss scaling |
| FP8 E4M3 | 1 B | 4 / 3 | 最大 448，无 inf，最小 subnormal 约 2e-3 | 权重与激活的推理 |
| FP8 E5M2 | 1 B | 5 / 2 | 最大 57344，有 inf/NaN，尾数仅 2 位 | 梯度等范围优先的反向 |
| MXFP8 | 1 B + 1/32 B | E4M3 或 E5M2 + 每 32 元素一个 E8M0 | 块内共享 2 的幂 scale | 大模型分块量化 |
| MXFP4 | 0.5 B + 1/32 B | E2M1 + 每 32 元素一个 E8M0 | 元素最大 6，范围靠块 scale 补 | 权重压缩、带宽敏感解码 |
| HiF8 | 1 B | 未公开 | 自研；发布会口径称精度接近 FP16 | 950 起训练/推理 |
| HiF4 | 0.5 B | 未公开 | 自研 4 bit；数值行为以 CANN 9.x 为准 | 950 起低精度推理 |
| INT8 | 1 B | 定点 8 位 | 256 级，需要 scale/zero-point | 910B 量化推理 |

位宽减半，同一块 [统一缓冲区 (Unified Buffer)](/npu-glossary/device-hardware/unified-buffer) 能放两倍元素、搬运字节减半；「精度够不够」要按模型校准。MX 不是纯 1 B 或 0.5 B：每 32 元素另带 1 B 块 scale，MXFP8 实为 `(32+1)/32 = 8.25`、MXFP4 为 `(16+1)/32 = 4.25` bit/元素，容量估算要算上它和尾块。

## FP16 与 BF16：指数位换尾数位

FP16 是 1 位符号、5 位指数、10 位尾数：最大 65504，最小规格化数 6.1e-5，最小 subnormal 约 6e-8。尾数细，但范围只有约 6 个数量级，累加稍大就上溢。

BF16 把指数扩到 8 位、尾数压到 7 位：范围和 FP32 同量级，代价是相对误差约 2⁻⁸。所以训练常选 BF16，省掉与 loss scaling 缠斗；需要更细尾数才选 FP16。

910B 的 Cube 两样都支持，累加结果在 [L0C 累加器 (L0C Accumulator)](/npu-glossary/device-hardware/l0-buffer) 里保持 FP32，搬出时由 [Fixpipe 流水 (Fixpipe Pipeline)](/npu-glossary/device-hardware/fixpipe) 收窄。所以「输入 FP16」不等于「累加 FP16」：上溢多发生在写回，而非乘加。细节见[混合精度训练 (Mixed Precision Training)](/npu-glossary/perf/mixed-precision-training)。

## FP8：E4M3、E5M2 与 32 元素一块的 MX

FP8 只有 1 B，指数与尾数怎么分只有两种主流答案：

- **E4M3**：4 位指数、3 位尾数，最大 448，无 inf（全 1 尾数留给 NaN），适合权重与激活。
- **E5M2**：5 位指数、2 位尾数，最大 57344，保留 inf/NaN，范围接近 FP16 但尾数仅 2 位，适合梯度这类「范围比精度重要」的张量。

把 FP8 等同于 E4M3 是常见错误：后果是激活饱和或小梯度归零。

MXFP8/MXFP4 换了思路：元素格式仍是 E4M3/E5M2 或 E2M1，但**每 32 个连续元素共享一个 8 位 scale**，由 OCP 的 MX（Microscaling）规范定义。该 scale 只有指数位（E8M0，v1.1 起称 UE8M0），只能表示 2 的整数次幂，块内元素同乘 `2^k`。两条后果：

1. **块内动态范围仍由元素格式决定**。E2M1 只取 0、±0.5、±1、±1.5、±2、±3、±4、±6 几档，跨度超出尾数时块切得再细也没用。
2. **scale 不能微调**。整块只能抬或压一档 2 的幂，误差表现为「偏大一档或偏小一档」。

收益在粒度：激活里通道量级能差几个数量级，小块各自定 scale 才留得住小通道；代价是反量化要按块索引。

## 昇腾的支持矩阵与自研 HiF8/HiF4

| | 910B | 950PR / 950DT |
|---|---|---|
| 低精度格式 | FP16、BF16、INT8 | 另加 FP8、MXFP8、HiF8、MXFP4、HiF4 |
| 算力口径 | FP16（910B1 414 TFLOPS） | FP8 1 PFLOPS、FP4 2 PFLOPS（整芯片，发布会口径） |

950 的 FP8/FP4 是整芯片口径，AI Core 数量与每核算力未公开。Atlas 950DT 产品文档的单颗 FP8 是 919 TFLOPS（另一档 804），与发布会的 1 PFLOPS 属两套口径，引用时写清即可。

HiF8/HiF4 是自研格式，公开资料只给支持范围与定位：HiF8 在 950 上与标准 FP8 并列支持，发布会口径称其「精度接近 FP16」；HiF4 是 4 位格式，面向推理吞吐。**位布局（符号/指数/尾数各几位）、NaN 与 Inf 编码、舍入与饱和行为均未公开**，本页不填。写算子时不要把 E4M3/E5M2 的 448/57344 或 E2M1 的 6 套上去，数值行为以 CANN 9.x 文档为准。

工程上还要改两处：32 B 的 CO_SIZE 里 FP16 装 16 个元素、FP8 装 32 个、FP4 装 64 个，同样形状的 tile 元素翻倍，`baseM/baseN/baseK` 与 L0 容量约束要重算（见[分形格式 (Fractal Format)](/npu-glossary/device-hardware/fractal-format)），950 的分形尺寸与 FP4 取数方式未公开；910B 的收窄在 Fixpipe 上做、出口是 GM 或 L1，950 起多一条到 UB 的通路，放在搬出流水里比在 Vector 里再做一遍少一次读写。

## 量化、校准与溢出

量化的 scale 粒度决定了能留住多少有效位数：

| 粒度 | 覆盖范围 | 优点 | 代价 |
|---|---|---|---|
| per-tensor | 整个张量 | 实现最省，只乘一次 | 通道差异大时小通道被压成 0 |
| per-channel | 一个输出通道 | 权重侧常规做法 | 激活要另定策略 |
| per-block | 32 个连续元素 | 跟得上局部动态范围，MX 的粒度 | 反量化按块索引，scale 也占字节 |

校准（PTQ）用真实输入统计每层激活范围再折算 scale；校准集干净、线上有长尾最常见——范围估窄就上溢。QAT 把伪量化插进训练图，让权重适应舍入。CANN 侧入口是 [量化工具 (Quantization Tools)](/npu-glossary/host-software/quantization-tools)（AMCT），MindSpore 侧是 Golden Stick。

溢出与下溢分三种情况：

- **上溢**：FP16 超过 65504 变 inf；E4M3 超过 448 后按实现可能饱和或出 NaN；E2M1 上限只有 6，几乎必须靠块 scale。做法是按分位数定 scale 并留一次 clamp。
- **下溢**：FP16 在 6e-8 以下归零，反向梯度最容易踩；E4M3 最小 subnormal 约 2e-3，小梯度留不住。前者靠 loss scaling，后者靠 E5M2 或 per-block scale。
- **scale 越界**：E8M0 指数范围很宽，块 scale 极少越界；但它是 2 的幂，贴近上限会跳到下一档，块内元素被整体压小。

反量化就是「按块乘 scale 再收窄」：

```cpp
// 骨架：省略 tiling、GM 指针与 buffer 定义、事件同步与块循环，不能直接编译；
// 只演示单块乘 scale + FP32 → FP16，FP8 的 Cast 需 CANN 9.x 与 950。
#include "kernel_operator.h"
using namespace AscendC;

float blockScale = scaleGt.GetValue(blockIdx);             // 每 32 元素一个 scale
Muls(dstLocal, srcLocal, blockScale, blockLen);            // 逐元素乘
Cast(dstLocal, dstLocal, RoundMode::CAST_RINT, blockLen);  // 四舍六入五成双
DataCopy(dstGlobal[offset], dstLocal, blockLen);           // MTE3 搬回 GM
```

口径：低精度不保证更快。算子不支持、插入额外 Cast、或 scale 乘法落在 Vector 上，都可能让端到端持平甚至变慢；公开资料没有「换某个格式快几倍」的结论，只有实测（见[量化 (Quantization)](/npu-glossary/perf/quantization)）。

## 相关链接

- [量化 (Quantization)](/npu-glossary/perf/quantization)
- [混合精度训练 (Mixed Precision Training)](/npu-glossary/perf/mixed-precision-training)
- [Fixpipe 流水 (Fixpipe Pipeline)](/npu-glossary/device-hardware/fixpipe)
- [Ascend 950 系列 (Ascend 950 Series)](/npu-glossary/device-hardware/ascend-950)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 华为 CANN 文档总入口（Ascend C 数据类型与精度转换）：<https://www.hiascend.com/document>
- CANN Ascend C 精度转换指令（`Cast` 与 `RoundMode`）：<https://developer.huawei.com/consumer/cn/doc/hiai-references/cannkit-precision-conversion-instruction-0000002123077162>
