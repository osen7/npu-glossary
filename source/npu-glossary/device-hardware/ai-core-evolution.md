# 昇腾 AI Core 是如何演进的？

昇腾 AI Core 按产品代际演进。华为公开材料里没有“达芬奇 1.0 / 2.0 / 3.0”这种统一版本号，稳妥的写法是按芯片代际：310 → 910A → 910B/910C → 950 → 960 → 970。

## 代际总表

| 代际 | 代表芯片 | 时间 | 定位 | AI Core | 算力 | 内存 | 带宽 |
|---|---|---|---:|---|---:|---|---:|
| 边缘 | 310 | 2018 | 边缘推理 | 2 | 8–11 TFLOPS FP16 / 16–22 TOPS INT8 | 8 GB LPDDR4X | 51.2 GB/s |
| 边缘增强 | 310P | 2021 前后 | 服务器推理 | 8 | 70 TFLOPS FP16 / 140 TOPS INT8 | 24 GB LPDDR4X | 204.8 GB/s |
| 第一代训练 | 910A | 2019 | 云端训练 | 32 | 256 TFLOPS FP16 / 512 TOPS INT8 | 32 GB HBM2 | 1.2 TB/s |
| 第二代训练 | 910B1/B2/B3/B4 | 2022–2023 | 训练/推理 | 20–24 AIC | 280–414 TFLOPS FP16 | 32/64 GB HBM2e | 1.6 TB/s |
| 双 die | 910C | 2025 | 训练/推理 | 40–48 AIC（双 die） | 约 800 TFLOPS FP16（公开报道） | 128 GB HBM2e | 3.2 TB/s（公开报道） |
| 950 | 950PR / 950DT | 2026 | Prefill/推荐；Decode/训练 | 未公开 | FP8 1 PFLOPS / FP4 2 PFLOPS | 128 / 144 GB 自研 HBM | 1.6 / 4 TB/s |
| 960 | 960DT / 960PR | 2027（规划） | 训练/推理 | 未公开 | FP8 2 PFLOPS / FP4 4–8 PFLOPS | 288 / 192 GB | 9.6 / 2.4 TB/s |
| 970 | 970 | 2028（规划） | 训练/推理 | 未公开 | FP8 3.6 PFLOPS / FP4 14 PFLOPS | 288 GB | 14.4 TB/s |
| 980 | 980 | 2029（规划） | 未公开 | 未公开 | FP8 7.2 PFLOPS / FP4 28 PFLOPS | 384 GB | 未公开 |

## 三条演进主线

### 1. 精度：FP16/INT8 → FP8/FP4

910A/910B 的主力是 FP16/BF16/INT8；950 起原生支持 FP8、MXFP8、HiF8、MXFP4、HiF4，整芯片 FP8 算力到 1 PFLOPS，FP4 到 2 PFLOPS。低精度不是“免费加速”：需要量化、校准和精度评估，训练场景还要看梯度稳定性。

### 2. 内存：HBM2 → HBM2e → 自研 HBM

- 910A：HBM2，32 GB，1.2 TB/s。
- 910B：HBM2e，32/64 GB，1.6 TB/s。
- 910C：双 die，128 GB，3.2 TB/s（公开报道）。
- 950PR：自研 HiBL 1.0，128 GB，1.6 TB/s。
- 950DT：自研 HiZQ 2.0，144 GB，4 TB/s。
- 960DT：288 GB，9.6 TB/s；970：288 GB，14.4 TB/s。

带宽增长快于容量增长，说明大模型推理的瓶颈越来越偏向“喂数据”而不是“放参数”。

### 3. 编程模型：SIMD → SIMD/SIMT

910A/910B 的 Vector 是 SIMD；950 起支持 SIMD/SIMT 双模式，并提高 Vector 算力配比、把访存粒度从 512 B 细化到 128 B。对开发者的影响：

- 已有的 SIMD 算子需要按新指令集重调，不能假设二进制兼容；
- SIMT 模式更适合不规则/分支较多的访存模式，但需要新的并行划分思路；
- 低精度格式需要新的 tiling 和量化策略。

### 4. 互联与集群

910 系列用 HCCS/RoCE 做片间互联；950 的互联带宽提升到 2 TB/s，960 到 2.2 TB/s，970 到 4.4 TB/s。华为同时推超节点（SuperPoD）路线，用 8192 卡级别的整柜系统弥补单芯片差距；这类系统级数字口径复杂，本词典只在 [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950) 做定性描述。

## 910B 的 SKU 差异

910B 不是一颗芯片，而是 B1/B2/B3/B4 四个 SKU：

| SKU | AIC | FP16 | INT8 | 内存 |
|---|---:|---:|---:|---:|
| 910B1 | 24 | 414 TFLOPS | 828 TOPS | 64 GB |
| 910B2 | 24 | 376 TFLOPS | 752 TOPS | 64 GB |
| 910B3 | 20 | 313 TFLOPS | 626 TOPS | 64 GB |
| 910B4 | 20 | 280 TFLOPS | 560 TOPS | 32 GB |

写“910B 是 32 核 / 512 TFLOPS / 64 MB L2”都是错的：910B 没有 32 核 SKU，L2 是 192 MB，512 TFLOPS 不是它的档位。

## 950 的关键变化

- **算力口径换成 FP8/FP4**：1 PFLOPS FP8、2 PFLOPS FP4，不再用 FP16 做主轴。
- **自研 HBM**：HiBL 1.0 / HiZQ 2.0，摆脱对 HBM3e/HBM4e 的依赖。
- **SIMD/SIMT**：编程模型变化最大的一代。
- **两个 SKU 分工**：950PR 打 Prefill/推荐，950DT 打 Decode/训练。

## 相关链接

- [芯片规格总表](/npu-glossary/specs)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- [达芬奇架构](/npu-glossary/device-hardware/davinci-architecture)
- 华为全联接大会 2025 路线图：<https://zhidx.com/p/504914.html>
- 华为全联接大会 2026 更新：<https://www.icsmart.cn/142126/>
