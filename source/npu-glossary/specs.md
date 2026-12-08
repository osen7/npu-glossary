# 昇腾芯片规格总表

本页是全书数字的**单一事实来源**：其他词条只引用这里的结论，不再各自维护一套参数。芯片参数随 SKU、板卡、频率和 CANN 版本变化，表内数据均标注口径；厂商未公开的项写“未公开”。

> 数据截至 2026-12。官方参数以华为/CANN 文档为准；“公开报道”来自华为全联接大会及主流媒体，已在文末给出链接。

## 一、310 / 910 系列

| 型号 | 定位 | AI Core | FP16 | INT8 | 内存 | 带宽 | 功耗 |
|---|---|---:|---:|---:|---|---:|---:|
| Ascend 310 | 边缘推理 | 2† | 8–11 TFLOPS | 16–22 TOPS | 8 GB LPDDR4X | 51.2 GB/s | 约 8–10 W |
| Ascend 310P | 边缘/服务器推理 | 8 | 70 TFLOPS | 140 TOPS | 24 GB LPDDR4X | 204.8 GB/s | 72 W |
| Ascend 910A | 云端训练 | 32 | 256 TFLOPS | 512 TOPS | 32 GB HBM2 | 1.2 TB/s | 310 W |
| Ascend 910B1 | 云端训练 | 24§ | 414 TFLOPS | 828 TOPS | 64 GB HBM2e | 1.6 TB/s | 约 310–350 W |
| Ascend 910B2 | 云端训练 | 24 | 376 TFLOPS | 752 TOPS | 64 GB HBM2e | 1.6 TB/s | 约 310–350 W |
| Ascend 910B3 | 云端训练 | 20 | 313 TFLOPS‡ | 626 TOPS | 64 GB HBM2e | 1.6 TB/s | 约 310–350 W |
| Ascend 910B4 | 推理 | 20 | 280 TFLOPS | 560 TOPS | 32 GB HBM2e | 1.6 TB/s | 约 310–350 W |
| Ascend 910C | 训练/推理 | 40–48（双 die）* | 约 800 TFLOPS* | 约 1600 TOPS* | 128 GB HBM* | 3.2 TB/s* | 未公开 |

† 310 的 AI Core 数量在不同资料中记为 1–2；算力也分 22/16/8 TOPS、11/8/4 TFLOPS 多档 SKU，表中给的是常见上限。
§ 910B1 的 AIC 数量有 24/25 两种公开说法；本表取 24。
‡ 910B3 的 FP16 算力在不同资料中有 313/320 TFLOPS 两种写法，差异来自频率口径。
\* 910C 由两颗 910B die 封装，厂商未发布完整规格；表中为公开报道的近似值，引用时请注明“公开报道”。

## 二、950 / 960 / 970 / 980 系列

| 型号 | 时间 | 定位 | FP8 | FP4 | 内存 | 带宽 | 互联 |
|---|---|---|---:|---:|---|---:|---:|
| Ascend 950PR | 2026 Q1 发布，2026-04 量产 | 推理 Prefill、推荐 | 1 PFLOPS | 2 PFLOPS | 128 GB HiBL 1.0 | 1.6 TB/s | 2 TB/s |
| Ascend 950DT | 原计划 2026 Q4；报道称 2026-08 上线华为云 | 推理 Decode、训练 | 1 PFLOPS | 2 PFLOPS | 144 GB HiZQ 2.0 | 4 TB/s | 2 TB/s |
| Ascend 960DT | 2027 Q1 | 训练/推理 | 2 PFLOPS | 4 PFLOPS | 288 GB | 9.6 TB/s | 2.2 TB/s |
| Ascend 960PR | 2027 Q3 | 推理 | 2 PFLOPS | 8 PFLOPS | 192 GB | 2.4 TB/s | 2.2 TB/s |
| Ascend 970 | 2028 | 训练/推理 | 3.6 PFLOPS | 14 PFLOPS | 288 GB | 14.4 TB/s | 4.4 TB/s |
| Ascend 980 | 2029（规划） | 未公开 | 7.2 PFLOPS | 28 PFLOPS | 384 GB | 未公开 | 未公开 |

互联口径：910B 整机 8 卡 Fullmesh 双向 392 GB/s；910C 整机 784 GB/s（公开报道，整机口径）；单条 HCCS link 速率未公开。

950 系列的两个版本使用同一计算核心，差异主要在内存子系统：950PR 用自研 HiBL 1.0，面向成本敏感的 Prefill/推荐；950DT 用 HiZQ 2.0，面向带宽敏感的 Decode/训练。**不要把这俩的内存参数写反**——这是中文报道里最常见的错误。

## 三、910A / 910B 片上存储

| 存储 | 910A | 910B | 作用 |
|---|---:|---:|---|
| L2 | 32 MB | 192 MB | 多 AI Core 共享，缓存 GM |
| L1 Buffer | 1 MB | 512 KB | Cube 输入中转（GM→L1→L0） |
| Unified Buffer (UB) | 256 KB | 192 KB | Vector/Scalar 的输入输出工作区 |
| L0A / L0B | 64 KB / 64 KB | 64 KB / 64 KB | Cube 左/右矩阵输入 |
| L0C | 256 KB | 128 KB | Cube 结果/累加器 |

910B 的 UB 192 KB、L1 512 KB、L0C 128 KB 来自 CANN 架构规格（NPU_ARCH 2201）。310 的 L2 为 8 MB（公开资料），310P 未确认；950/960 未公开。**UB 不是 L1**：两者是独立的物理存储，前者服务 Vector/Scalar，后者服务 Cube 的搬运链路。

950/960 系列的片上存储容量未在公开资料中完整披露，本文不填数字。

## 四、常见误传（已纠正）

1. **MTE 不是矩阵乘法引擎**。MTE 是 Memory Transfer Engine（搬运引擎），MTE1/2/3 是三条并行的数据通路，不是“三代矩阵乘法单元”。详见 [MTE](/npu-glossary/device-hardware/mte)。
2. **UB ≠ L1 Buffer**。把两者当成同一个东西，会导致容量表和数据通路全错。详见 [统一缓冲区](/npu-glossary/device-hardware/unified-buffer) 与 [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)。
3. **910B 不是 32 核、512 TFLOPS、64 MB L2**。910B 按 SKU 是 20–24 个 AIC、280–414 TFLOPS FP16、192 MB L2。
4. **310 不是“单核 32 TFLOPS”**。310 整芯才 8–11 TFLOPS FP16；310P 才是 70 TFLOPS / 140 TOPS 的 8 核产品。
5. **910B 的“512 TFLOPS”不是单核数字**。910B 全系没有 512 TFLOPS 的 SKU；这个数字更接近 910C（约 800 TFLOPS）与 950（1 PFLOPS）之间的量级。
6. **950 的 FP8/FP4 算力是整芯片口径**，不是单核；华为没有公开 950 的 AI Core 数量与每核算力。

## 参考

- 华为 CANN《存储单元》：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
- CANN 基本架构（UB 192 KB / L1 512 KB / L0C 128 KB）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为全联接大会 2025 昇腾路线图（950/960/970）：<https://zhidx.com/p/504914.html>
- 950DT 提前上线、144 GB / 4 TB/s：<https://ai.zol.com.cn/1195/11955311.html>
- 华为全联接大会 2026 更新（960/970/980）：<https://www.icsmart.cn/142126/>
- 910B 各 SKU 算力与板卡：<https://github.com/hicann/shmem/blob/master/.agents/skills/shmem-ops-design/references/hardware-architecture.md>
