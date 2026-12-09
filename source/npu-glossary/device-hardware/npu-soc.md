# 什么是昇腾 SoC？

昇腾 SoC（System on Chip，片上系统）是把 AI Core 阵列、[AI CPU](/npu-glossary/device-hardware/ai-cpu)、总线与互联、内存控制器集成在一颗芯片上的完整系统；310/310P 还集成 DVPP。AI Core 只是其中一个部件，不能拿它代表整颗芯片。

## 一颗芯片上有哪些部件

| 部件 | 作用 | 备注 |
|---|---|---|
| AI Core 阵列 | Cube/Vector/Scalar 执行算子主体计算 | AIC 2–48；AIV 另计（910B1 48、910C 80–96） |
| AI CPU | 跑控制密集、动态 shape、非规则访存的算子 | 310 为 8 个 Cortex-A55，910 为多核 TaiShan |
| DVPP | 图像/视频预处理：解码、缩放、裁剪、色域转换 | 310/310P 集成；910 未公开 |
| BIU / NoC | AI Core 与 L2、片上网络的接口 | 见 [BIU 总线接口单元](/npu-glossary/device-hardware/bus-interface-unit) |
| L2 与内存控制器 | 共享缓存、HBM/LPDDR4X 控制器 | 910B 的 L2 为 192 MB |
| HCCS / PCIe | 片间互联与主机接口 | 见 [HCCS 片间互联](/npu-glossary/device-hardware/hccs) |

这些部件不是「可选配件」：AI Core 算得再快，也要 AI CPU 帮它处理不规整的算子、要内存控制器喂数据、要 PCIe 接受主机下发的任务。只抄算力数字会漏掉 AI CPU 和 DVPP——310 没有独立主机，正是这两块决定了它能不能单独接一路视频跑完推理。

## 310 / 310P：可独立成机的边缘 SoC

310 是能独立成机的边缘 SoC，CPU、DVPP、内存控制器都在片内，一颗芯片接上摄像头就能做推理：

| 项目 | 310 | 310P |
|---|---|---|
| AI Core | 2 | 8 |
| FP16 | 8–11 TFLOPS | 70 TFLOPS |
| INT8 | 16–22 TOPS | 140 TOPS |
| 内存 | 8 GB LPDDR4X | 24 GB LPDDR4X |
| 带宽 | 51.2 GB/s | 204.8 GB/s |
| 功耗 | 约 8–10 W | 72 W |
| 片内 CPU | 8 × Cortex-A55 | 未公开 |

310 的 AI Core 数在不同资料里记为 1–2，算力也分 22/16/8 TOPS 多档 SKU，上表取常见上限。把 310 的算力写成 32 TFLOPS 是常见的张冠李戴：310 整芯才 8–11 TFLOPS，两者差 3–4 倍，不是「差一个数量级」。

310 把 CPU、DVPP、内存控制器都放进一颗芯片，是为了在摄像头、边缘盒子这类没有独立主机的场景里单独工作：DVPP 先把视频流解码、缩放到模型输入尺寸，AI CPU 处理不规整的后处理（NMS、动态 shape 之类），AI Core 只做规整的卷积和矩阵乘。三者通过片内总线和共享内存交换数据，不经过主机——这也是「边缘 SoC」和「训练卡」最本质的区别：前者要能独立成机，后者默认主机在旁边。

## 910：训练芯片的 SoC 形态

910 的组成重点完全不同：AI Core 数量多、片上存储大、内存换成 HBM、增加 HCCS 片间互联，AI CPU 也从 Cortex-A55 换成华为自研的 TaiShan 核。

| 项目 | 910A | 910B |
|---|---|---|
| AI Core | 32 个同构核 | 20–24 个 AIC + 40–48 个 AIV |
| FP16 | 256 TFLOPS | 280–414 TFLOPS（按 SKU） |
| 内存 | 32 GB HBM2 | 32 / 64 GB HBM2e |
| 带宽 | 1.2 TB/s | 1.6 TB/s |
| 片内 CPU | 多核 TaiShan | 多核 TaiShan |

910C 是两颗 910B die 封装在一起（约 800 TFLOPS FP16、128 GB，公开报道），它已经不是单 die SoC，跨 die 访问要走封装内互联，延迟和带宽都与片内不同。910 的公开框图以 AI Core、AI CPU、HBM、HCCS 为主，DVPP 是否集成未公开；不要因为 310 有 DVPP 就假设 910 也有。

## AI CPU 与 AI Core 的边界

> **重要纠正**：AI CPU 是 SoC 级的通用 CPU 集群，**不在 AI Core 内部**；AI Core 里那个负责循环、分支、地址计算的是 [Scalar 单元](/npu-glossary/device-hardware/scalar-unit)。

| | Scalar 单元 | AI CPU | 主机 CPU |
|---|---|---|---|
| 位置 | AI Core 内部 | SoC 内独立集群 | 节点里的 x86/鲲鹏 |
| 数量级 | 每个 AI Core 一个 | 8 核（310）；910 未公开确切核数 | 数十核 |
| 跑什么 | 单个算子内的控制流 | 独立算子、控制密集任务 | 框架、下发、数据准备 |
| 谁来调度 | 编译器生成 | 图引擎 / runtime | 操作系统 |

把三者混在一起，会直接写错三类结论：以为「AI Core 里有个 AI CPU 跑控制流」，于是把 kernel 内的 Scalar 开销算到 AI CPU 头上；以为「AI CPU 负责 HCCL 路由」，而集合通信实际由 HCCL 库、runtime 和互联硬件完成；以为「DVPP 是 AI Core 的单元」，而它在 SoC 层级，服务的是推理前后的图像/视频数据处理。

950 的 SoC 组成、AI CPU 核数与是否集成 DVPP 均未公开，公开材料只覆盖算力、内存、互联和 SIMD/SIMT 编程模型。

## 相关链接

- [AI Core](/npu-glossary/device-hardware/ai-core)
- [AI CPU](/npu-glossary/device-hardware/ai-cpu)
- [Scalar 单元](/npu-glossary/device-hardware/scalar-unit)
- [BIU 总线接口单元](/npu-glossary/device-hardware/bus-interface-unit)
- [HCCS 片间互联](/npu-glossary/device-hardware/hccs)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 昇腾 310 产品页（渠道设备，22/16 TOPS 与 LPDDR4X 规格）：<https://www.hiascend.com/poweredbyascend/hardware/anqing>
- 昇腾 910 架构白皮书（32 核、256 TFLOPS、HBM2 1.2 TB/s）：<https://www-file.huawei.com/admin/asset/v1/pro/view/6ca306adab0a4852bacffce25f5573ec.pdf>
