术语表
======

本页给出核心术语的一句话定义，便于按字母/拼音查找。详细展开见对应词条。

.. glossary::
   :sorted:

   AI Core
      昇腾 NPU 执行算子计算的基本单元，内部包含 Cube、Vector、Scalar 和 L0/L1/UB。

   AI CPU
      昇腾 SoC 内的通用 CPU 集群，运行控制密集、动态 shape 等不适合 Cube/Vector 的算子。

   AIC / AIV
      910B 起分离部署的 Cube 核（AIC）与 Vector 核（AIV），AIV 数量约为 AIC 的 2 倍。

   Ascend C
      华为昇腾的 C++ 算子编程模型，显式管理片上存储和搬运流水。

   AscendCL
      CANN 的主机侧 C/C++ API，管理设备、上下文、流、内存、模型和算子执行。

   BIU
      Bus Interface Unit，AI Core 与 NoC/L2 之间的总线接口单元。

   CANN
      Compute Architecture for Neural Networks，昇腾的异构计算软件栈。

   Cube
      矩阵乘加单元，以 16×16×16 分形为基本粒度，输入来自 L0A/L0B，结果写 L0C。

   Fixpipe
      把 L0C 结果搬到 UB 或 GM 的流水，可顺带做量化/格式转换。

   HBM
      High Bandwidth Memory，昇腾训练芯片的片外高带宽主存。

   HCCL
      Huawei Collective Communication Library，昇腾的多卡/多机集合通信库。

   L0 Buffer
      Cube 专用片上存储，分 L0A、L0B、L0C。

   L1 Buffer
      Cube 的输入中转存储，910A 为 1 MB、910B 为 512 KB；不是 UB。

   L2 Buffer
      多 AI Core 共享的片上缓存，910A 32 MB、910B 192 MB。

   MTE
      Memory Transfer Engine，数据搬运引擎；MTE1/2/3 是三条并行搬运通路，不是矩阵乘法引擎。

   Roofline
      用“峰值算力”和“带宽 × 算术强度”给出性能上界的模型。

   Scalar
      AI Core 内负责循环、分支、地址计算和流水同步的标量单元。

   SIMD / SIMT
      单指令多数据 / 单指令多线程；950 起昇腾同时支持两种模式。

   TBE
      Tensor Boost Engine，基于 TVM 的早期算子开发框架；新算子建议用 Ascend C。

   Tiling
      把大张量切成适合片上存储的块，并决定搬运/计算顺序。

   UB
      Unified Buffer，Vector/Scalar 的工作区；910A 256 KB、910B 192 KB。注意与互联协议 UnifiedBus 区分。

   UnifiedBus / 灵衢
      华为的芯片间/超节点互联协议，不是 Unified Buffer。

   Vector
      执行 SIMD 向量运算的单元，操作数在 UB 上。

   HiBL / HiZQ
      华为自研 HBM：HiBL 1.0 用于 950PR，HiZQ 2.0 用于 950DT。
