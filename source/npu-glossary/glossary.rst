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
      把 L0C 结果搬到 GM 的流水，可顺带做量化/格式转换；950 起支持 L0C → UB。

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

   算子
      在设备侧完成一次具体计算的实现单元；可以是框架算子、CANN 算子库算子或自定义 Ascend C 算子。

   内核
      Ascend C 的 kernel 函数，用 extern "C" __global__ __aicore__ 声明，参数是 GM_ADDR 与 tiling。

   流水线
      MTE2、Vector/Cube、MTE3 等硬件流水在事件同步下重叠执行；靠 TQue 深度和 buffer 份数控制。

   双缓冲
      用两份 buffer 做 ping-pong，让下一块搬入与当前块计算重叠；`InitBuffer` 的 num=2 即可，`TQue` 的 depth 保持 1。

   数据搬运
      用 DataCopy/LoadData 在 GM、L1、L0、UB 之间搬数据；分别由 MTE2、MTE1、MTE3 执行。

   同步
      用 TQue 的 EnQue/DeQue 或 SetFlag/WaitFlag、PipeBarrier 约束流水顺序；不是 barrier(PIPE_*)。

   ATC
      Ascend Tensor Compiler，把 ONNX/Caffe/TensorFlow 模型编译成昇腾 .om 离线模型的工具。

   msprof
      CANN 自带的性能采集与分析工具，输出 timeline 与 summary，用来定位算子、搬运和同步瓶颈。

   Runtime
      CANN 的运行时层，管理 device、context、stream、event 和内存，AscendCL 在其上封装。

   驱动
      设备驱动与固件层，负责设备管理、内存映射和任务提交；不是 CANN Runtime。

   PyTorch NPU
      通过 torch_npu 把 PyTorch 张量和算子落到昇腾设备；迁移时要处理 dtype、contiguous、动态 shape 和 HCCL 初始化。

   算术强度
      FLOPs / Bytes，决定算子在 Roofline 上落在带宽斜坡还是算力平台。

   带宽受限
      算子性能受 HBM/L2 带宽限制；优化方向是融合、tiling、减少读写和低精度。

   算力受限
      算子性能受 Cube/Vector 算力限制；优化方向是提高利用率、减少无效计算和同步。

   延迟隐藏
      用流水重叠、双缓冲和足够大的 tile 把搬运/计算延迟盖住；昇腾没有统一的占用率指标。

   访存连续性
      一次搬运的地址连续、起始地址与长度对齐；是否高效更依赖 DataCopy 的参数与对齐。

   性能瓶颈
      用 Roofline 判断带宽/算力受限，再用 msprof timeline 定位到具体流水和算子。

   HCCS
      Huawei Cache Coherence System，昇腾节点内 CPU–NPU、NPU–NPU 的缓存一致性高速互联。

   分形格式
      Cube 操作数的分块布局，A2 上 A 用 Zz、B 用 Zn、C 用 Nz；950 的左矩阵改用 Nz。

   存储层次
      GM/HBM → L2 → L1/UB → L0 的多级结构；L1/UB/L0 显式管理，L2 是硬件缓存。

   SoC
      片上系统，集成 AI Core、AI CPU、DVPP、BIU/NoC、内存控制器和 HCCS/PCIe。

   内存管理
      Ascend C 在 kernel 初始化阶段用 TPipe/TQue/TBuf 划好片上 buffer，运行期只复用不 malloc。

   张量
      数据指针 + shape + dtype + 排布 + 存储空间的组合；GM 上是 GlobalTensor，片上为 LocalTensor。

   算子融合
      把相邻算子合成一个 kernel 或粗任务，减少启动次数和 HBM 往返。

   DVPP
      310/310P 上的图像视频预处理硬件，负责解码、编码、缩放、裁剪、色域转换。

   AI Core 利用率
      AIC/AIV 忙碌时间占比；要区分真忙与等数据，不能只看一个百分比。

   带宽利用率
      实际 HBM/L2 流量与理论峰值的比值，用来判断是否带宽受限。

   量化
      把 FP32/FP16 压成 INT8/FP8/FP4，用更少字节换带宽和算力；需要 scale/校准/算子支持。

   算子库
      CANN 预实现并调优的算子集合，分 NN/BLAS/ATB/DVPP/HCCL 等层。

   编译器
      模型走 ATC 生成 om，算子走 bisheng/ccec 生成算子包；两条路径别混。

   量化工具
      把模型压成 INT8/FP8/FP4 的工具链，CANN 侧是 AMCT，MindSpore 侧是 Golden Stick。

   调试工具
      按框架、CANN 日志、设备健康、msprof 分层排查的工具组合。

   MindSpore
      华为的开源深度学习框架，默认 Graph Mode，多卡走 HCCL。

   算子调度
      图编译期由 GE 决定算子顺序、融合、切分与引擎分工；和运行时 task 调度不是一层。

   访存优化
      减少 HBM 流量、提高复用与对齐，让带宽受限算子少搬字节。

   数据局部性
      让相邻核/相邻 tile 复用 L2 与片上数据，减少 HBM 往返。

   流水线优化
      用 num=2 双缓冲、合适 tile 和更少同步点，把搬运与计算重叠起来。

   多 Core 并行
      按 AIC/AIV 配 block_dim、均衡切分数据，并用 HCCL 扩展到多卡。

   自动调优
      用 AOE 等工具搜索 tiling/实现组合，真机验证后固化最优策略。

   任务调度
      Runtime 把 kernel、搬运、event、通信排进 stream，决定入队顺序与并发。

   稀疏化
      剪掉零元素并用压缩格式/跳零算子减少乘加与字节；昇腾没有公开的统一 2:4 指令。

   混合精度训练
      FP16/BF16 前向反向 + FP32 master weights/loss scaling，兼顾吞吐与稳定性。

   低精度数据格式
      FP16/BF16、FP8、MXFP8/MXFP4 与华为自研 HiF8/HiF4；位宽、范围与 scale 方式决定精度和带宽。

   950 迁移
      把 910B 算子按 CANN 9.x 重编译、重算 tiling，并处理 SIMD/SIMT、FP8/FP4 与 Fixpipe 通路差异。

   多机多卡排障
      按 rank/建链、网络、HCCL、设备健康、日志分层定位多机训练故障。

   性能案例
      用字节账、Roofline 和 msprof 走完一次端到端性能分析；本词典里的数字标为算例，不是实测。

   CANN 版本矩阵
      芯片、驱动/固件、CANN、框架适配层四层版本的对齐关系；以官方配套表为准。

   张量视图
      对已有内存的带类型/长度/位置解释，不拥有 buffer；偏移、重解释和整块复制是不同操作。
