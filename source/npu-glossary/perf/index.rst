性能
====

性能章关注“算子/模型为什么慢、先优化哪里”：Roofline、算术强度、带宽/算力受限、访存连续性、延迟隐藏、利用率、量化，以及访存、局部性、流水线、多核、稀疏、混合精度和自动调优。

.. toctree::
   :maxdepth: 2
   :caption: 目录

   Roofline 模型 <roofline-model.md>
   算术强度 <arithmetic-intensity.md>
   带宽受限 (Memory Bound) <memory-bound.md>
   算力受限 (Compute Bound) <compute-bound.md>
   访存连续性与对齐 <memory-coalescing.md>
   延迟隐藏 <latency-hiding.md>
   AI Core 利用率 <ai-core-utilization.md>
   带宽利用率 <bandwidth-utilization.md>
   量化 <quantization.md>
   访存优化 <memory-optimization.md>
   数据局部性 <data-locality.md>
   流水线优化 <pipeline-optimization.md>
   多 Core 并行 <multi-core-parallelism.md>
   自动调优 <auto-tuning.md>
   任务调度 <task-scheduling.md>
   稀疏化 <sparsity.md>
   混合精度训练 <mixed-precision-training.md>
   性能瓶颈分析 <performance-bottleneck.md>
   性能分析案例 <performance-case.md>
