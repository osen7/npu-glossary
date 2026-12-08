性能
====

性能章关注“算子/模型为什么慢、先优化哪里”：Roofline、算术强度、带宽/算力受限、访存连续性、延迟隐藏和瓶颈分析。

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
   性能瓶颈分析 <performance-bottleneck.md>

规划中
------

访存优化、数据局部性、流水线优化、多 Core 并行、稀疏化、混合精度训练、自动调优、任务调度。
