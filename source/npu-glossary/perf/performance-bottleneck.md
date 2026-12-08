# 什么是性能瓶颈？

性能瓶颈（Performance Bottleneck）是整条执行链路里最先饱和的那一环：它决定端到端时间，优化别处基本不会变快。性能工作的大部分时间不是“优化”，而是确认瓶颈究竟在哪一环。

## 一条可复现的分析链路

顺序不要打乱：**Roofline 定性 → msprof timeline 定量 → 定位热点算子 → 改一个变量 → 回归验证**。

1. **Roofline 定性**：先算这个算子的[算术强度](/npu-glossary/perf/arithmetic-intensity)，和芯片平衡点比。910B1（FP16）约 259、950DT（FP8）约 250，口径见算术强度页的平衡点表。低于平衡点先怀疑带宽，高于平衡点先怀疑算力与流水。
2. **msprof 拿 timeline**：别只看总耗时，要看 MTE2/MTE1/Cube/Fixpipe/MTE3 各条流水的忙碌与等待，以及 HBM 读写带宽、L2 命中率。定性判断在这里被证伪或证实。`--ai-core` 默认是 off，不开它只拿得到任务级耗时，采不到流水数据：
   ```bash
   # CANN 8.x；开关名与指标名随版本变化，以《性能调优工具用户指南》为准
   msprof --application="python run.py" --output=./prof_out \
          --ai-core=on --aic-metrics=PipeUtilization --sys-hardware=on
   ```
   若所用版本的 `--application` 不接受带空格的命令串，把脚本放到命令末尾：`msprof --ai-core=on --aic-metrics=PipeUtilization --sys-hardware=on --output=./prof_out python run.py`。
3. **定位热点算子**：按算子耗时排序，只优化排在最前面的几个。占比 2% 的算子优化 50%，端到端也只省 1%。
4. **一次只改一个变量**：tiling 参数、`block_dim`、`InitBuffer` 的 num、精度，改一个测一次。同时改三个，回归时说不清是谁的功劳，也复现不出来。
5. **回归**：同样的输入形状、同样的 CANN 版本、同样的机器状态（频率、温度、有没有别的进程抢 HBM）；看多次运行的中位数，不要拿单次最好成绩当结论。

开工前先建一个基线：同一份输入、同一版 CANN、同一台机器上跑三次取中位数，把算子耗时表和 HBM 实测带宽记下来。没有基线的优化等于没有回归，你分不清“快了 5%”和“环境温度与频率是否一致”。

## 常见瓶颈分类

| 类型 | 典型症状 | 先看什么 | 首选手段 |
|---|---|---|---|
| [算力受限](/npu-glossary/perf/compute-bound) | Cube 接近打满，HBM 带宽远低于标称 | Cube 忙碌率 | 提利用率、降精度、减少无效计算 |
| [带宽受限](/npu-glossary/perf/memory-bound) | HBM 带宽顶满，计算单元等数据 | MTE2/MTE3 忙碌率 | 融合、tiling、L2 复用 |
| 搬运开销 | 事务多、单次搬运小、stride 大 | 平均单次搬运字节数 | 连续化、对齐、合并搬运 |
| 同步空泡 | 各流水都有空闲，事件等待占比高 | timeline 上的空隙 | 双缓冲、检查 `SetFlag`/`WaitFlag` |
| 并行度不足 | 部分核空闲，尾核拖长整体 | `block_dim` vs 物理核数 | 按算子类型配核、重新切分 |
| Scalar 瓶颈 | Vector/Cube 都闲，标量段串行 | Scalar 占比 | 地址预计算、去循环内分支 |
| 下发与框架开销 | 单算子很快，端到端慢 | 算子之间的空隙 | 融合、批处理、图模式 |
| 通信等待 | 多卡时 timeline 上有大段等待 | HCCL 耗时占比 | 通信与计算重叠、调切分 |

前两行是算力与带宽两个经典分支，后面几行是昇腾上同样高频、却常被归错类的部分。

## 三个容易踩的坑

**把所有问题都归为算力。** Cube 忙碌率低更可能是等数据、等事件、等核，而不是算力不够。判据是“加算力会不会变快”：换低精度或换更高算力的 SKU 后时间同比下降，才算真的算力受限；换了没变，就别再往这个方向投入。

**拿单算子指标代替端到端。** 例如单算子快了 30%、端到端只快 3%，说明瓶颈在算子之间——下发、同步、H2D 拷贝、通信。这类问题在 timeline 上表现为大段空隙，在算子耗时表里完全看不出来。

**把标称峰值当成可达值。** 峰值是标称值，频率、功耗墙、指令效率都会让它缩水。Roofline 给的是上界，不是承诺；用实测替换标称值再算一遍平衡点，结论往往更接近现场。

## 相关链接

- [算力受限](/npu-glossary/perf/compute-bound)
- [带宽受限](/npu-glossary/perf/memory-bound)
- [Roofline 模型](/npu-glossary/perf/roofline-model)
- [算术强度](/npu-glossary/perf/arithmetic-intensity)
- [延迟隐藏](/npu-glossary/perf/latency-hiding)

## 参考

- msprof timeline 数据总表字段说明（CANN 8.5.0）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/Profiling/atlasprofiling_16_0059.html>
- 芯片算力、带宽与平衡点口径：本站[芯片规格总表](/npu-glossary/specs)
- Williams、Waterman、Patterson《Roofline: An Insightful Visual Performance Model for Multicore Architectures》(2008)：<https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf>
