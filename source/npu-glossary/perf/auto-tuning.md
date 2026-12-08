# 什么是自动调优？

自动调优（Auto-Tuning）是让工具代替人遍历一组候选实现与参数组合、在每个候选上真机跑一遍、把实测最优的那组固化下来的过程；[CANN](/npu-glossary/host-software/cann) 里承担这件事的是 AOE（Ascend Optimization Engine），它位于图引擎/算子库层。

## AOE 在 CANN 的哪一层

AOE 与 GE、NN、ATB 并列，属于图引擎/算子库层，不是运行时组件，也不在 kernel 里。它的工作方式是一个闭环：生成调优策略 → 编译 → 在运行环境上验证 → 按实测结果迭代 → 把最优策略写进知识库。它有三种模式：

| 模式 | 调什么 | 结果落在哪 |
|---|---|---|
| 子图调优（SGAT） | 子图的切分策略 | 子图知识库 |
| 算子调优（OPAT） | 单个融合算子的实现与 tiling 策略 | 算子知识库 |
| 梯度调优（GDAT） | 梯度 AllReduce 的融合与切分策略 | 调优后的策略，随训练过程生效 |

三种模式对应三类决策，跑一次算子调优不会顺带把子图切分调好。调优结果不是运行时改参数：它落在按 SoC 版本归档的知识库里，下次编译或构图时被读取。AOE 与 [msprof](/npu-glossary/host-software/msprof) 的分工是：msprof 说现在慢在哪，AOE 换一组参数再测。

## 搜的是什么：tiling 的决策变量

AOE 搜的是编译期的实现选择与 [分块 (Tiling)](/npu-glossary/device-software/tiling) 参数，不改[内核 (Kernel)](/npu-glossary/device-software/kernel)的代码。对 Cube 类算子，可搜的主要是这几个维度：

| 维度 | 含义 | 硬约束（910B） | 常见起点 |
|---|---|---|---|
| `baseM` / `baseN` | Cube 单次输出的块高/块宽 | `baseM × baseN × 4 B ≤ 128 KB`（L0C） | 128 × 256 正好用满 |
| `baseK`（A 侧） | A 矩阵每次搬入的深度 | `baseM × baseK × 2 B × depthA1 ≤ 64 KB`（L0A） | 64 |
| `baseK`（B 侧） | B 矩阵每次搬入的深度 | `baseK × baseN × 2 B × depthB1 ≤ 64 KB`（L0B） | 与 A 侧一致 |
| `num`（buffer 份数） | 每块开几份 buffer | `队列数 × num × tileBytes ≤ 192 KB`（UB） | 1 或 2 |
| `block_dim` | 用几个核 | 纯 Vector 48、纯 Cube 24、融合 24（AIC 数，AIV 按 1:2 展开；910B1） | 与 tile 总数匹配 |
| 切分方式 | 每核拿哪些 tile、尾块怎么处理 | 对齐与尾核 | 按 tile 均分 |

L0A/L0B 各 64 KB，两条约束都要乘 buffer 份数：开双缓冲（`depthA1=2`）时每份只有 32 KB，`baseK` 就得相应减半。完整推导见[分块 (Tiling)](/npu-glossary/device-software/tiling)，本页只留与搜索维度相关的几条。

```cpp
// 骨架：被搜参数的形状，不是 AOE 的调用接口；省略 MatmulType 别名与 GlobalTensor 构造，不能直接编译
GET_TILING_DATA(tilingData, tilingGm);       // kernel 只读 host 算好的 tiling
TCubeTiling& t = tilingData.matmulTiling;    // baseM/baseN/baseK、usedCoreNum、depthA1/depthB1 等字段
// AOE 搜的就是这组字段：t.baseM × t.baseN × sizeof(float) 必须 ≤ 128 KB
TPipe pipe;
Matmul<AType, BType, CType, BiasType> mm;
REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &t);   // 漏了这行，SetTensor/IterateAll 会在运行期失败
mm.SetTensorA(aGm);
mm.SetTensorB(bGm);
mm.IterateAll(cGm);
```

## 搜索空间从哪来

**可搜维度受算子工程 tiling 实现约束**：tiling 代码里写死了 `baseM`，这个维度就不会进候选，AOE 只能沿其余维度搜。想让某个维度可调，先让 tiling 把它算成变量。所以“调优没效果”有时不是 AOE 的问题，而是可搜的维度本来就只有一两个。

## 成本：组合数乘以单点验证

每个候选点都要编译、下发、在真机上跑一遍再测时间，单点成本远高于纯计算。总成本近似为：

```text
候选点数 = baseM 档数 × baseN 档数 × baseK 档数 × num 档数
总成本   ≈ 候选点数 × (编译时间 + 真机验证时间)
```

`block_dim` 通常由 tile 总数与启动类型决定，不单独进网格。四个连续维度各取 5 档就是 625 个点，一个 shape 一组，很快从“跑一晚”变成“跑一周”。调优模式本身也吃预算：`tune_optimization_level` 取 O1（高性能调优模式）或打开 `deeper_opat`（算子深度调优），耗时与 Host 内存占用都明显上升。可行的压缩办法有三条：

1. **先用容量约束砍掉不可行点**：`baseM × baseN` 超 L0C、`num × tileBytes` 超 UB 的组合根本不必编译。
2. **粗搜再细化**：先在大范围取稀疏点定位趋势，再在最优邻域加密，而不是一上来就全网格。
3. **缩到关键 shape**：按模型里耗时占比最高的几个 shape 调，其余沿用默认；调优要独占真机，别和训练任务抢卡。

## 验证与回归

调优结果必须验证，它只对“搜过的那组条件”负责：

- **同条件对比**：同一脚本、同一 shape、同一频率与功耗状态（同一机器、无其他进程抢 HBM），先看端到端，再看单算子；跨机器对比没有意义。
- **精度用例要重跑**：调优改的是 tiling 与实现选择，可能改变累加顺序和中间 Cast 的位置，数值未必逐位相同。
- **知识库按 SoC 版本归档**：换 SKU、换 CANN 或驱动版本后，旧知识库未必命中，命中率下降本身就是“该重调了”的信号。
- **回归要有固定 shape 集与门限**：每次升级后用同一组 shape 跑一遍，性能回退超过门限就回滚知识库，而不是靠人回忆“上次好像更快”。

知识库只在搜过的 shape 与 SoC 上有效：动态 shape 要按档位分别调，未覆盖的档位走默认策略。

## 什么时候不值得用

- **端到端瓶颈不在算子内**：通信等待、下发空隙、数据预处理占大头时，调 tiling 的收益被这些固定开销吃掉。
- **用的已经是调优过的库算子**：库里的实现本身就是调优产物，重调通常只能拿到几个点。
- **kernel 里参数写死**：没有搜索空间，跑 AOE 只是把同一个点测很多遍。
- **shape 极不固定**：搜过的点覆盖不到线上分布，收益无法预期。

判断顺序是先定性再定量：用 [Roofline 模型 (Roofline Model)](/npu-glossary/perf/roofline-model) 确认算子是不是算力/带宽受限，再用 msprof 看流水占比，最后决定要不要开。

## 从哪开始

命令行入口是 `aoe`，用 `--model` 指模型、`--job_type` 选调优类型；子命令、参数与默认值随版本变化，以对应版本的《AOE 调优工具用户指南》为准。顺序上先子图再算子：子图调优先定切分方式，算子调优才基于切分后的最终 shape 去搜；反过来做，会对着中间 shape 调优。梯度调优（GDAT）只在多卡训练、AllReduce 占比明显时才有意义。

## 相关链接

- [分块 (Tiling)](/npu-glossary/device-software/tiling)
- [内核 (Kernel)](/npu-glossary/device-software/kernel)
- [msprof 性能分析](/npu-glossary/host-software/msprof)
- [算子库](/npu-glossary/host-software/operator-library)
- [Roofline 模型](/npu-glossary/perf/roofline-model)

## 参考

- 华为 CANN《AOE 简介》（CANN 商用版 8.5.0，SGAT/OPAT/GDAT 与知识库）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/aoe/aoeep_16_001.html>
- 华为 CANN 工具指南 AOE 参数说明（`aoe` 命令行与 `--job_type` 等参数，CANN 8.0.RC1）：<https://www.hiascend.com/document/detail/zh/canncommercial/80RC1/devaids/auxiliarydevtool/atlasatc_16_0001.html>
- 昇腾 TensorFlow 适配《AOE 调优参数配置》（`tune_optimization_level` 的 O1/O2 与 `deeper_opat` 含义）：<https://www.hiascend.com/document/detail/zh/TensorFlowCommunity/81RC1alpha001/API/tfadapter2x/tfmigr2_tfadapi_0018.html>
