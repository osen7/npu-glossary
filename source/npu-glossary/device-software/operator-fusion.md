# 什么是算子融合 (Operator Fusion)？

算子融合是把图里相邻的多个算子合并成一个 kernel 或一个更粗的任务，减少 kernel 启动次数和 HBM 往返。它解决的不是“算子算得慢”，而是“算子之间搬得太多”。

## 两种常见形态

| 形态 | 例子 | 收益 |
|---|---|---|
| 垂直融合 | Conv → BN → ReLU、MatMul → BiasAdd → Gelu | 中间结果留在片上，不写回 HBM |
| 水平融合 | 多个同 shape 的逐元素算子共享输入 | 一次搬入、一次搬出，减少重复读 |

GE 在图编译阶段做常量折叠、格式转换、算子融合和内存规划；哪些算子能融合、融合成什么样，取决于 dtype、shape、format、tiling 和算子实现是否支持。GE 内部的融合 pass 名称和策略未公开，不要照搬其它图执行框架的经验去推测。

## 910B 与 950 的关键差异

Cube 和 Vector 是两条流水。融合后要把 Cube 的结果交给 Vector 做激活/归一化，中间结果放在哪，直接决定融合能省多少：

- **910B**：Fixpipe 只能把 L0C 搬到 GM（L0C→GM/L1），AIV 再从 GM 用 MTE2 搬进 UB。所谓 Cube+Vector 融合，中间结果仍要过一次 GM/L2，省的是 kernel 启动和部分搬运，不是全部 HBM 往返。
- **950**：Fixpipe 新增 L0C→UB，Cube 的结果可以直接落到 Vector 的 UB 上，融合的收益更大；但 950 的 UB/L0 容量未公开，tiling 要重新算。

把 950 的“L0C→UB 融合”直接套到 910B，会写出不存在的通路；反过来，只按 910B 的 GM 往返去估 950 的收益，会低估融合价值。

## 什么时候值得融合

- **中间结果大**：融合后省下的 HBM 读写多，收益明显。
- **逐元素链长**：多个 Add/Mul/Relu 串在一起，融合后一次搬入搬出。
- **启动开销占比高**：小算子多、shape 小，kernel launch 和同步开销压过计算。
- **tiling 能对齐**：融合后的块仍放得进 UB/L0C；放不下就要拆，反而多一次搬运。

不值得融合的情况同样存在：融合后 live tensor 变多、UB 放不下双缓冲；dtype/format 冲突导致插入额外转换；融合核太大，编译时间和调试成本上升。

## 怎么验证

1. **数 HBM 字节**：融合前读几个张量、写几个；融合后中间结果是否真的不落 GM。
2. **看 kernel 数**：msprof timeline 里 kernel 之间的空隙是否减少。
3. **看流水**：Cube/Vector/MTE 的忙碌度是否提高，还是只是把瓶颈从 HBM 挪到了 UB。
4. **回归精度**：融合可能改变累加顺序/精度，FP16/BF16/FP8 下要单独比对。

## 相关链接

- [算子 (Operator)](/npu-glossary/device-software/operator)
- [流水线 (Pipeline)](/npu-glossary/device-software/pipeline)
- [Fixpipe 流水](/npu-glossary/device-hardware/fixpipe)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)
- [性能瓶颈分析](/npu-glossary/perf/performance-bottleneck)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
