# 什么是 Scalar 计算单元？

Scalar 单元是 AI Core 内负责标量运算和控制流的模块：循环、分支、地址计算、流水同步都由它发起。它不承担大规模数值计算，但决定了 Cube/Vector 能不能被喂饱。

## 它做什么

- **控制流**：`for`、`if`、`while`，以及 tiling 循环。
- **地址计算**：计算 GM/UB/L1/L0 的偏移，发起 `DataCopy`。
- **同步**：通过 `SetFlag`/`WaitFlag` 或 `PipeBarrier` 协调 MTE、Vector、Cube 流水。
- **标量算术**：循环变量、索引、少量标量参数。

## 编程方式

Ascend C 里 Scalar 代码是隐式的：你写的 `for` 循环和地址计算会被编译成 Scalar 指令。

```cpp
for (int32_t i = 0; i < tileNum; ++i) {
    int32_t offset = i * tileLen;
    // DataCopy / Add / Matmul ...
}
```

同步有两种写法：

```cpp
// 同一流水内保证顺序
PipeBarrier<PIPE_V>();

// 跨流水：手动事件（TQue 场景由框架自动插入）
event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
SetFlag<HardEvent::MTE2_V>(eventId);
WaitFlag<HardEvent::MTE2_V>(eventId);
```

`barrier(PIPE_V)` 不是 Ascend C 的接口；`PIPE_V` 是 Vector 流水，`PIPE_MTE2/MTE3` 是搬运流水，三者不能混着等。

## 性能影响

- **标量指令挤占发射槽**：循环里做除法、取模、复杂地址计算，会拖慢整体流水。
- **分支代价高**：动态分支会让编译器难以展开循环；能静态化就静态化。
- **同步不是越多越好**：每次 `SetFlag/WaitFlag` 都有开销，能合并的同步合并。
- **地址预计算**：把循环内不变的偏移提到循环外，减少 Scalar 运算。

## 与 AI CPU 的区别

| | Scalar 单元 | AI CPU |
|---|---|---|
| 位置 | 每个 AI Core 内部 | SoC 内的通用 CPU 集群 |
| 作用 | 算子内部的控制/地址/同步 | 运行独立算子、控制密集任务 |
| 编程 | Ascend C 编译器生成 | AI CPU 算子 / 图引擎调度 |

Scalar 是“算子内的调度员”，AI CPU 是“芯片上的通用处理器”，两者层级不同。

## 950 系列

950 引入 SIMD/SIMT 双模式，公开资料没有披露 Scalar 单元的细节；已有的控制流写法大概率仍适用，但同步/流水行为需要以 CANN 9.x 文档为准。

## 相关链接

- [AI Core](/npu-glossary/device-hardware/ai-core)
- [AI CPU](/npu-glossary/device-hardware/ai-cpu)
- [Vector 计算单元](/npu-glossary/device-hardware/vector-unit)
- [Ascend C](/npu-glossary/device-software/ascend-c)

## 参考

- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
