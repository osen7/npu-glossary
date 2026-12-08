# 什么是任务调度？

任务调度（Task Scheduling）在昇腾上指 [CANN Runtime](/npu-glossary/host-software/runtime) 把算子、搬运、事件和通信这些 task 排进 stream 队列、按序下发到设备执行的机制；它决定“谁先跑、谁等谁、哪些能同时跑”，不决定“跑哪个算子、要不要融合”。

## 队列里的四类 task

stream 是异步 task 队列，event 是流内/流间的同步点，两者的接口见 [AscendCL](/npu-glossary/host-software/ascendcl) 与 [CANN Runtime](/npu-glossary/host-software/runtime)。本页关心的是排进队列的东西：task 是一次 kernel 执行、一次 memcpy 或一次通信调用，单 task 原子、粒度不可再分。按内容分四类：

| task | 内容 | 顺序由什么决定 |
|---|---|---|
| kernel task | 一次 [内核 (Kernel)](/npu-glossary/device-software/kernel) 执行 | 所在 stream 的入队顺序 |
| 搬运 task | H2D / D2H / D2D 拷贝 | 同上 |
| event task | record 或 wait 一个 event | 与成对的 record/wait 配合 |
| 通信 task | [HCCL](/npu-glossary/host-software/hccl) 集合操作 | 挂在调用者指定的 stream 上排队 |

HCCL 的集合操作默认挂在调用者指定的 stream 上排队，完成顺序同样由流决定；图模式下是否另排通信流、能否与计算重叠，随 CANN 版本与产品形态变化，以对应版本文档为准，不宜写成通则。

## 异步的代价

下发接口返回只代表 task 成功入队，真正的执行错误要等到同步点才暴露。`aclrtMemcpy` 是**默认同步**的接口，`aclrtMemcpyAsync` 才按 stream 异步；销毁 stream 也会等其中任务结束。这类调用放进循环体，流水就断一次，异步版本则要自己补同步点。异步也不等于无限缓冲——下发快过设备消费时，主机侧最终会被反压。

## 单流串行，多流才谈并发

```text
单流
  [copy][kernel A][kernel B][copy]        总时间 ≈ 各段之和

双流
  stream0: [kernel A]──RecordEvent(e)──┐
                                       │ 跨流依赖
  stream1: [copy]──StreamWaitEvent(e)──┴──▶[kernel B]
```

多流不会凭空多出算力：核数固定，两条流争的是同一批 [AI Core](/npu-glossary/device-hardware/ai-core)。值得用多流的场合有三类：

1. **填尾核的空隙**：最后一个核收尾时，另一条流上的小 kernel 可以先用空闲核。
2. **通信与计算重叠**：把梯度 AllReduce 切成 bucket，让第 n 个 bucket 的通信与第 n+1 层的反向计算同时进行。
3. **不同引擎同时干活**：AI Core、[AI CPU](/npu-glossary/device-hardware/ai-cpu)、[DVPP](/npu-glossary/device-hardware/dvpp) 是不同执行单元，各自有活时才能真正并行。

代价是每条流都有自己的队列和同步开销；跨流依赖写错时表现为“有时对、有时错”，这类偶发错误的根因通常在依赖声明，而不在算子。

## 优先级：能排队，不等于能抢占

创建 stream 时可以带优先级：`aclrtCreateStreamWithConfig(&stream, priority, flag)`；`aclrtCreateStream` 不支持设优先级，用它创建的 stream 默认最高优先级，`aclrtDeviceGetStreamPriorityRange(&least, &greatest)` 可查当前设备支持的档位范围。取值含义与生效范围随 CANN 版本和产品变化——部分产品上 `priority` 当前仍固定为 0（预留不生效），跨版本迁移要重测；具体以所用版本《AscendCL 应用开发指南》的 Stream 管理一章为准，不要照抄博客。

边界很清楚：优先级影响同时就绪的 task 谁先被取走，不改变单个 task 的执行时间，也不增加核数。把它当“排队顺序”而不是“抢占”——需要确定性时靠 event 依赖和同步点位置，不靠调高优先级。通信流是否单独占一档、是否与计算流同等对待，同样随版本与产品形态变化。

## 与算子调度的分工：图级 vs 运行时级

这两层经常被混着叫“调度”，定位问题时容易归错层。分开看很清楚：

| | 算子调度（图级） | 任务调度（运行时级） |
|---|---|---|
| 决策者 | [CANN 图引擎 (GE)](/npu-glossary/host-software/cann) | CANN Runtime |
| 决定什么 | 图怎么切、算子是否融合、放哪个引擎、内存怎么规划、哪些分支可并行 | task 进哪条 stream、入队顺序、在哪插 event、何时同步 |
| 时间点 | 图编译与图执行前 | 每次下发时 |
| 出错表现 | 多一次搬运、少一次融合、并行度不够 | timeline 上出现空隙、等待条、同步过多 |
| 怎么看 | 图/IR、融合与切分日志 | [msprof](/npu-glossary/host-software/msprof) timeline |

图级调度决定“有哪些 task、谁依赖谁、有没有并行的机会”；运行时级只负责把这些 task 按已声明的关系排好队。运行时不会替你推断并行机会——两条流之间没有 event，它不会去猜这两段能不能同时跑，猜错就是数据竞争。设备软件章的[算子调度](/npu-glossary/device-software/operator-scheduling)讲的是前一半，本页只讲后一半。

## 怎么看出是调度问题

- **timeline 有大段空隙**：主机下发慢、同步点过多，或图被切得太碎。
- **通信条与计算条不重叠**：bucket 切得太大或太小，通信流没和计算流错开。
- **同一时刻只有一条流在跑**：图级没切出并行，或 event 写得过严，把本可并行的两段串起来了。
- **所有流水都低**：先排除带宽受限与等锁，再怀疑调度，见 [AI Core 利用率](/npu-glossary/perf/ai-core-utilization)。

调度优化的收益是“把等待抹掉”，不是“把计算变快”。已经[带宽受限](/npu-glossary/perf/memory-bound)或[算力受限](/npu-glossary/perf/compute-bound)的算子，重排 stream 不会突破那条下限。

## 相关链接

- [CANN Runtime](/npu-glossary/host-software/runtime)
- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [msprof 性能分析](/npu-glossary/host-software/msprof)
- [内核 (Kernel)](/npu-glossary/device-software/kernel)
- [AI Core 利用率](/npu-glossary/perf/ai-core-utilization)

## 参考

- 华为 CANN《AscendCL 应用开发接口》（Stream 管理：`aclrtCreateStreamWithConfig` 的 priority 入参、`aclrtDeviceGetStreamPriorityRange`，CANN 8.1.RC1.alpha002）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1alpha002/apiref/appdevgapi/aclcppdevg_03_0073.html>
- 华为 CANN《性能调优工具用户指南》（CANN 8.5.0，timeline 与通信/计算重叠分析）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/Profiling/atlasprofiling_16_0001.html>
