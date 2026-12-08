# 什么是算子调度 (Operator Scheduling)？

算子调度（Operator Scheduling）决定“哪个算子、什么时候、在哪种硬件上跑”：图编译期由 [CANN](/npu-glossary/host-software/cann) 的图引擎（GE）排出执行顺序、做融合与切分、规划内存，下发期由运行时把 task 排进 stream 的命令队列，执行期则是被选定的引擎按队列顺序真正跑 kernel。它不是某个接口，也不等同于算子融合或 stream 上的任务排队。这里的算子指 CANN 上一次可下发的计算单元（见[算子 (Operator)](/npu-glossary/device-software/operator)），不是数学意义上的函数。

## 三段职责与引擎分工

三个阶段各有人负责，“谁在做”这一列就是边界：

| 阶段 | 谁在做 | 决定了什么 | 出问题时的表现 |
|---|---|---|---|
| 图编译 | GE（ATC 转换或加载时） | 执行顺序、融合、图切分、内存规划 | 转换慢、算子未注册、该融合的没融合 |
| 下发 | [运行时 (Runtime)](/npu-glossary/host-software/runtime) 与 stream；集合通信由 [HCCL (Huawei Collective Communication Library)](/npu-glossary/host-software/hccl) 排进同一条流 | task 何时入队、和谁并发 | 主机空转、kernel 之间留空隙 |
| 执行 | [AI Core](/npu-glossary/device-hardware/ai-core)、[AI CPU](/npu-glossary/device-hardware/ai-cpu) | kernel 落在哪个引擎上、流水怎么排 | 某条流水空转、Cube 等数据 |

GE 决定发什么、按什么顺序发，也负责内存规划，它不亲自搬数据；实际的搬运与计算由 MTE、Cube、Vector 完成。stream 只保证同一条流里先进先出（[AscendCL (Ascend Computing Language)](/npu-glossary/host-software/ascendcl) 的 `aclrtCreateStream` 创建的就是这条队列），跨流依赖必须自己声明；设备侧的多流水重叠发生在 kernel 内部（[流水线 (Pipeline)](/npu-glossary/device-software/pipeline)），是另一个层次。

“这个算子跑在哪”也不是运行时临时定的，图编译期查算子信息库就定了分工：

| 维度 | AI Core | AI CPU |
|---|---|---|
| 是什么 | Cube / Vector / Scalar 加片上 L1、UB 的加速核 | SoC 内的通用 CPU 集群（910 系列为多核 TaiShan，核数未公开） |
| 适合什么 | 稠密矩阵、逐元素、规整访存 | 控制密集、动态 shape、非规则访存、部分前后处理 |
| 谁决定 | 算子信息库 + GE | 同左：AICPU 下沉由 GE 按算子信息库决定，不是 ATC 的开关 |
| 算力量级 | 算力主体 | 远低于 Cube / Vector，只适合控制类 |
| 910B 核数 | 20–24 个 AIC，AIV 约为 AIC 的两倍 | 未公开 |

三条边界：AI CPU 不在 AI Core 内部，也不是 AI Core 里的 Scalar 单元；910B 的 AIC 与 AIV 分离部署，跨核数据落 GM（通常命中 [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)），没有直连通道；HCCL 的通信任务挂在 stream 上，由通信库和互联硬件完成，不占 AI Core，也不是“AI CPU 负责路由”。

## 顺序、融合与切分

顺序、融合、切分是 GE 手里的三个动作，彼此牵制。

- **顺序**：合并后的图按数据依赖排出一个拓扑序，同一 stream 上严格按入队顺序执行，前一个 task 不结束，后一个不开始。
- **融合**：[算子融合 (Operator Fusion)](/npu-glossary/device-software/operator-fusion) 把相邻算子并成一个 kernel，省掉 kernel 启动和中间结果的 HBM 往返。910B 的 Fixpipe 只能把 L0C 搬到 GM/L1，Cube 的结果交给 Vector 仍要过一次 GM/L2；950 起 Fixpipe 支持 L0C → UB，同样的融合省得更多。
- **切分**：图切分决定多卡、多 stage 的边界，算子切分决定单算子内部怎么分块（[分块 (Tiling)](/npu-glossary/device-software/tiling)、`blockDim`）。切分点决定集合通信插在哪一段；tiling 的预算不由切分点给出，而由 UB、L1、L0C 的容量算出。

两组取舍的方向相反：

- **融合与切分粒度**：融合得越多，算子越少、启动开销越低，可切的边界也越少，能并行的窗口随之缩小；反过来为了多卡并行把图切碎，融合机会和跨算子流水一起丢掉。
- **并行度与单核效率**：切得越细，参与的核越多，但每核的块变小，搬运次数与固定开销上升，单核效率下降。

调优是在这两组取舍之间按实测找折中，不是让三者各自最优。

## stream 下发与 HCCL 重叠

同一 stream 上的任务串行，要让通信和计算真正重叠，必须落在两条流上，并用 event 建立双向依赖。通信任务同样挂在 stream 上排队，不占 AI Core：

```cpp
// 骨架：CANN 9.x；省略错误码检查、缓冲区与 HcclComm 的初始化、tiling/blockDim 的取值、资源释放
aclrtStream computeStream, commStream;
aclrtCreateStream(&computeStream);
aclrtCreateStream(&commStream);

aclrtEvent gradReady, commDone;                        // 按层复用，每轮 wait 之后要复位
aclrtCreateEventWithFlag(&gradReady, ACL_EVENT_SYNC);  // aclrtCreateEvent 建的 Event 不能 reset
aclrtCreateEventWithFlag(&commDone, ACL_EVENT_SYNC);

backwardKernel<<<blockDim, nullptr, computeStream>>>(dyGm, wGm, gradBuf, tilingGm);  // 先产生梯度
aclrtRecordEvent(gradReady, computeStream);

aclrtStreamWaitEvent(commStream, gradReady);           // 通信流等计算
HcclAllReduce(gradBuf, gradBuf, count, HCCL_DATA_TYPE_FP16,
              HCCL_REDUCE_SUM, comm, commStream);      // 集合通信挂在 commStream

aclrtRecordEvent(commDone, commStream);                // 通信完成
// 计算流在这里继续下发与本次归约无关的任务（例如上一层的反向），与通信重叠
aclrtStreamWaitEvent(computeStream, commDone);         // 到这里才等通信
updateKernel<<<blockDim, nullptr, computeStream>>>(gradBuf, tilingGm);  // 读到的是归约后的梯度

aclrtResetEvent(gradReady, commStream);                // 官方顺序：create → record → wait → reset
aclrtResetEvent(commDone, computeStream);

aclrtSynchronizeStream(computeStream);
aclrtSynchronizeStream(commStream);
```

`backwardKernel<<<blockDim, nullptr, computeStream>>>` 是 Ascend C 的内核直调（见[内核 (Kernel)](/npu-glossary/device-software/kernel)），不是 AscendCL 的 `aclrtLaunchKernel` 打包下发；两者都是异步入队，返回只代表 task 进了 stream。`blockDim` 由 tiling 按本次 shape 与平台核数算出，不是常量。

这是骨架：bucket 怎么切、通信域怎么建、梯度缓冲放哪，都要按框架和 HCCL 的实际约束补。收益也有上限——多流会同时抢 AI Core 和 HBM 带宽，流开得越多，单条流拿到的带宽越少，重叠的净收益可能转负。多卡时先看互联：950 的片间互联为 2 TB/s，节点内优先走 HCCS，跨节点落到 RoCE，瓶颈经常在跨机而不在流。

## 未公开的边界

- **GE 内部**：公开文档只给出部分图优化开关与融合开关配置，pass 的内部顺序、融合阈值、task 队列深度与调度优先级没有公开。可以确定的是它做图优化与 task 划分；CUDA Graph 的 node 与 stream priority 在这里没有逐项对应，“队列有几级”推不出来。
- **950 的切分预算**：AI Core 数量、每核算力、UB 与 L0 容量未公开，910B 的 tiling 和核数不能直接搬过去。
- **互联细节**：单条 HCCS link 的速率未公开，公开的只有芯片/整机口径的片间互联带宽。
- **怎么验证**：用 [msprof](/npu-glossary/host-software/msprof) 的 timeline 看 kernel 间隔、多流并发和通信窗口，比按文档推更可靠。

## 相关链接

- 下一跳：[算子融合 (Operator Fusion)](/npu-glossary/device-software/operator-fusion)
- [运行时 (Runtime)](/npu-glossary/host-software/runtime)
- 官方：华为 CANN 9.1 Runtime 接口参考（`aclrtCreateEventWithFlag` / `aclrtResetEvent`）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_0084.html>
