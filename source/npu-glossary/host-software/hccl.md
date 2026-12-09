# 什么是 HCCL 集合通信？

HCCL（Huawei Collective Communication Library）是昇腾的多卡/多机集合通信库，提供 AllReduce、AllGather、ReduceScatter、Broadcast、AlltoAll 等集合操作，把多张卡/多台机器连成一个逻辑计算单元。

## 支持的集合操作

| 操作 | 语义 | 典型场景 |
|---|---|---|
| AllReduce | 所有 rank 归约，结果广播给所有 rank | 数据并行梯度同步 |
| AllGather | 收集所有 rank 的数据 | 张量并行、参数拼接 |
| ReduceScatter | 归约后按 rank 切分 | ZeRO、张量并行 |
| Broadcast | root 的数据发给所有 rank | 参数初始化 |
| AlltoAll | 全交换 | MoE、专家并行 |
| Send/Recv | 点对点 | 流水线并行 |

## C API 骨架

```cpp
#include "hccl/hccl.h"

HcclRootInfo rootInfo;
HcclGetRootInfo(&rootInfo);          // rank 0 生成，广播给其他 rank

HcclComm comm;
HcclCommInitRootInfo(rankSize, &rootInfo, rankId, &comm);

HcclAllReduce(sendBuf, recvBuf, count,
              HCCL_DATA_TYPE_FP16, HCCL_REDUCE_SUM,
              comm, stream);

HcclCommDestroy(comm);
```

这是骨架：实际工程要处理 rootInfo 的交换（共享文件/环境变量/管理面）、stream 同步、错误码和多通信域。`HcclAllReduce` 是异步的，结果要在 stream 上同步后才能读。

![HCCL 多机拓扑](npu-hccl-topology.svg)

> 节点内 HCCS Fullmesh，节点间 RoCE；rank、MASTER_ADDR/PORT、rank table 与数据面分开看。

## 通信拓扑

- **HCCS**：昇腾卡间高速互联，优先用于节点内。
- **RoCE**：节点间 RDMA 网络。
- **PCIe**：兜底路径，带宽最低。
- **超节点**：950 的片间互联带宽到 2 TB/s，配合 UnifiedBus/灵衢做更大规模的卡间互联。

HCCL 会根据拓扑自动选路，但“自动”不等于“最优”：跨机流量、网卡绑定、NUMA 都会影响性能。

## 性能要点

1. **能重叠就重叠**：梯度 AllReduce 可以和反向计算重叠（bucket 切分）。
2. **减少通信量**：用 FP16/BF16 通信、梯度压缩、ZeRO 切分。
3. **层次化算法**：节点内 HCCS + 节点间 RoCE，用分层 AllReduce 降低跨机流量。
4. **通信域**：多机多卡时按组创建 communicator，不要所有操作共用一个大域。
5. **测量**：用 msprof 或 HCCL 自带日志看带宽、重传、等待时间；先确认瓶颈是通信还是计算。

## 常见误区

- **HCCL 不是“AI CPU 负责路由”**：通信由 HCCL 库、runtime 和互联硬件完成。
- **AllReduce 不是免费的**：数据并行下通信量与参数量成正比，带宽不够时加卡不加速。
- **不是所有集合操作都等价**：AllReduce 和 ReduceScatter+AllGather 的通信量/适用场景不同，别混用。

## 950 系列

950 的片间互联带宽为 2 TB/s，华为同时推 Atlas 950 SuperPoD 超节点。对 HCCL 的影响是：节点内/超节点内的带宽更高，但跨机仍受 RoCE 限制；集合通信的瓶颈会更多落在跨机链路上。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [AI Core 架构演进](/npu-glossary/device-hardware/ai-core-evolution)
- 华为 CANN 文档：<https://www.hiascend.com/document>
