# 什么是 HCCS 片间互联？

HCCS（Huawei Cache Coherence System，华为缓存一致性系统）是昇腾节点内 CPU 与 NPU、以及 NPU 卡之间的高速缓存一致性互联，作用类似 GPU 的 NVLink。节点内的集合通信、参数同步优先走它，跨节点落到 RoCE，主机侧控制与小数据走 PCIe；其上的集合通信由 [HCCL](/npu-glossary/host-software/hccl) 负责，芯片内部接片上网络的是 [BIU](/npu-glossary/device-hardware/bus-interface-unit)，不是 HCCS。

## 三种链路的分工

| 链路 | 连接对象 | 典型用途 | 谁来管 |
|---|---|---|---|
| HCCS | 节点内 CPU–NPU、NPU–NPU | AllReduce、AllGather、张量并行 | HCCL 选路 |
| RoCE | 节点到节点（以太网 RDMA） | 跨机 AllReduce、流水线并行 | HCCL + 网卡 |
| PCIe | 主机到卡 | 控制面、模型加载、无 HCCS 时的兜底 | 驱动与 runtime |

三条链路的带宽不在一个量级：HCCS 是节点内的专用高带宽通路，RoCE 受网卡和交换机限制，PCIe 是通用总线。HCCL 会按拓扑自动选路，但「自动」不等于「最优」——跨机流量没绑对网卡、NUMA 选错，都会把 HCCS 的收益吃掉。310/310P 的多卡公开方案走 PCIe/RoCE，未见 HCCS。

为什么节点内值得单独做一条链路？数据并行的梯度同步通信量与参数量成正比，走 PCIe 会把主机总线打满，走 RoCE 又受网卡和交换机限制；HCCS 把这一段留在机箱内，HCCL 的 ring/tree/mesh 算法才有机会跑出带宽。

## 带宽口径：HBM、单链路与聚合

中文资料里「910B 互联带宽」最常见的三种错法，都是口径问题：

1. **把 HBM 带宽当互联带宽**：910B 的 1.6 TB/s、910C 的 3.2 TB/s（公开报道）是 HBM 读写带宽，不是卡间链路带宽。
2. **把单链路当整卡聚合**：一张卡上有多条 HCCS link，厂商标「互联带宽」时可能指单链路、双向或整卡聚合，差一个系数就是两倍。
3. **把芯片级当系统级**：950 的 2 TB/s 是片间互联；超节点整柜的带宽又是另一个口径，不能拿单卡带宽乘卡数。

| 型号 | 互联带宽 | 口径 |
|---|---:|---|
| 910A | 未公开 | 厂商未给 HCCS 速率 |
| 910B | 392 GB/s | Atlas 800T A2「8 卡 Fullmesh」双向互联 |
| 910C | 784 GB/s | 公开报道（双 die 封装） |
| 950PR / 950DT | 2 TB/s | 华为公布的芯片级片间互联 |
| 960DT / 960PR | 2.2 TB/s | 路线图口径 |
| 970 | 4.4 TB/s | 路线图口径 |

表里的 392 GB/s 与 784 GB/s 要连出处一起引：392 GB/s 出现在华为 Atlas 800T A2 的「8 卡 Fullmesh」描述里，784 GB/s 来自 910C 的公开报道。第三方分析常按每卡 7 条 HCCS link × 56 GB/s（= 392）去解释，所以「整机聚合」和「单卡聚合」两种说法在中文资料里混用。能确定的是：它们不是单条链路速率。**单条 HCCS link 的速率厂商未单独公布**，引用时把出处与口径写在数字旁边，比只写一个「未公开」或一个光秃秃的 GB/s 有用。

## HCCL 跑在 HCCS 上

层次要分清：HCCS 提供缓存一致性的卡间与 CPU–NPU 互联，HCCL 在其上做集合通信。说「用 HCCS 做 AllReduce」不准确，准确的说法是「HCCL 在 HCCS 上做 AllReduce」。HCCL 负责 ring/tree 算法、分桶、通信域和拓扑选路，HCCS 提供底层链路。所以调优时两边都要看：链路打满但算法分桶太小，仍然上不去；算法再好，跨机流量占大头也一样慢。

## 与 UB / UnifiedBus 的区别

| 名字 | 指什么 | 层级 |
|---|---|---|
| HCCS | 节点内 CPU–NPU / NPU–NPU 缓存一致性互联 | 芯片外、节点内 |
| UnifiedBus（灵衢） | 华为的芯片间/超节点互联协议 | 芯片外、机柜级 |
| UB | Unified Buffer，Vector 的工作区 | 芯片内 |

三种混淆都很常见：「UB 互联带宽 2 TB/s」——把 UnifiedBus 缩写成 UB，而 UB 在昇腾语境里是片上缓冲区；「HCCS 是片上总线」——HCCS 是片间，片上那层是 BIU 和 NoC；「HCCS 和 UnifiedBus 是同一个东西」——前者是节点内链路，后者是更大规模的互联协议，950 起才与 2 TB/s 这个数字一起出现。

## 相关链接

- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [BIU 总线接口单元](/npu-glossary/device-hardware/bus-interface-unit)
- [昇腾 SoC](/npu-glossary/device-hardware/npu-soc)
- [芯片规格总表](/npu-glossary/specs)
- Atlas 800T A2 产品文档（8 卡 Fullmesh，双向互联 392 GB/s）：<https://e.huawei.com/cn/documents/products/computing/c83a5ba0fd954d238a1e6962d8816620>
