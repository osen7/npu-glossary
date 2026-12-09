# 如何排查多机多卡训练故障？

多机多卡训练排障（Multi-Node Multi-Card Troubleshooting）是按层定位“起不来、挂得住、跑得慢”：先确认 rank 拓扑与启动参数，再看建链走通的地址与网络，然后才是 [集合通信 (Collective Communication)](/npu-glossary/host-software/hccl) 的超时与设备健康，最后落到日志。顺序反了，就会拿算子或模型去解释一个网络问题。

## 启动层：rank、world_size 与建链参数

每个训练进程占一个 rank，world_size 是全部节点进程数之和，local_rank 决定用节点内哪张卡。这三个量由启动器注入：`torchrun` 用 `--nnodes`、`--nproc_per_node`、`--node_rank`、`--master_addr`、`--master_port`，MindSpore 侧参数名不同、要凑齐的量一样（以版本文档为准）。

“rank 不齐”多半不是通信层的错：节点数不符、`--node_rank` 重复、某节点少起进程，表现都是各 rank 在 init 阶段互等直到超时。

`MASTER_ADDR`/`MASTER_PORT` 只承载建链前的握手，必须所有节点都能访问；多网卡机器上写 `127.0.0.1` 或只在本机可达的地址，是 init 卡住最常见的原因，端口被占、被防火墙挡住同理。

rank table 是另一条路径：设了 `RANK_TABLE_FILE`，HCCL 按文件里的 device IP 直连，不依赖 MASTER_ADDR 协商；文件不存在会退回协商，内容有错要到实际通信才报错。

| 版本 | 组织单位 | 关键字段 | 易错点 |
|---|---|---|---|
| 早期（1.x） | server | `server_count`、`server_list[].server_id`、`device[].device_ip`/`rank_id`、`status` | `rank_id` 重号或跳号；`status` 仍为 `initializing` |
| 2.0 | rank | `rank_count`、`rank_list[].rank_id`/`local_id`/`device_port` | `local_id` 与 `device_id` 混用；`device_port` 冲突 |

字段名与取值以对应版本文档为准。`device_id` 是物理编号（`ls /dev/davinci*` 可核对），`rank_id` 是全局编号；多机 `device_ip` 必配，同卡多进程要配不同的 `device_port`。

`ASCEND_RT_VISIBLE_DEVICES` 决定进程能看到哪几张卡，进程内卡号是可见范围内的逻辑编号（见 [驱动与固件](/npu-glossary/host-software/driver)）；各进程看到同一组卡，几个 rank 就挤在一张卡上。

## 网络层：RoCE、网卡与防火墙

控制面与数据面要分开验：MASTER_ADDR/PORT 是 TCP 握手，跨机数据面走 RoCE；`ping` 通只证明控制面可达，AllReduce 仍可能因数据面不通而挂住。节点内走 HCCS，910B 整机 8 卡 Fullmesh 双向 392 GB/s（口径见[芯片规格总表](/npu-glossary/specs)）；跨机带宽由网卡与组网决定。

每张卡有自己的 device IP（rank table 里的 `device_ip`），用 `cat /etc/hccn.conf` 查，`address_N` 对应 `device_id` N；主机网卡是另一套地址。两者配错、掩码或网关不一致、双网卡路由不对称，会让部分 rank 建链失败，也是“rank 不齐”的来源。

RoCE 依赖网卡与交换机的无损配置，两端 MTU 不一致会分片丢包，表现为“能建链、跑大包就慢或重传”，具体值以部署文档为准。防火墙要放通 rank 间 TCP 端口与 RoCE 数据面，容器还要挂设备节点与日志目录；降规模到两节点各一卡，能区分单链路与全局问题。

## 通信层：HCCL 初始化与两个超时

`HCCL_CONNECT_TIMEOUT` 管通信域初始化的建链等待，`HCCL_EXEC_TIMEOUT` 管集合操作的执行同步等待。取值范围、默认值与部分产品“配 0 即永不超时”的行为随型号版本变化，以对应版本文档为准。

调大超时只作缓解：rank 不齐、地址不通、rank table 有错，调大后照样失败，只是等得更久。判据是：仍停在同一处是断不是慢，过去了是慢，回去查网络。把执行超时配成永不超时，“挂住”就变成“永远挂着”，连超时日志都拿不到。

结构性挂起与超时无关：所有 rank 必须以相同顺序调用同一串集合操作。只在部分 rank 上执行 AllReduce（按 rank 决定是否 eval、梯度累积步数不一致）会让其余 rank 永远等它；shape 或 dtype 不一致同样会挂。通信域按并行维度分开建，建域顺序也要一致。

还有一类被误判成通信问题：HCCL 任务挂在 stream 上排队（见 [CANN Runtime](/npu-glossary/host-software/runtime)），同步点写错会“通信没完就读结果”，表现为结果错而非挂起。跨机慢先用 [msprof](/npu-glossary/host-software/msprof) 看通信占比，再判断是带宽不够还是没和计算重叠。

## 设备与日志：先看卡在不在

先设备、后日志：`npu-smi info` 看卡在不在，`npu-smi info -t health -i N` 逐张看健康，`-t board` 比驱动/固件版本（多机必须一致）。连带效应要记住：一张卡掉，它上面的 rank 退出，其余 rank 在集合操作上等它，现象是 AllReduce 挂起、根因在设备层——看到挂起先扫所有节点的健康，别只在报错那台上找。

主机侧日志在 `/var/log/npu/slog/`，`ASCEND_GLOBAL_LOG_LEVEL` 调级别、`ASCEND_SLOG_PRINT_TO_STDOUT` 打到终端；容器里没挂这个目录，“没有日志”本身就是配置问题。device 侧日志与黑匣子用 `msnpureport` 导出（参数以 `-h` 为准）。多机日志按时间对齐看：常常只有一台有真实错误，其余全是超时。

```bash
npu-smi info                      # 卡列表；多机每台都要跑
npu-smi info -t health -i 0       # -i 是物理卡号，多卡逐张查
npu-smi info -t board -i 0        # 驱动/固件版本，多机应一致

cat /etc/hccn.conf                # address_N 即 device_id N 的卡侧 IP
ls /dev/davinci*                  # 掉卡时这里会少节点

export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1
ls /var/log/npu/slog/             # 容器里要先确认已挂载
msnpureport -h                    # 导出 device 日志，参数以帮助为准
```

## 从症状到层：一张排查表

先按症状定层，再回对应小节取手段——五行走的是同一套层。

| 症状 | 最可能的层 | 先查 | 常见根因 |
|---|---|---|---|
| init 卡住，无输出直到超时 | 启动层 / 网络层 | rank/world_size、`--node_rank`、MASTER_ADDR 可达性 | node_rank 冲突、端口被挡、rank table 错 |
| AllReduce 挂起（中途卡住） | 通信层 / 设备层 | 各 rank 是否到了同一集合操作、有无卡掉线 | 部分 rank 不进集合操作、shape 不一致、卡已掉 |
| rank 不齐（进程数偏少） | 启动层 / 网络层 | 每节点进程数、`ASCEND_RT_VISIBLE_DEVICES`、`device_ip` 网段 | 可见卡配错、容器少挂卡、链路建链失败 |
| 掉卡 | 设备层 | `npu-smi info -t health`、`/dev/davinci*`、内核日志 | 驱动/固件不匹配、温度异常、硬件故障 |
| 跨机慢（功能正常） | 网络层 / 通信层 | RoCE 速率与丢包、MTU、通信耗时占比 | 数据面拥塞或退化、未分层、未与计算重叠 |

跨机慢通常不报错，单机 `npu-smi` 看不出问题，要靠 [调试工具 (Debugging Tools)](/npu-glossary/host-software/debugging-tools) 的日志与 profiling 定位。

## 相关链接

- [HCCL 集合通信](/npu-glossary/host-software/hccl)
- [CANN Runtime](/npu-glossary/host-software/runtime)
- [驱动与固件](/npu-glossary/host-software/driver)
- [调试工具 (Debugging Tools)](/npu-glossary/host-software/debugging-tools)
- [PyTorch NPU (torch_npu)](/npu-glossary/host-software/pytorch-npu)

## 参考

- 《CANN HCCL 用户指南》故障诊断·参数面建链阶段：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/commlib/hcclug/docs/zh/user_guide/fault_diagnosis/param_link_stage.md>
- 《CANN HCCL 用户指南》集群信息配置：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/user_guide/cluster_info_config/intro.md>
