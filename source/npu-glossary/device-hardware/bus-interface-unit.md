# 什么是 BIU 总线接口单元？

BIU（Bus Interface Unit）是 AI Core 与片上网络（NoC）/L2 之间的接口：它把 AI Core 发出的读写请求转换成总线事务，负责地址映射、请求排队和响应返回。

## 位置

```text
AI Core 内部                     AI Core 外部
  UB / L1 ──▶ BIU ──▶ NoC ──▶ L2 ──▶ HBM
                 ▲
              MTE2/MTE3 发出的搬运请求
```

BIU 不是 DMA 引擎本身。真正的批量搬运由 MTE2/MTE3 执行，BIU 负责把搬运请求送上总线并接收响应；把 BIU 说成“执行 DataCopy 的单元”不准确。

## 它做什么

- **请求转换**：把 AI Core 的读写命令转成 NoC/L2 能识别的事务。
- **地址映射**：把编程看到的 GM 地址映射到 L2/HBM 的物理位置。
- **事务排队**：缓冲多个未完成请求，提高访存并行度。
- **响应返回**：把读数据送回 L1/UB，把写完成信号送回流水。

公开文档没有披露 BIU 的队列深度、总线协议版本、每核带宽等微架构细节；本文不填这些数字。

## 对齐要求

不同存储的对齐要求不同，搬运参数必须满足：

| 存储 | 对齐 |
|---|---|
| UB | 32 B |
| L1 | 32 B |
| L0A / L0B | 512 B |
| L0C | 64 B |

`DataCopy` 的地址和长度不满足对齐时，可能走慢路径、触发补齐，甚至直接报错。尾块建议单独处理，不要假设硬件会自动兜底。

## 编程方式

业务代码不直接操作 BIU，能影响它的是搬运模式：

```cpp
// 大块连续搬运：请求少、总线效率高
DataCopy(ub, gm[offset], tileLen);

// 小块分散搬运：请求多、容易成为瓶颈
for (int i = 0; i < n; ++i) {
    DataCopy(ub[i], gm[offset + i], 1);
}
```

- **连续优先**：地址连续的块更容易合并成大事务。
- **少用细碎搬运**：每多一次 `DataCopy` 就多一次流水开销。
- **双缓冲**：把 `InitBuffer` 的 num 设为 2，让 MTE2/MTE3 和计算重叠，掩盖总线延迟。
- **核间错峰**：所有核同时打满 HBM 会拥塞，切分数据时考虑 L2 局部性。

## 性能分析

用 msprof 看搬运相关指标，而不是猜：

```bash
msprof --application="python train.py" --output=./prof_out --sys-hardware=on
```

关注：

- HBM 读写带宽 vs 峰值；
- L2 命中率；
- MTE2/MTE3 的忙碌周期与等待周期；
- 是否存在大量非对齐/小粒度搬运。

## 950 系列

950 的 BIU/NoC 细节未公开。已知的是 950 的片间互联带宽为 2 TB/s，950DT 的 HBM 带宽为 4 TB/s；这些是芯片级数字，不能换算成“每核 BIU 带宽”。

## 相关链接

- [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)
- [HBM 高带宽内存](/npu-glossary/device-hardware/hbm)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)

## 参考

- 华为 CANN《存储单元》（MTE 1/2/3、UB/L1/L0 的分工）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
