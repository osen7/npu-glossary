# 什么是 HBM 高带宽内存？

HBM（High Bandwidth Memory）是昇腾训练芯片的片外主存。它把多层 DRAM 通过硅通孔（TSV）垂直堆叠，再用 2.5D 封装和 NPU 裸片放在同一基板上，用很宽的总线换高带宽。

## 昇腾的 HBM 配置

| 芯片 | 内存类型 | 容量 | 带宽 |
|---|---|---:|---:|
| Ascend 310 | LPDDR4X | 8 GB | 51.2 GB/s |
| Ascend 310P | LPDDR4X | 24 GB | 204.8 GB/s |
| Ascend 910A | HBM2 | 32 GB | 1.2 TB/s |
| Ascend 910B | HBM2e | 32 / 64 GB | 1.6 TB/s |
| Ascend 910C | HBM（公开报道） | 128 GB | 3.2 TB/s（公开报道） |
| Ascend 950PR | 自研 HiBL 1.0 | 128 GB | 1.6 TB/s |
| Ascend 950DT | 自研 HiZQ 2.0 | 144 GB | 4 TB/s |
| Ascend 960DT | HBM | 288 GB | 9.6 TB/s |
| Ascend 960PR | HBM | 192 GB | 2.4 TB/s |
| Ascend 970 | HBM | 288 GB | 14.4 TB/s |

310 没有 HBM，用的是 LPDDR4X；把 310 写成“DDR4”不准确。910B 的带宽是 1.6 TB/s，不是 2.0 TB/s；910C 的 3.2 TB/s 来自公开报道，厂商未给完整规格。

## 数据通路

HBM 不直连计算单元，所有访问都要经过 L2：

```text
HBM ──▶ L2 ──MTE2──▶ L1/UB ──▶ Cube/Vector
  ▲                              │
  └────────── MTE3 ◀─────────────┘
```

- **搬入**：MTE2 把 GM（HBM）数据搬到 L1 或 UB。
- **搬出**：MTE3 把 UB 数据搬回 GM。
- **MTE1** 只负责 L1 → L0，不直接碰 HBM；把 HBM 搬运说成 MTE1 是错的。
- 910B 的 AIC/AIV 之间没有直连通道，跨核数据经 L2。

## 带宽与 Roofline

算术强度 `AI = FLOPs / Bytes`，Roofline 上界：

```text
性能 ≤ min(峰值算力, AI × 内存带宽)
```

| 芯片 | 峰值算力 | 带宽 | 平衡点（FLOPs/Byte） |
|---|---:|---:|---:|
| 910A FP16 | 256 TFLOPS | 1.2 TB/s | 约 213 |
| 910B1 FP16 | 414 TFLOPS | 1.6 TB/s | 约 259 |
| 950PR FP8 | 1 PFLOPS | 1.6 TB/s | 约 625 |
| 950DT FP8 | 1 PFLOPS | 4 TB/s | 约 250 |
| 960DT FP8 | 2 PFLOPS | 9.6 TB/s | 约 208 |

算术强度低于平衡点，算子受带宽限制，优化方向是减少 HBM 往返、提高数据复用；高于平衡点，才轮到压榨 Cube/Vector。详见 [Roofline 模型](/npu-glossary/perf/roofline-model)。

## 代码：HBM 通过 GlobalTensor 访问

```cpp
extern "C" __global__ __aicore__ void copy_kernel(
    GM_ADDR x, GM_ADDR y, uint32_t total)
{
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, total);
    yGm.SetGlobalBuffer((__gm__ half*)y, total);

    // 伪代码：省略 TPipe/TQue 的 buffer 分配
    LocalTensor<half> ub = /* 由 TPipe/TQue 分配 */;
    DataCopy(ub, xGm[0], total);   // MTE2: GM → UB
    DataCopy(yGm[0], ub, total);   // MTE3: UB → GM
}
```

`DataCopy` 的完成由 MTE2/MTE3 事件或 `TQue` 的 `EnQue/DeQue` 保证，不要用 `barrier(PIPE_V)` 等搬运完成。

## 容量管理

模型参数、激活值、优化器状态共享 HBM，容量不够时常见手段：

1. **梯度累积**：减小 micro-batch，多步累积。
2. **激活重计算**：反向时重算，省激活显存。
3. **ZeRO/模型并行**：把参数、梯度、优化器状态切到多卡。
4. **CPU offload**：冷数据换出到主机内存，代价是 PCIe 带宽。
5. **低精度**：FP16/BF16/FP8/FP4，950 起原生支持 FP8/FP4。

910B 的 HBM 是 32/64 GB，950DT 是 144 GB；容量上去了，但大模型训练仍然需要并行策略。

## 950 系列：自研 HBM

950PR 用华为自研 HiBL 1.0，128 GB / 1.6 TB/s，主打推理 Prefill 和推荐场景的成本；950DT 用 HiZQ 2.0，144 GB / 4 TB/s，面向 Decode 和训练。两者算力相同（FP8 1 PFLOPS / FP4 2 PFLOPS），差异主要在内存子系统——不要把这俩的容量和带宽写反。

## 相关链接

- [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [Roofline 模型](/npu-glossary/perf/roofline-model)
- [Ascend 950 系列](/npu-glossary/device-hardware/ascend-950)

## 参考

- 昇腾 910 架构白皮书（32 核、256 TFLOPS、HBM2 1.2 TB/s）：<https://www-file.huawei.com/admin/asset/v1/pro/view/6ca306adab0a4852bacffce25f5573ec.pdf>
- Atlas 800T A2 产品页（910B 整机与 8 卡 Fullmesh 互联）：<https://www.hiascend.com/hardware/ai-server?tag=900A2>
