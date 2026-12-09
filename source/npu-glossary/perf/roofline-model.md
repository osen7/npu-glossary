# 什么是 Roofline 模型？

Roofline 模型用一个不等式回答“这个算子理论上能跑多快”：

```text
性能 ≤ min(峰值算力, 算术强度 × 内存带宽)
```

![Roofline 示意](../device-hardware/npu-roofline.svg)

> 示意图，未按比例；同一算子在 FP16/FP8 下的算术强度和脊点不同。

其中算术强度（Arithmetic Intensity，AI）= 计算量（FLOPs）/ 访存量（Bytes）。把 AI 放在横轴、性能放在纵轴，屋顶形状的折线就是 Roofline：左边是带宽受限的斜坡，右边是算力受限的平台。

## 平衡点

令 `峰值算力 = AI × 带宽`，得到平衡点：

```text
AI_balance = 峰值算力 / 内存带宽
```

| 芯片 | 峰值算力 | 带宽 | 平衡点（FLOPs/Byte） |
|---|---:|---:|---:|
| Ascend 910A FP16 | 256 TFLOPS | 1.2 TB/s | 约 213 |
| Ascend 910B1 FP16 | 414 TFLOPS | 1.6 TB/s | 约 259 |
| Ascend 950PR FP8 | 1 PFLOPS | 1.6 TB/s | 约 625 |
| Ascend 950DT FP8 | 1 PFLOPS | 4 TB/s | 约 250 |
| Ascend 960DT FP8 | 2 PFLOPS | 9.6 TB/s | 约 208 |

- 算子 AI < 平衡点：**带宽受限**，优化方向是减少 HBM 往返、提高数据复用（融合、tiling、L2 友好切分）。
- 算子 AI > 平衡点：**算力受限**，优化方向是压榨 Cube/Vector 利用率、减少无效计算和同步。

注意：950 的算力是 FP8 口径，不能拿 FP16 的 AI 直接比；精度变了，平衡点也变。

## 怎么用

1. **数 FLOPs**：矩阵乘是 `2×M×N×K`；卷积按乘加次数算；逐元素算子按元素数×每元素运算数算。
2. **数 Bytes**：至少算一遍输入+输出；如果 tiling 导致重复读，按实际 HBM 流量算，不是张量大小。
3. **算 AI**：FLOPs / Bytes。
4. **对照平衡点**：判断瓶颈在带宽还是算力。
5. **用实测校正**：Roofline 给的是上界，实际还要看指令效率、L2 命中、bank 冲突、同步开销。

## 例子：910B 上的 FP16 矩阵乘

`M=N=K=4096` 的 FP16 矩阵乘：

- FLOPs = `2 × 4096³ ≈ 137 GFLOP`
- 最少访存 = 读 A/B + 写 C = `(4096² × 2 × 2 + 4096² × 4) ≈ 134 MB`
- AI ≈ `137e9 / 134e6 ≈ 1022 FLOPs/Byte`

1022 > 259，理论上算力受限，应该能跑到接近峰值；实际能不能到，取决于 tiling、L0C 容量、双缓冲和 HBM 带宽是否被其他流量占用。

如果是逐元素 `y = relu(x)`：每个元素读 2 B、写 2 B、算 1 次比较，AI ≈ 0.25，远低于平衡点，必然是带宽受限——这时优化算力没有意义，应该减少读写或做算子融合。

## Python 小工具

```python
def roofline(flops, bytes_moved, peak_tflops, bandwidth_tbs):
    ai = flops / bytes_moved
    balance = (peak_tflops * 1e12) / (bandwidth_tbs * 1e12)
    bound = "bandwidth" if ai < balance else "compute"
    upper = min(peak_tflops * 1e12, ai * bandwidth_tbs * 1e12)
    return ai, balance, bound, upper / 1e12  # TFLOPS

# 910B1 FP16：414 TFLOPS，1.6 TB/s
print(roofline(137e9, 134e6, 414, 1.6))
```

## 局限

- **峰值是标称值**：实际频率、功耗墙、降频都会让峰值缩水。
- **只考虑 HBM**：L2 命中、片上复用会让实际带宽高于 HBM 标称值，Roofline 会低估性能。
- **不管延迟**：Roofline 是吞吐模型，不解释“为什么流水没排满”。
- **稀疏/低精度**：稀疏算力的口径（是否含 2:4）不同，不能直接比。
- **多卡**：Roofline 是单卡模型；多卡还要叠加通信瓶颈。

## 950 系列怎么套

950 的峰值算力用 FP8/FP4 口径，带宽用 HiBL/HiZQ 的实测值，不能拿 910B 的 FP16 平衡点直接外推。比如 950PR 的 FP8 平衡点约 625，比 910B1 的 259 高得多——同样的算子在 950PR 上更容易变成带宽受限，tiling 和融合策略要重做。

## 相关链接

- [HBM 高带宽内存](/npu-glossary/device-hardware/hbm)
- [L2 Buffer](/npu-glossary/device-hardware/l2-buffer)
- [AI Core 架构演进](/npu-glossary/device-hardware/ai-core-evolution)
- [芯片规格总表](/npu-glossary/specs)

## 参考

- 昇腾 910 架构白皮书（32 核、256 TFLOPS、HBM2 1.2 TB/s）：<https://www-file.huawei.com/admin/asset/v1/pro/view/6ca306adab0a4852bacffce25f5573ec.pdf>
- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
