# 什么是 L0 Buffer？

L0 Buffer 是 Cube 计算单元专用的片上存储，分三块：L0A 存左矩阵 A，L0B 存右矩阵 B，L0C 存结果/累加器。它离 Cube 最近，容量最小，只服务矩阵乘。

## 容量与对齐

| 存储 | 910A | 910B | 对齐 |
|---|---:|---:|---|
| L0A | 64 KB | 64 KB | 512 B |
| L0B | 64 KB | 64 KB | 512 B |
| L0C | 256 KB | 128 KB | 64 B |

L0 的总量很小，所以 Cube 必须把大矩阵切成 16×16×16 的分形块，反复“搬入—计算—累加”。

## 数据流

```text
L1 ──MTE1──▶ L0A/L0B ──▶ Cube ──▶ L0C ──Fixpipe──▶ GM（950 起可到 UB）
```

- L1 → L0 由 MTE1 搬运，接口是 `LoadData`，不是 `LoadL0A`。
- Cube 从 L0A/L0B 读操作数，把结果写 L0C。
- L0C 的结果由 Fixpipe 搬出到 GM（950 起可到 UB），可顺带做量化、类型转换、格式转换。
- L0 不直连 GM，也不直连 UB；L0A/L0B 经 L1 搬入，L0C 经 Fixpipe 搬出。

## 编程方式

Ascend C 的 `Matmul` 接口会自动管理 L0 的搬运和双缓冲，业务代码通常不需要直接操作 L0。只有在手写流水或做极端优化时，才会用到：

```cpp
// 骨架：L1 → L0A，实际参数按分形格式和对齐要求填写
LoadData(l0a, l1a, loadDataParams);
```

`LoadL0A`、`StoreL0C` 不是 Ascend C 的 API；正确接口是 `LoadData`、`Matmul`、`Fixpipe`。

## Tiling 约束

L0C 决定单次矩阵乘的 tile 上限：

```text
baseM × baseN × sizeof(C) ≤ L0C 容量
```

- 910B（128 KB，FP32 累加）：`baseM × baseN ≤ 32768`，例如 128×256、256×128。
- 910A（256 KB，FP32 累加）：`baseM × baseN ≤ 65536`，例如 256×256。

超过这个上限就要把 C 矩阵切块，分多次累加或分多次写出。L0A/L0B 也要满足 `baseM × baseK × sizeof(A)`、`baseK × baseN × sizeof(B)` 不超过 64 KB（按字节计）。

## 双缓冲

Cube 的吞吐依赖“搬下一块”和“算当前块”重叠。`Matmul` 会根据 tiling 自动开 L1/L0 的 ping-pong；手写时通常开两组 L0A/L0B，用事件同步切换。注意 910A/910B 的 L0 容量不同，同一套 tiling 不能无脑跨代复用。

## 950 系列

950 的 L0 容量、分形尺寸、是否仍区分 L0A/L0B/L0C 均未公开。950 支持 FP8/FP4，tiling 的字节数会变化，迁移时需要重新算容量约束，不能直接套 910B 的参数。

## 相关链接

- [Cube 计算单元](/npu-glossary/device-hardware/cube-unit)
- [L1 Buffer](/npu-glossary/device-hardware/l1-buffer)
- [MTE 搬运引擎](/npu-glossary/device-hardware/mte)
- [AI Core](/npu-glossary/device-hardware/ai-core)

## 参考

- 华为 CANN《存储单元》（MTE 1/2/3、UB/L1/L0 的分工）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
- CANN 基本架构（UB / L1 / L0 容量与数据通路）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md>
