# 什么是数据搬运 (Data Copy)？

数据搬运（Data Copy）是 Ascend C 里按块搬数据的动作族，由 [MTE 搬运引擎](/npu-glossary/device-hardware/mte) 的 MTE1/MTE2/MTE3 与 Fixpipe 执行，覆盖 GM 与 [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)、[L1 Buffer](/npu-glossary/device-hardware/l1-buffer)、[L0 Buffer](/npu-glossary/device-hardware/l0-buffer) 之间的整块移动。它没有逐元素的 load/store：一次调用搬一整块，块内地址连续，搬多少、从哪搬全由参数给出。

## 谁搬，搬到哪

| 方向 | 执行单元 | 接口 | 位置标记（源 → 目的） |
|---|---|---|---|
| GM → UB | MTE2 | `DataCopy` | GM → `VECIN` |
| GM → L1 | MTE2 | `DataCopy` | GM → `A1` |
| L1 → L0A/L0B | MTE1 | `LoadData` | `A1`/`B1` → `A2`/`B2` |
| L0C → GM（950 起可到 UB） | Fixpipe | `Fixpipe` | `CO1` → `CO2`（映射随产品） |
| UB → GM | MTE3 | `DataCopy` | `VECOUT` → GM |
| UB → L1、L1 → GM | MTE3 | `DataCopy` | — |

记法：**MTE2 搬进来，MTE3 搬出去，MTE1 在 L1 与 L0 之间倒手**。这句有架构限定：耦合架构（如 910A）上 MTE1 还负责 L1 → UB；910B 的 AIC/AIV 分离，跨核数据经 L2，不走这条通路。接口名相同也不代表方向相同——`DataCopy` 靠参数位置区分：`GlobalTensor` 在后是搬入，在前是搬出。Cube 的操作数不从 UB 走，`Matmul(ubA, ubB, ...)` 这种写法是错的。

## 对齐：32 B 与 512 B

| 访问路径 | 对齐要求 | 说明 |
|---|---|---|
| GM↔UB、GM↔L1 | 32 B | 搬运字节数应是 32 B 的整数倍；half 时元素数为 16 的倍数 |
| L1 ↔ L0A/L0B | 512 B | 一个 16×16 的 FP16 分形正好 512 B，`LoadData` 按分形搬 |
| L0C 搬出 | 32 B | `Fixpipe` 的目的侧（CO2）另有 64 B 口径，两说并存，以对应版本文档为准 |

不对齐未必报错：`DataCopy` 对不足 32 B 的尾部按 32 B 向下取整，`DataCopy(x, xGm[off], 100)` 只搬走 96 个 half（192 B），剩下 4 个元素被静默丢掉——不报错，但结果就是错的。要搬满得换 `DataCopyPad`，用 `DataCopyExtParams` 按字节描述块，搬入补一个不影响结果的值，搬出只写有效字节。地址本身也要对齐：从 `xGm[off + 1]` 起搬整块，长度再整也会踩到非对齐。

`DataCopy` 另有一个带 `DataCopyParams` 的重载，按 `blockCount`/`blockLen`/`srcStride` 分段搬，段间可以留空洞，适合按行取子块；`blockLen` 与 stride 的单位是 32 B 的块数，不是元素数；按元素数填，就会搬到别的行上。

## 尾块与连续大块

- **算清有效长度**：`n = min(TILE_LEN, end - off)`，尾块单独走一次，不要混在循环里复用同一个 count。
- **尾块不走普通 `DataCopy`**：Vector 路径用 `DataCopyPad`，Cube 路径交给 `Matmul` 的 `SetTail`，不要自己拿 M/N 去切分形块。
- **尾块别参与预取**：双缓冲的预取次数是"块数 − 1"，循环边界按块数写，最后一块只搬不算下一块。
- **按字节折算尾块**：尾块的有效字节是 `(end - off) * sizeof(T)`，补到 32 B 的整数倍再搬；补出来的部分只留在 UB，不要写回 GM。
- **优先连续大块**：一次 `DataCopy` 搬连续大块只产生一条搬运描述，请求数最少、更容易合并成大事务；按行、按元素拆成多次，[BIU](/npu-glossary/device-hardware/bus-interface-unit) 排队，实际带宽会掉下来。矩阵先转成 NZ 分形再搬，让一次 `LoadData` 正好是一个 16×16 块。

反过来，块也不是越大越好：超过片上容量就放不下，切块上限由 [分块 (Tiling)](/npu-glossary/device-software/tiling) 与 buffer 份数共同决定（见[双缓冲 (Double Buffering)](/npu-glossary/device-software/double-buffering)）。另外 910B 上 Vector 不经过 L1 Buffer 去读 GM，"先搬到 L1 再让 Vector 读"这条路不通，Vector 的数据只能落在 UB。

## 搬得多快算够

单核 MTE 的实际带宽、每条请求的固定开销，华为没有公开数字，判断只能靠 [msprof](/npu-glossary/host-software/msprof)：MTE2 忙碌率低而 Vector 在等，说明瓶颈在搬入；搬出忙、搬入闲，先查输出队列是不是只有一份。这些指标反映流水配合，不对应某个理论峰值。

搬运规格也会影响结果：`blockLen` 拉长、`blockCount` 减少，固定开销被摊薄，但单次等待变长，双缓冲能盖住的窗口随之变化。两边怎么取舍，只能在实测里定。

## 相关链接

- 下一跳：[流水线 (Pipeline)](/npu-glossary/device-software/pipeline)
- 官方：华为 CANN《存储单元》（MTE1/2/3 与对齐）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
