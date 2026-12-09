# 什么是张量视图 (Tensor View)？

张量视图是对一块已有内存的“带类型、带长度、带位置”的解释，不拥有内存。Ascend C 里的 `GlobalTensor` 和 `LocalTensor` 都是视图：前者看 GM，后者看 UB/L1/L0；`TQue::AllocTensor` 分配的是 buffer，返回的 `LocalTensor` 只是指向它的一个句柄。

## 视图与拷贝

| 操作 | 典型写法 | 是否拷贝数据 | 说明 |
|---|---|---|---|
| 地址偏移 | `x[offset]` | 否 | 作为 `DataCopy` 的源/目的地址使用 |
| 类型重解释 | `x.ReinterpretCast<T>()` | 否 | 同一段字节按另一种 dtype 读，长度按字节折算 |
| 标量读写 | `x.GetValue(i)` / `x.SetValue(i, v)` | 否 | 仅 UB（VECIN/VECCALC/VECOUT）支持；慢，只适合调试或少量数据 |
| 整块复制 | `DataCopy(dst, src, count)` | 是 | MTE2/MTE3 搬运，按元素个数或字节描述 |
| 队列申请 | `que.AllocTensor<T>()` | 否 | 从 UB 划一块，返回视图 |

`x[offset]` 不是“切出一个新的 `LocalTensor` 对象”，而是把偏移后的地址交给接口。需要“子张量”时，通常是保留原视图 + 记录 `offset/length`，在每次 `DataCopy`/计算时把偏移传进去；不要把它当成独立生命周期的对象存起来。

## 视图不拥有 buffer

`TQue` 的 buffer 有明确的生命周期：

```cpp
LocalTensor<half> x = inQue.AllocTensor<half>();  // 借一块 buffer
DataCopy(x, xGm[offset], tileLen);
inQue.EnQue(x);
// ...
LocalTensor<half> y = inQue.DeQue<half>();
Add(y, y, y, tileLen);
inQue.FreeTensor(y);                              // 归还，之后不能再读写
```

`FreeTensor` 之后，指向这块 buffer 的所有视图都失效；`EnQue`/`DeQue` 之间也不能让另一个视图偷偷改写同一块内存。视图本身不检查生命周期，越界或悬空访问不会报错，直接踩坏相邻 buffer。

## 位置决定视图能做什么

| 位置 | 视图类型 | 能做什么 |
|---|---|---|
| GM | `GlobalTensor<T>` | `SetGlobalBuffer` 绑定，`DataCopy` 整块搬 |
| UB | `LocalTensor<T>` | Vector/Scalar 计算，`DataCopy` 进出 |
| L1 | `LocalTensor<T>` | Cube 输入中转，`LoadData` 到 L0 |
| L0A/L0B | `LocalTensor<T>` | Cube 左右矩阵，`Matmul` 使用 |
| L0C | `LocalTensor<T>` | Cube 结果，`Fixpipe` 搬出 |

同一个 `LocalTensor<T>` 类型在不同 `TPosition` 上语义不同：不能把 UB 的视图直接传给需要 L0A 的接口，也不能假设 `LocalTensor` 可以跨位置赋值。位置由 `TQue`/`TBuf` 的模板参数或 `TPosition` 决定。

## 类型重解释的边界

`LocalTensor::ReinterpretCast<T>()` 是成员函数，只改变“怎么解释这段字节”，不改变字节数和布局：

- FP16 的 16 个元素是 32 B，重解释成 FP32 只有 8 个元素；长度要按 `字节数 / sizeof(T)` 重算。
- 对齐要求跟着新类型走：UB 32 B、L1 32 B、L0A/L0B 512 B；不满足时可能搬错或报错。
- 分形布局不会因为重解释而改变；NZ 还是 NZ，不能靠 `ReinterpretCast` 把 NZ 变成 ND。

## 常见错误

- **把偏移当子张量**：`x[offset]` 只是地址，不能当独立对象长期保存。
- **Free 后继续用视图**：`FreeTensor` 归还 buffer，旧视图悬空。
- **跨位置传递**：UB 视图传给需要 L1/L0 的接口，编译不过或行为错。
- **重解释不折算长度**：按元素个数而不是字节数算，越界。
- **忽略对齐**：尾块/偏移不是 32 B 倍数，`DataCopy` 被截断。
- **把 `GetValue/SetValue` 用在热路径**：逐元素访问会退化成标量循环。

## 相关链接

- [张量 (Tensor)](/npu-glossary/device-software/tensor)
- [内存管理](/npu-glossary/device-software/memory-management)
- [数据搬运 (Data Copy)](/npu-glossary/device-software/data-copy)
- [统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)
- [分形格式 (ND/NZ)](/npu-glossary/device-hardware/fractal-format)

## 参考

- 华为 CANN 文档总入口（Ascend C 数据结构与 LocalTensor/GlobalTensor）：<https://www.hiascend.com/document>
- 华为 CANN《存储单元》（UB/L1/L0 的位置与用途）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
