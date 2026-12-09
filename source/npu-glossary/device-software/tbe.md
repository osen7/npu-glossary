# 什么是 TBE 算子开发？

TBE（Tensor Boost Engine）是昇腾早期的算子开发框架，基于 TVM 的 Python DSL：用 `te.lang.cce` 描述“算什么”，用 schedule 描述“怎么映射到硬件”。CANN 6.0 之后，Ascend C 成为主推的算子开发方式；TBE 仍有存量算子，但新算子（尤其 950）应优先 Ascend C。

## 在软件栈中的位置

```text
PyTorch / TensorFlow
        │
   TBE（Python DSL，自动 schedule）
        │
   TVM / CCE 代码生成
        │
     AI Core
```

TBE 的抽象层级比 Ascend C 高：tiling、搬运、同步很多由框架自动生成，开发快，但对极端性能场景的控制力不如 Ascend C。

## 编程模型

TBE 算子通常分两步：

1. **compute**：用 `te.lang.cce` 的算子描述计算，例如 `tbe.vadd(x, y)`。
2. **schedule**：用 TVM 的 schedule 描述切分、绑定、双缓冲；TBE 也提供 `auto_schedule`。

```python
# 骨架：CANN 5.x/6.x 风格的 TBE 写法，接口随版本变化，不能直接编译
import te.lang.cce as tbe
from te import tvm

def add_compute(x, y):
    return tbe.vadd(x, y)

shape = (1024,)
x = tvm.placeholder(shape, name="x", dtype="float16")
y = tvm.placeholder(shape, name="y", dtype="float16")
z = add_compute(x, y)

with tvm.target.cce():
    sch = tbe.auto_schedule(z)
    tvm.build(sch, [x, y, z], name="add")
```

实际工程的目录、`op_info`、`tiling` 注册、算子原型定义比这段复杂；这里只表达 compute/schedule 的分工。

## TBE vs Ascend C

| | TBE | Ascend C |
|---|---|---|
| 语言 | Python DSL（TVM） | C++ |
| 抽象层级 | 高，自动 schedule | 低，显式控制 |
| 开发速度 | 快 | 慢 |
| 性能上限 | 中 | 高 |
| 适用 | 存量算子、快速验证 | 新算子、极致性能、950 |
| 生命周期 | 维护存量 | 主推 |

## 什么时候还用 TBE

- 维护已有 TBE 算子，不想重写；
- 算子逻辑简单、对性能不敏感；
- 需要快速验证算法，再决定是否用 Ascend C 重写。

如果是 910B/950 上的新算子，建议直接 Ascend C：TBE 对 SIMD/SIMT、FP8/FP4 等新特性的支持不如 Ascend C 及时。

## 性能要点

- **schedule 决定成败**：同样的 compute，tiling/双缓冲不同，性能可能差几倍。
- **自动 schedule 不是万能**：复杂算子要手写 schedule 或混合使用。
- **版本敏感**：TBE 的 API 在 CANN 5.x/6.x/7.x 之间变化较大，代码必须注明版本。
- **迁移成本**：TBE 算子迁移到 Ascend C 不是逐行翻译，要重写数据搬运和同步。

## 950 系列

华为公开的 950 资料以 Ascend C、SIMD/SIMT、FP8/FP4 为主，没有提到 TBE 对新特性的支持。新算子不要从 TBE 起步。

## 相关链接

- [Ascend C](/npu-glossary/device-software/ascend-c)
- [CANN](/npu-glossary/host-software/cann)
- [AI Core](/npu-glossary/device-hardware/ai-core)

## 参考

- 华为 CANN 文档总入口（按版本选择算子开发 / 运行时 / 工具章节）：<https://www.hiascend.com/document>
