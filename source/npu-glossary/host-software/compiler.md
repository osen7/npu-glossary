# 什么是昇腾编译器？

昇腾的“编译”有两条完全不同的路径：**模型编译**把框架模型转成 `.om`，由 ATC 完成；**算子编译**把 Ascend C/TBE 源码编成算子二进制，由 `bisheng`/`ccec` 完成。把两者混为一谈，是排查“编译失败”时最常见的误判。

## 两条路径

```text
模型：PyTorch/ONNX → ATC → .om → AscendCL/GE 加载执行
算子：Ascend C/TBE 源码 → bisheng/ccec → 算子包（.so/.run）→ OPP → GE 调用
```

- **ATC**：做图解析、算子映射、图优化、内存规划，最后打包成 om；它不负责把 C++ 源码编成机器码。
- **bisheng/ccec**：把 device 侧 kernel 编译成 AI Core 指令，把 host 侧 tiling/调度代码编译成主机二进制。
- **msopgen**：生成自定义算子工程骨架（`op_host`、`op_kernel`、原型、CMake），再交给编译器。
- **OPP**：算子包的安装目录，GE 从这里找算子实现。

## 编译产物

| 产物 | 来源 | 用途 |
|---|---|---|
| `.om` | ATC | 整图离线模型，AscendCL 加载 |
| `.so` | bisheng/ccec | 算子动态库，算子包的一部分 |
| `.run` | 算子工程打包 | 安装到 OPP 的算子包 |
| `.o` | 编译器 | 中间目标文件 |

om 是“某颗芯片 + 某个 CANN 版本”的产物；换 `--soc_version` 或跨大版本升级 CANN，通常要重新转换。算子包同理：为 910B 编的算子不能指望在 950 上直接跑。

## 和 nvcc 的差异

- `nvcc` 同时处理 host/device 代码；昇腾把模型编译（ATC）和算子编译（bisheng/ccec）分开。
- CUDA 的 kernel 启动用 `<<<>>>`；Ascend C 也用 `<<<blockDim, l2ctrl, stream>>>`，但背后的运行时、参数打包和 tiling 机制不同。
- 昇腾多了一层“算子包 + OPP + 算子信息库”的注册流程；不是编译完就能被 GE 找到。

## 常见编译问题

- **模型转换失败**：先看是解析阶段（opset/自定义算子/权重）还是算子编译阶段（不支持/属性越界/dtype 不匹配）。
- **算子编译失败**：看 `bisheng`/`ccec` 的报错，常见是 Ascend C API 用错、tiling 结构不匹配、`TPosition` 非法。
- **编译成功但加载失败**：om/算子包与芯片型号、CANN 版本不匹配，或 OPP 没装到正确路径。
- **编译成功但结果错**：tiling 参数、format、对齐、同步问题，不是编译器本身。

## 950 系列

950 需要支持该芯片的 CANN 9.x 编译器和运行时；SIMD/SIMT、FP8/FP4 相关接口只在对应版本里有。用 910B 的工具链编 950 算子，通常会在编译或加载阶段失败，不要靠“改个 soc_version”硬试。

## 相关链接

- [ATC 模型转换](/npu-glossary/host-software/atc)
- [算子库](/npu-glossary/host-software/operator-library)
- [Ascend C](/npu-glossary/device-software/ascend-c)
- [TBE 算子开发](/npu-glossary/device-software/tbe)
- [CANN](/npu-glossary/host-software/cann)

## 参考

- 华为 CANN 文档总入口（Ascend C 编译器与算子工程章节）：<https://www.hiascend.com/document>
