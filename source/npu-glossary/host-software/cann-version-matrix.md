# CANN 版本怎么和芯片、驱动、框架对齐？

CANN 的版本不是单独一个数字，而是四层要对齐：芯片/SoC、驱动与固件、CANN、框架适配层（torch_npu 或 MindSpore）。其中任何一层换大版本，另外三层都要重新核对；只看 `pip show` 里的一个版本号，排查不了“能装不能跑”的问题。

## 四层版本

| 层 | 看什么 | 典型查询方式 |
|---|---|---|
| 芯片/SoC | 910B、910C、950PR、950DT 等 | `npu-smi info` 的型号列 |
| 驱动/固件 | 驱动包与固件版本 | `npu-smi info -t board -i N` 的 Software / Firmware Version |
| CANN | toolkit 与 runtime 版本 | CANN 安装目录的版本文件，或官方版本说明 |
| 框架适配 | torch_npu、MindSpore 版本 | `torch_npu.__version__`、`mindspore.__version__` |

芯片型号决定“能不能用某个 CANN 大版本”；驱动/固件决定“CANN 能不能识别设备”；框架适配层决定“Python 侧能不能 import、算子能不能落到设备”。三层里任何一层不匹配，表现都可能是 import 失败、`aclInit` 失败、算子未注册或结果错。

## 芯片 × CANN 的粗矩阵

| 芯片 | CANN 8.x | CANN 9.x | 说明 |
|---|---|---|---|
| 310 / 310P | 支持 | 以对应版本说明为准 | 边缘/推理产品，版本节奏与数据中心不同 |
| 910A | 早期版本支持 | 以对应版本说明为准 | 老平台，新 CANN 未必继续覆盖 |
| 910B / 910C | 支持 | 继续支持 | 8.x 是常用版本，9.x 增加新特性并延续支持 |
| 950PR / 950DT | 不支持 | 支持 | 950 需要支持该芯片的 CANN 9.x 与配套驱动 |

这张表只到“大版本”粒度，不能替代官方配套表：同一 CANN 大版本下，不同小版本对 SKU、驱动、固件的要求不同；950 还分 PR/DT 两个 SKU，发布节奏也不同。具体到某个小版本，必须查华为的《CANN 版本配套关系》和对应产品的版本说明书。

## 升级顺序

推荐顺序是 **驱动/固件 → CANN → 框架适配层**：

1. 先确认目标芯片在目标 CANN 版本的支持列表里；
2. 按配套表升级驱动/固件，重启并确认 `npu-smi info` 能识别所有卡；
3. 安装/升级 CANN，跑一个最小 AscendCL 或算子样例；
4. 最后升级 torch_npu / MindSpore，跑模型级冒烟。

反过来先升框架，常见结果是 import 成功但算子大面积回退或报错，排查时会被“Python 层看起来正常”误导。

## 常见不匹配症状

- **`import torch_npu` 报符号未定义/版本不匹配**：框架适配层与 CANN 不匹配。
- **`aclInit` 或 `aclrtSetDevice` 失败**：驱动/固件与 CANN 不匹配，或设备节点没挂进容器。
- **算子未注册/转换失败**：CANN 版本不支持该算子或该 dtype，或自定义算子包没装到 OPP。
- **能跑但结果错**：芯片型号与编译时 `soc_version` 不一致，或 tiling 按错平台算。
- **950 上直接报不支持**：CANN 还是 8.x，或驱动/固件没换到配套版本。

## 版本记录建议

在项目里固定一份 `versions.txt` 或环境清单，至少记录：芯片型号、驱动/固件、CANN、torch_npu/MindSpore、Python、模型/算子包版本。复现性能或精度问题时，先对这份清单，再谈代码。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [驱动与固件](/npu-glossary/host-software/driver)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [PyTorch NPU](/npu-glossary/host-software/pytorch-npu)
- [MindSpore](/npu-glossary/host-software/mindspore)

## 参考

- 华为 CANN 文档总入口（版本配套关系、安装升级）：<https://www.hiascend.com/document>
- 华为 CANN《存储单元》（CANN 架构与芯片能力查询的入口之一）：<https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-storage-unit>
