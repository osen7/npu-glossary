# 什么是 ATC？

ATC（Ascend Tensor Compiler）是 [CANN](/npu-glossary/host-software/cann) 工具链里的离线模型编译工具，把 ONNX、Caffe、TensorFlow 等框架导出的模型编译成昇腾设备可以直接加载的 `.om` 离线模型。它只负责编译，不负责执行：把 om 加载到设备上跑的是 [AscendCL](/npu-glossary/host-software/ascendcl) 的模型接口。

一条 `atc` 命令内部走四步：解析框架模型、把框架算子映射到昇腾算子库、图优化（算子融合、常量折叠、格式转换、内存规划）、按目标芯片选择算子实现并打包成 om。算子二进制来自算子库和 TBE/Ascend C 的编译产物，ATC 自己不生成指令。这也决定了 **om 是“某颗芯片 + 某个 CANN 版本”的产物**：换 `--soc_version`，或跨大版本升级 CANN，都要重新转换。图优化与算子选择依赖 CANN 的图引擎 GE，所以同一张图用不同 CANN 版本转，产物也可能不同。

## 转换产物怎么用

om 的消费方是 AscendCL。`aclmdlLoadFromFile` 从文件加载模型并返回 `modelId`，权重与工作内存由系统管理；要在设备侧自己指定权重和 workspace，先用 `aclmdlQuerySize` 查询所需大小，再调 `aclmdlLoadFromFileWithMem`。加载成功只说明图能装进设备，推理时 shape、格式、dataset 配错照样算错，所以“转换失败”和“结果不对”是两条独立的排查线，不要混在一次实验里。

## 转换命令与常用参数

```bash
# 把 ONNX 编译成 910B 的离线模型，路径与型号按实际替换
atc --model=./resnet50.onnx \
    --framework=5 \
    --output=./resnet50_910b \
    --soc_version=Ascend910B3 \
    --input_format=NCHW \
    --input_shape="input:1,3,224,224"
```

| 参数 | 作用 | 常见坑 |
|---|---|---|
| `--model` | 模型文件路径 | Caffe 模型还要额外给 `--weight`；相对路径按执行目录解析 |
| `--framework` | 来源框架编号，ONNX 为 5 | 编号表以所用 CANN 版本的 ATC 文档为准 |
| `--output` | 输出 om 的**前缀**，不带 `.om` | 输出目录不存在时各版本处理不一致，常见 `E10001`（以实测版本为准） |
| `--soc_version` | 目标芯片型号，如 `Ascend910B3` | 与实机不符时可能转换成功、加载或执行失败 |
| `--input_format` | 输入数据格式，`NCHW`/`NHWC` | 不写时按来源框架取默认：ONNX/Caffe 为 NCHW，TensorFlow 为 NHWC |
| `--input_shape` | 显式指定输入 shape，某维写 `-1` 表示可变 | 维数与顺序要和模型输入一致，与图里写死的 shape 冲突会直接报错 |

`--soc_version` 是最容易被忽略的一个：它决定算子实现、对齐要求和片上切分。为 910B3 转出来的 om，不能指望在 310P 上跑。

## 动态 shape：先分档，再决定要不要动态

`--input_shape` 里把某一维写成 `-1`，只是声明这一维可变；ATC 还需要知道可变范围，通常配合 `--dynamic_dims` 枚举档位。该参数要求每档给出**整组维度**，只写 batch 数拼不出合法命令：

```bash
atc --model=./resnet50.onnx --framework=5 --output=./resnet50_dyn \
    --soc_version=Ascend910B3 --input_format=NCHW \
    --input_shape="input:-1,3,224,224" \
    --dynamic_dims="1,3,224,224;8,3,224,224"
```

只想改 batch 的话，用 `--dynamic_batch_size="1,8"` 更省事。每个档位都会生成一套调度与内存规划，档位越多，om 越大、加载越慢。

代价不止在转换期：shape 不固定时，算子不能假设输入大小，边界判断、对齐处理和 [Tiling](/npu-glossary/device-software/tiling) 选择都要留到运行期做，主机侧还要按实际 shape 重新做 tiling 与调度选择。所以推理服务通常把 batch 固定成少数几档，而不是全程 `-1`。

## 转换失败怎么排查

先分清报错发生在哪个阶段：解析阶段的报错多为 opset 版本、自定义算子、权重缺失；算子编译阶段的报错多为算子不支持、属性越界、数据类型不匹配，并会给出算子名与类型。算子不支持时，处理顺序是升级 CANN 到支持该算子的版本、换等价算子或改图、再确认该算子有没有 [AI CPU](/npu-glossary/device-hardware/ai-cpu) 实现——AICPU 下沉由 GE 按算子信息库决定，不是 ATC 的开关，没有实现就只能换算子或自研。shape 与格式对不上是最常见的“转成功但结果错”：`--input_shape` 的维数、顺序和 `--input_format` 要和模型定义一致，只改 shape 不改格式尤其容易踩。怀疑某个算子时，用 `--out_nodes` 把图切到出错算子附近，或先把可疑算子单独转成单算子模型，就能判断是算子问题还是整图问题。

## 相关链接

- [CANN](/npu-glossary/host-software/cann)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [算子 (Operator)](/npu-glossary/device-software/operator)
- [msprof](/npu-glossary/host-software/msprof)
- [华为 CANN《ATC 离线模型编译工具用户指南》（CANN 8.5.0）](https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/atctool/atlasatc_16_0001.html)
