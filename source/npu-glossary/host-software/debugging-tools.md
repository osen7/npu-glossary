# 什么是调试工具 (Debugging Tools)？

昇腾的调试不是“一个 gdb 走天下”，而是按层排：框架/Python → CANN 日志 → 设备健康 → 性能 timeline。先定位在哪一层失败，再选工具；一上来就抓 kernel 往往方向错了。

## 分层排查

| 层 | 工具 | 看什么 |
|---|---|---|
| 框架/Python | 框架日志、`aclGetRecentErrMsg()` | 算子是否落到 NPU、参数/ dtype 错误 |
| CANN | `ASCEND_GLOBAL_LOG_LEVEL`、slog 日志 | 图编译、算子注册、内存分配 |
| 设备 | `npu-smi`、`ascend-dmi`、`msnpureport` | 掉卡、温度、固件、device 日志 |
| 性能 | `msprof` | timeline、流水、HBM 带宽 |

## 常用手段

### 1. 打开 CANN 日志

```bash
export ASCEND_GLOBAL_LOG_LEVEL=1      # 0 debug / 1 info / 2 warning / 3 error
export ASCEND_SLOG_PRINT_TO_STDOUT=1  # 日志直接打到终端
```

日志默认落在 `/var/log/npu/slog/` 下；容器里要确认该目录已挂载。复现后先看第一条 ERROR，不要从最后一行倒着猜。

### 2. 拿 AscendCL 错误信息

```c
const char *msg = aclGetRecentErrMsg();
```

AscendCL 接口返回错误码后，用它取最近一条错误描述；比只打印错误码有用得多。

### 3. 看设备健康

```bash
npu-smi info                 # 卡列表、驱动版本
npu-smi info -t health -i 0  # 健康状态
npu-smi info -t board -i 0   # 固件/驱动版本
ascend-dmi -c                # 设备自检（具体参数以帮助为准）
```

`npu-smi` 看不到卡时，先查驱动/固件和 `/dev/davinci*`，不要继续查模型。

### 4. 导出 device 日志

`msnpureport` 用来导出 device 侧日志和黑匣子信息；掉卡、超时、固件异常时，它是提交问题单的关键材料。具体参数随版本变化，先跑 `msnpureport -h`。

### 5. 性能问题用 msprof

功能正常但慢，不要用调试器；用 [msprof](/npu-glossary/host-software/msprof) 看 timeline、AI Core/MTE/HBM 指标，再按 [性能瓶颈分析](/npu-glossary/perf/performance-bottleneck) 的流程定位。

## 常见错误模式

- **`ACL_ERROR_*` / device not found**：驱动、权限、容器设备挂载。
- **算子未注册**：自定义算子没装到 OPP，或 CANN 版本不支持。
- **HBM OOM**：模型/激活/workspace 超容量；看 `npu-smi info` 和 tiling 的 workspace。
- **HCCL timeout**：rank/world_size、MASTER_ADDR/PORT、网络/防火墙；调 `HCCL_CONNECT_TIMEOUT` 只能缓解，不能修复拓扑错误。
- **结果错但不报错**：format/对齐/tiling/同步问题，先用小 shape 单算子复现。

## 950 系列

950 需要 CANN 9.x 的工具链；旧版 `msprof`/`msnpureport` 可能不认识新芯片或新指标。调试前先确认工具版本与 CANN/驱动匹配，否则日志和 timeline 可能不完整。

## 相关链接

- [msprof](/npu-glossary/host-software/msprof)
- [驱动与固件](/npu-glossary/host-software/driver)
- [CANN](/npu-glossary/host-software/cann)
- [AscendCL](/npu-glossary/host-software/ascendcl)
- [性能瓶颈分析](/npu-glossary/perf/performance-bottleneck)

## 参考

- 华为 CANN 文档总入口（日志/性能调优/故障处理章节）：<https://www.hiascend.com/document>
