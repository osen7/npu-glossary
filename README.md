# 昇腾 NPU 术语词典

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-69%20entries-2f6f9f)](source/index.rst)
[![Sphinx](https://img.shields.io/badge/Sphinx-7.4-8a2be2)](https://www.sphinx-doc.org/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab)](https://www.python.org/)

面向华为昇腾（Ascend）NPU 的中文术语词典。目标是把芯片架构、片上存储、软件栈和性能优化放进同一套超文本里：每个术语有定义、有数据通路、有可核对的数字出处。

> 这不是 GPU 术语的中译。Warp、Tensor Core、Occupancy 这类概念在 910B 上没有一一对应物，本词典会明确写“不能硬套”，而不是换一个词继续讲。

## 为什么做这个

昇腾资料分散在 CANN 文档、芯片规格、算子开发指南和全联接大会路线图里；中文博客又经常把 MTE、UB/L1、910B 的算力写错。本词典用两条规则解决：

1. **单一事实来源**：所有芯片数字集中在 [芯片规格总表](source/npu-glossary/specs.md)，其他页面只引用，不重复维护。
2. **逐行来源级别**：官方 / 发布会 / 公开报道 / 社区整理 / 未公开，每行都标，避免把媒体转述当成 datasheet。

## 收录范围

| 章节 | 篇数 | 内容 |
|---|---:|---|
| [设备硬件](source/npu-glossary/device-hardware/index.rst) | 25 | 达芬奇架构、AI Core / AI CPU / AIC/AIV、Cube / Vector / Scalar / SIMD-SIMT、MTE / Fixpipe、L0 / L1 / L2 / UB、HBM / HiBL-HiZQ、BIU、HCCS / UnifiedBus、SoC、DVPP、分形格式、代际演进 |
| [设备软件](source/npu-glossary/device-software/index.rst) | 13 | Ascend C、TBE、算子、Kernel、Tiling、内存管理、张量、流水线、双缓冲、数据搬运、同步、算子融合、算子调度 |
| [主机软件](source/npu-glossary/host-software/index.rst) | 13 | CANN、AscendCL、HCCL、Runtime、Driver、ATC、算子库、编译器、量化工具、调试工具、msprof、PyTorch NPU、MindSpore |
| [性能](source/npu-glossary/perf/index.rst) | 18 | Roofline、算术强度、带宽/算力受限、访存连续性、延迟隐藏、利用率、量化、访存优化、数据局部性、流水线优化、多核、自动调优、任务调度、稀疏化、混合精度、瓶颈分析 |
| **合计** | **69** | 另有 [术语表](source/npu-glossary/glossary.rst)、[roadmap](source/npu-glossary/roadmap.md) 与 [变更记录](CHANGELOG.md) |

![昇腾 AI Core 数据通路](source/npu-glossary/device-hardware/npu-ai-core.svg)

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make html     # build/html/index.html
make check    # 严格构建：warning 视为错误
```

`requirements.txt` 固定了 Sphinx 7.4.x、myst-parser 3.0.x 和 RTD 主题；`.readthedocs.yaml` 已按 Sphinx 配好，可直接导入 Read the Docs。

## 项目结构

```text
npu-glossary/
├── source/
│   ├── conf.py                 # Sphinx 配置
│   ├── index.rst               # 文档入口
│   ├── _static/custom.css
│   └── npu-glossary/
│       ├── specs.md            # 芯片规格总表（单一事实来源）
│       ├── glossary.rst        # 术语表
│       ├── roadmap.md          # 可选增补
│       ├── device-hardware/    # 25 篇
│       ├── device-software/    # 13 篇
│       ├── host-software/      # 13 篇
│       └── perf/               # 18 篇
├── Makefile
├── requirements.txt
├── .readthedocs.yaml
└── CHANGELOG.md
```

## 数据口径

| 标记 | 含义 |
|---|---|
| 官方 | 华为/CANN 文档或华为产品页，链接可直接点开 |
| 发布会 | 华为全联接大会公布，本文引用媒体转述，不是 datasheet |
| 公开报道 | 媒体/分析文章，非华为正式规格 |
| 社区整理 | 伙伴/社区参数表，无单一官方来源 |
| 未公开 | 厂商未披露，本文不填数字 |

[芯片规格总表](source/npu-glossary/specs.md) 的每一行都带来源级别和链接，表末“来源审计”列出哪些是官方、哪些是发布会/媒体、哪些是社区整理。引用本词典时，请把来源级别一起写出去。

## 设计原则

- **术语先对齐，再解释**：先给一句话定义，再讲数据通路、容量约束和编程接口。
- **正文互链**：每篇至少挂 3–5 个相关术语，按“硬件 → 软件 → 性能”可以顺着读。
- **代码只写真实 API**：`DataCopy`、`LoadData`、`Matmul`、`Fixpipe`、`PipeBarrier` 等；无法编译验证的代码标“骨架”，并说明省略了什么。
- **不硬套 GPU**：SM、Warp、Tensor Core、Occupancy 这些概念，先判断在 910B/950 上有没有对应物，再决定怎么写。
- **数字随版本走**：CANN 8.x/9.x、910B/910C/950 的口径不同，页面里标适用版本。

## 贡献

欢迎 Issue/PR 纠错或新增词条。提交前请确认：

1. 数字有出处，媒体/社区数据标注来源级别；
2. 代码对齐官方 API，无法编译的标“骨架”；
3. 不写“预计”“推测”，未公开就写“未公开”；
4. 新增词条同步更新本章 `index.rst` 与 `roadmap.md`，并跑 `make check`。

## 许可与致谢

本项目采用 [MIT License](LICENSE)。

结构与写作风格参考了 [gpu-glossary](https://github.com/modal-labs/gpu-glossary) 和 [gpu-glossary-zh](https://github.com/miter6/gpu-glossary-zh)（MIT）。事实来源以华为 CANN 文档、昇腾产品页和华为全联接大会公开材料为主，详见各页“参考”与 [芯片规格总表](source/npu-glossary/specs.md) 的来源列。
