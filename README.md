# 昇腾 NPU 术语词典

面向华为昇腾（Ascend）NPU 的中文术语词典，覆盖芯片架构、片上存储、软件栈与性能优化。文档使用 Sphinx + MyST 构建，可本地预览，也可部署到 Read the Docs。

> **版本口径：2026-12。** 内容以华为官方文档、CANN 文档和华为全联接大会公开信息为准。厂商未公开的参数一律写“未公开”，不做推测；媒体/社区数据标注“公开报道”。

## 收录范围

- **设备硬件**：达芬奇架构、AI Core / AI CPU / AIC/AIV、Cube / Vector / Scalar / SIMD/SIMT、MTE / Fixpipe、L0 / L1 / L2 / UB、HBM、BIU、HCCS、UnifiedBus、SoC、DVPP、分形格式，以及 310 → 910 → 910B/910C → 950 → 960 → 970 的代际演进。
- **设备软件**：Ascend C、TBE、算子、kernel、tiling、内存管理、张量、流水线、双缓冲、数据搬运、同步、算子融合。
- **主机软件**：CANN、AscendCL、HCCL、Runtime、Driver、ATC、算子库、编译器、量化工具、调试工具、msprof、PyTorch NPU、MindSpore。
- **性能**：Roofline、算术强度、带宽/算力受限、访存连续性、延迟隐藏、AI Core/带宽利用率、量化、瓶颈分析。
- **规格总表**：[芯片规格总表](source/npu-glossary/specs.md)，集中维护 310/310P/910A/910B/910C/950PR/950DT/960/970/980 的关键参数和出处。

当前 69 个内容页（硬件 25 / 软件 13 / 主机 13 / 性能 18）；本阶段 roadmap 已清空，后续增补按 issue 驱动。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make html     # 生成 build/html
make check    # 严格构建：warning 视为错误
```

打开 `build/html/index.html` 即可阅读。`make linkcheck` 可检查外链，华为文档站可能限制自动抓取，失败项需人工确认。

## 目录结构

```text
npu-glossary/
├── source/
│   ├── conf.py                 # Sphinx 配置
│   ├── index.rst               # 文档入口
│   ├── _static/custom.css
│   └── npu-glossary/
│       ├── readme.md
│       ├── specs.md            # 芯片规格总表（单一事实来源）
│       ├── roadmap.md          # 待写词条
│       ├── contributors.md
│       ├── device-hardware/
│       ├── device-software/
│       ├── host-software/
│       └── perf/
├── requirements.txt
├── Makefile
├── .readthedocs.yaml
└── README.md
```

## 与 gpu-glossary 的对齐

结构、问句标题、正文互链、每章配图和“超文本术语表”的组织方式参考 [gpu-glossary](https://github.com/modal-labs/gpu-glossary) 与 [gpu-glossary-zh](https://github.com/miter6/gpu-glossary-zh)（MIT）。差异是有意保留的：

- 上游 79 篇、平均 418 汉字、词条内不设 H2；本词典 69 篇、每篇 3–5 个 H2，便于中文技术读者按节跳读。
- 上游按 CUDA 的概念树展开；本词典按昇腾的 AIC/AIV、MTE、L0/L1/UB 和 CANN 工具链展开，不把 Warp/Occupancy 等 GPU 概念硬套到 910B 上。
- 每篇尽量保留一个“下一跳 + 一条官方链接”，但数字仍集中在 `specs.md`，避免多处维护。

## 编写规范

1. **数字必须有出处**：官方文档优先；媒体或社区数据标注“公开报道”并给链接。
2. **不写推测**：未公开的参数写“未公开”；路线图产品单独标注“规划”。
3. **代码必须对齐官方 API**：无法在目标环境编译验证的代码，标注“骨架”或“伪代码”，并说明省略了什么。
4. **术语一致**：首次出现标注英文；同一概念只用一个中文名（如“统一缓冲区 (UB)”）。
5. **新增词条**：同步更新本章 `index.rst` 与 `roadmap.md`，并跑 `make check`。

## 数据口径

| 标记 | 含义 |
|---|---|
| 官方 | 华为/CANN 文档或华为产品页，链接可直接点开 |
| 发布会 | 华为全联接大会公布，本文引用媒体转述，不是 datasheet |
| 公开报道 | 媒体/分析文章，非华为正式规格 |
| 社区整理 | 伙伴/社区参数表，无单一官方来源 |
| 未公开 | 厂商未披露，本文不填数字 |
| 规划 | 路线图产品，尚未规模出货 |

[芯片规格总表](source/npu-glossary/specs.md) 的每一行都带来源级别和链接；表末还有“来源审计”，列出哪些是官方、哪些是发布会/媒体、哪些是社区整理。

## 致谢

- [gpu-glossary-zh](https://github.com/miter6/gpu-glossary-zh)：结构与写作风格的参考（MIT）。
- 华为 CANN 文档、华为全联接大会公开材料：本词典的事实来源。

## 许可

MIT License，见 [LICENSE](LICENSE)。
