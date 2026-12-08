# 昇腾 NPU 术语词典

面向华为昇腾（Ascend）NPU 的中文术语词典，覆盖芯片架构、片上存储、软件栈与性能优化。文档使用 Sphinx + MyST 构建，可本地预览，也可部署到 Read the Docs。

> **版本口径：2026-12。** 内容以华为官方文档、CANN 文档和华为全联接大会公开信息为准。厂商未公开的参数一律写“未公开”，不做推测；媒体/社区数据标注“公开报道”。

## 收录范围

- **设备硬件**：达芬奇架构、AI Core / AI CPU、Cube / Vector / Scalar、MTE、L0 / L1 / L2 / UB、BIU、HBM，以及 310 → 910 → 910B/910C → 950 → 960 → 970 的代际演进。
- **设备软件**：Ascend C、TBE、算子开发与内存管理。
- **主机软件**：CANN、AscendCL、HCCL。
- **性能**：Roofline 模型与算术强度。
- **规格总表**：[芯片规格总表](source/npu-glossary/specs.md)，集中维护 310/310P/910A/910B/910C/950PR/950DT/960/970/980 的关键参数和出处。

host-software 与 perf 仍在补充，完整规划见 [roadmap](source/npu-glossary/roadmap.md)。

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

## 编写规范

1. **数字必须有出处**：官方文档优先；媒体或社区数据标注“公开报道”并给链接。
2. **不写推测**：未公开的参数写“未公开”；路线图产品单独标注“规划”。
3. **代码必须对齐官方 API**：无法在目标环境编译验证的代码，标注“骨架”或“伪代码”，并说明省略了什么。
4. **术语一致**：首次出现标注英文；同一概念只用一个中文名（如“统一缓冲区 (UB)”）。
5. **新增词条**：同步更新本章 `index.rst` 与 `roadmap.md`，并跑 `make check`。

## 数据口径

| 标记 | 含义 |
|---|---|
| 官方 | 华为/CANN 官方文档中的明确参数 |
| 公开报道 | 华为全联接大会及主流媒体报道，附日期与链接 |
| 未公开 | 厂商未披露，本文不填数字 |
| 规划 | 路线图产品，尚未规模出货 |

## 致谢

- [gpu-glossary-zh](https://github.com/miter6/gpu-glossary-zh)：结构与写作风格的参考（MIT）。
- 华为 CANN 文档、华为全联接大会公开材料：本词典的事实来源。

## 许可

MIT License，见 [LICENSE](LICENSE)。
