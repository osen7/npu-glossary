# 贡献指南

感谢参与《昇腾 NPU 术语词典》。本项目是中文技术词典，最重要的两条底线是：**数字有出处**、**不把未公开的参数写成事实**。

## 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make check
```

`make check` 用 `-W --keep-going` 构建，任何 warning 都会失败。提交前必须通过。

## 新增词条

1. 在对应章节目录下新建 `.md`，文件名用小写英文短横线（如 `memory-management.md`）。
2. 标题用问句：`# 什么是 XXX？` 或 `# 如何 XXX？`。
3. 开头一句话定义，再展开 3–5 个 `##` 小节。
4. 首次出现术语时给英文与站内链接：`[统一缓冲区 (UB)](/npu-glossary/device-hardware/unified-buffer)`。
5. 结尾写 `## 相关链接`（3–5 条站内）和 `## 参考`（官方 URL）。
6. 更新本章 `index.rst`、必要时更新 `roadmap.md`、`glossary.rst` 和 `CHANGELOG.md`。
7. 跑 `make check`。

## 写作规范

### 数字

- 芯片参数优先引用华为/CANN 文档或华为产品页。
- 媒体、发布会转述、社区整理的数据，必须标注来源级别，并与 `source/npu-glossary/specs.md` 的口径一致。
- 未公开的参数写“未公开”，不写“预计”“推测”。

### 代码

- 只用真实的 Ascend C/CANN API，例如 `DataCopy`、`LoadData`、`Matmul`、`Fixpipe`、`PipeBarrier`。
- 无法在目标环境编译验证的代码，标“骨架”，并说明省略了 tiling、workspace、尾块还是错误处理。
- 不要写 `barrier(PIPE_*)`、`LoadL0A`、`StoreL0C`、`SparseMatMul` 这类不存在的接口。

### 术语

- 同一概念只用一个中文名，首次出现括注英文。
- 按昇腾自身的概念树组织，不与外部平台术语强行对照。
- 910B 与 950 的口径不同时，标明适用芯片与 CANN 版本。

## 数据口径

| 标记 | 含义 |
|---|---|
| 官方 | 华为/CANN 文档或华为产品页，链接可直接点开 |
| 发布会 | 华为全联接大会公布，引用媒体转述，不是 datasheet |
| 公开报道 | 媒体/分析文章，非华为正式规格 |
| 社区整理 | 伙伴/社区参数表，无单一官方来源 |
| 未公开 | 厂商未披露，本文不填数字 |

## Pull Request

- 一个 PR 只做一件事：新增词条、纠错或工程改动，不要混在一起。
- PR 描述里写清楚：改了哪几页、依据是什么、是否跑过 `make check`。
- 如果改了数字，附官方链接或说明来源级别。
- 如果改了代码，说明是否在目标环境编译/运行过；没有就标“骨架”。

## Commit message

用简短的祈使句，例如：

```text
docs: add memory management entry
docs: correct 910B L2 capacity
ci: add linkcheck job
```
