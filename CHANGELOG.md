# 变更记录

## 2026-12-09：QA 修正

- 修正 AIC/AIV 图的方向箭头（L1→Cube、UB→Vector、L2→AIC/AIV）与 950 图的 Cube→L0C 路由、Fixpipe 标注位置。
- 修正 `tensor-views` 的 `ReinterpretCast` 为成员函数用法，并注明 `GetValue/SetValue` 只在 UB 位置可用。
- 规格表型号改用短名（310/910B1/950PR…），来源标签收紧；CSS 略缩表格字号与内边距。
- 分形格式的导航名改为 Zz/Zn/Nz。

## 2026-12-09：补 4 张架构图

- 新增：910A 耦合 vs 910B AIC/AIV、950PR/950DT 内存与 Fixpipe、CANN 软件栈、HCCL 多机拓扑。
- 分别嵌入 AIC/AIV、950、CANN、HCCL 页面；项目 SVG 从 4 张到 8 张。

## 2026-12-09：补 26 篇官方参考

- 26 篇原先只有站内链接的页面补 `## 参考`，覆盖存储、架构、SoC、软件、性能。
- 现在 75 个内容页全部至少有一条外部链接；参考优先用华为/CANN 文档，没有更细官方页的用文档总入口。
- 站内链接 4809 处、0 断链。

## 2026-12-09：完成 roadmap 最后 2 篇

- 新增：CANN 版本矩阵、张量视图。内容页从 73 到 75，四章为 26/15/15/19。
- `roadmap` 改为“本阶段完成 + 后续维护”，不再留待写词条。
- 补全索引、README 计数与术语表。

## 2026-12-09：补 4 篇深水区与工程配套

- 新增：低精度数据格式、950 算子迁移、多机多卡排障、性能分析案例。内容页从 69 到 73，四章为 26/14/14/19。
- 新增 `CONTRIBUTING.md`、Issue/PR 模板、自定义 404、CI linkcheck（非阻断）。
- 版权改为 `2026, aosun`。
- `specs.md` 的 950DT 口径、`README` 的在线地址与计数同步。

## 2026-12-08：完成 roadmap 10 篇

- 新增：算子调度；HiBL/HiZQ；访存优化、数据局部性、流水线优化、多 Core 并行、自动调优、任务调度、稀疏化、混合精度训练。内容页从 59 篇到 69 篇，四章为 25/13/13/18。
- 本轮按 3 个审稿 agent 的 97 条意见回改：统一 `InitBuffer` num/`TQue` depth 口径、Fixpipe 910B/950 目的地、尾核与尾块区分、SyncAll 软硬同步、AOE 搜索空间、稀疏化无公开 2:4 指令、混合精度 master weights/loss scaling。
- `roadmap` 改为“本阶段完成 + 可选增补”，不再用占位导航。
- 严格构建 0 warning，站内 4314 处链接 0 断链，术语表 66 条。

## 2026-12-08：补主机章 5 篇

- 新增：算子库、编译器、量化工具、调试工具、MindSpore。内容页从 54 篇到 59 篇，主机章从 8 篇到 13 篇。
- 把“模型编译（ATC）”和“算子编译（bisheng/ccec）”拆开讲；补 AMCT/Golden Stick 的量化链路、分层调试工具、MindSpore 的 Graph/PyNative 与 HCCL。
- 更新主机章索引、roadmap、README 与术语表。

## 2026-12-08：补 9 篇词条与 950DT 口径

- 新增：内存管理、张量、算子融合；SIMD/SIMT、UnifiedBus、DVPP；AI Core 利用率、带宽利用率、量化。内容页从 45 篇到 54 篇。
- 补 950DT 官方产品文档口径：单颗 FP8 919 TFLOPS（另一档 804）、FP16/BF16 486/425、HF32 243/212；发布会 1 PFLOPS 标为近似上限。
- 补 950DT 整机 8 卡 Fullmesh 784 GB/s，与芯片级 2 TB/s 区分。
- 更新四章索引、roadmap、README 与术语表。

## 2026-12-08：规格表来源审计

- `specs.md` 的 310/910、950/960/970/980、910A/910B 存储三张表都加“来源”列，逐行标注官方 / 发布会 / 公开报道 / 社区整理 / 未公开，并给出链接。
- 新增“来源审计”一节：官方可核对的项、发布会/媒体转述项、社区整理项、未公开项分开列。
- 明确 310 的 2 核、310P 的 8 核来自社区/架构介绍，不是华为产品页；310P 产品页的“8 core”是 CPU 核，不是 AI Core。910B 各 SKU 算力与 L2 标为社区整理；950/960/970/980 标为发布会/媒体转述。

## 2026-12-08：扩写 24 篇并统一体例

- 新增 24 篇词条：AIC/AIV、Fixpipe、存储层次、分形格式、NPU SoC、HCCS；算子、Kernel、Tiling、流水线、双缓冲、数据搬运、同步；Runtime、Driver、ATC、msprof、PyTorch NPU；算术强度、带宽受限、算力受限、延迟隐藏、访存连续性、性能瓶颈。
- 内容页从 21 篇扩到 45 篇，四章比例从 15/2/3/1 调整为 21/9/8/7。
- 新增 4 张 SVG：AI Core 数据通路、NPU 存储层次、三段流水与双缓冲、Roofline 示意。
- 按上游体例统一问句标题、正文互链和“下一跳 + 官方链接”的收尾；readme 增加 ASCII 标识与阅读路径。
- 关键纠错：`TQue` 的 depth 不是双缓冲开关（由 `InitBuffer` 的 num 控制）；`block_dim` 按纯 Vector / 纯 Cube / 融合三类分别配置；910B 的 Fixpipe 是 L0C→GM/L1，L0C→UB 仅 950 起；310 的 L2 为 8 MB；HCCS 补全称与 392/784 GB/s 整机口径；分形格式改为 Zz/Zn/Nz 并修正维度顺序。
- `make check` 严格构建 0 warning；站内链接 2683 处、0 断链；术语表 45 条。

## 2026-12-08：事实纠错与 950 系列

这一版按“每个数字有出处、未公开不编造”的标准重写，主要变更：

### 纠错

- **MTE**：删除“Matrix Multiply Engine / MTE1-3 三代矩阵引擎”的错误定义，改为 Memory Transfer Engine，MTE1/2/3 是三条并行搬运通路；删除 `PIPE_MTE2` 等矩阵乘同步的错误示例。
- **UB / L1**：明确两者是独立存储；910B 为 UB 192 KB、L1 512 KB、L0C 128 KB，删除“UB = L1、910B UB 512 KB”的错误。
- **910B 规格**：改为 20–24 个 AIC、280–414 TFLOPS FP16、L2 192 MB；删除“32 核 / 512 TFLOPS / 64 MB L2”。
- **310/310P**：区分 310（2 核，8–11 TFLOPS，8 GB LPDDR4X）与 310P（8 核，70 TFLOPS / 140 TOPS，24 GB LPDDR4X）；删除“310 单核 32 TFLOPS”“310 用 DDR4”。
- **910C**：标注为双 die、公开报道口径，不再写成确定参数。
- **API**：删除 `barrier(PIPE_*)`、`LoadL0A`、`StoreL0C`、`SparseMatMul`、`aclrtGetMTEVersion`、`--mte-version` 等不存在的接口，改用 `DataCopy`、`LoadData`、`Matmul`、`Fixpipe`、`PipeBarrier`、`SetFlag/WaitFlag`。
- **虚构数据**：删除没有测试环境的“ResNet-50 实测性能”表和“MTE4 推测”。
- **2:4 稀疏**：删除把外部平台概念安到昇腾 MTE 上的内容。

### 新增

- **芯片规格总表**：310/310P/910A/910B1-B4/910C/950PR/950DT/960DT/960PR/970/980 的算力、内存、带宽、互联与出处。
- **Ascend 950 系列**：950PR/950DT 的定位、规格、SIMD/SIMT、FP8/FP4、自研 HBM、超节点与时间线。
- **术语表**：核心术语的一句话定义，并进入 Sphinx 索引。
- **roadmap**：把未写的 40 多个词条从导航移到规划页，避免 404。
- **HCCL / AscendCL / CANN / Roofline**：四篇主机侧与性能基础词条。

### 工程

- 增加 `LICENSE`（MIT）、`.gitignore`、`.readthedocs.yaml`、GitHub Actions。
- `requirements.txt` 钉死 `sphinx==7.4.7`，避免 myst-parser 与 Sphinx 版本漂移。
- `make check` 用 `-W --keep-going` 严格构建；当前 0 warning。
- 删除 `build/` 与 vendored 的外部参考副本；参考资料不再随仓库分发。
- 修正 `custom.css` 的 `max-width: 60%`，宽表格允许换行。
