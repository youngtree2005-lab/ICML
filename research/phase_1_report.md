# 第一阶段报告 · 首次启动快照

**2026-12-02。决定：调整问题，继续低成本论证。** 原题同时面临 GaussMemory 的任务驱动持久 Gaussian 读写、ActPrune 的动作敏感度等数量剪枝，以及 ReuseMem 的一次记录支持多个后来请求。提出“加任务提示、动作损失、在线地图”已不足以支持主贡献。[GaussMemory §III](https://arxiv.org/html/2608.14986v1) · [ActPrune §3](https://arxiv.org/html/2611.39215v1) · [ReuseMem §3 及附录 A.2](https://arxiv.org/html/2611.21115v2)

## 第 12 节逐项结果

1. 项目根目录起初为空，无既有源码、论文库或 AGENTS.md。已从用户给出的下载目录复制完整简报，两份 SHA-256 均为 `E5BF81F562985CEEB262A8AD975E4B344EF718DFF9A0A1758DA770D26DDBCCEF`。Goal 已建立。可用 PowerShell、Python、git、rg、Web 和 GitHub 只读访问；本机 GPU 为 RTX 4060 Laptop 8188 MiB，E 盘检查时约 93.3 GiB 可用。未下载模型/数据或训练。
2. 核实 2027 官方 CFP、日期、七种 Contribution Types 及十个公开主题。摘要 2027-01-14、全文与附件 01-22，均为 23:59 AoE。建议 General；若产出转为评测，再考虑 Datasets, Evaluations, and Benchmarks。[正式规则核查](01_icml_requirements.md) · [CFP](https://icml.cc/Conferences/2027/CallForPapers)
3. 首轮冻结 15 篇。七篇用户优先论文，加 GaussMemory、ActPrune、ReuseMem、GaussLite、Memory before Goal、3DS-VLA、Physically Embodied Gaussian Splatting、Divide-and-Remember。书目信息、原文、实验位置、代码可得性和推断分栏记录于文献矩阵，后续扩展条目排在这些记录之后。[文献矩阵](literature_matrix.csv)
4. 已建立 `research/`、文献矩阵及证据来源。七篇首轮结论如下。标作未见的机制限于核查版本，代码未公开的工作依然构成论文先例。

| 优先工作 | 经原文核实的覆盖 | 代码证据／仍缺的比较 |
|---|---|---|
| GaussianVLM | 任务查询聚合静态语义 splats，128 个全局 token，可加位置查询；跨域证据为问答 | 有读出与推理源码，权重适配待验。[§III、表 III–IV](https://arxiv.org/html/2507.00886v1) · [官方源码](https://github.com/insait-institute/GaussianVLM) |
| VISTA | 按语言与覆盖信息选择视点，在线更新语义图 | ROS 规划器执行信息增益评分，缺操作策略的等预算对照。[§III–V](https://arxiv.org/html/2507.01125v1) · [规划器](https://github.com/StanfordMSL/VISTA-Plan/blob/3a87472cb56288941a83b06c67c9d28380f4e768/src/vista_plan/scripts/planner.py) |
| VistaVLA | 每控制步重建 Gaussian，查询数量消融，测试布局变化 | 原文未核实作者实现。查询实验只在单项真机任务，每个点 10 次。[§3.2、表 3c](https://arxiv.org/html/2607.12356v2) |
| GaussVLA | 空间查询、未来动作流监督、查询数与时延消融 | 作者仓是项目网页；CALVIN 逐指令链不能证明换目标后复用旧图。[§3.3–3.6、表 5](https://arxiv.org/html/2608.24959v1) · [源码树](https://github.com/GaussVLA/GaussVLA) |
| GAF | 每基元运动、动作初始化与修正、未来画面监督 | 有训练实现，仓库的集成评估未就绪。[§III、§V](https://arxiv.org/html/2506.14135v5) · [仓库](https://github.com/ChaiYing1/GAF) |
| ManiGaussian | 动作条件 Gaussian 形变，以未来场景重建辅助模仿 | 有 RLBench 训练/评估脚本；核查时官方权重链接显示失效。[§3.3–4、表 1–2](https://arxiv.org/html/2403.08321v2) · [仓库](https://github.com/GuanxingLu/ManiGaussian) |
| Splat-MOVER | 按语言取出目标 Gaussian，按执行器位姿更新场景，实机多阶段 | 已实现抓取排序与场景编辑，附录明确意外滑移是限制。[§4–6、附录 F](https://arxiv.org/html/2405.04378v4) · [仓库](https://github.com/StanfordMSL/Splat-MOVER) |

## 优先调查的三个缺口

1. **容量饱和后如何继续写入。** ReuseMem 已有 2,048 条上限、字节核算、未知后来请求和同一历史的分叉实验；满后停止归档，近期窗继续。要比较同样字节下 stop-admission、FIFO、可学习替换和不可恢复淘汰，分别测早到、晚到证据。[ReuseMem 附录 A.2/C.2](https://arxiv.org/html/2611.21115v2)
2. **哪些写入值得用多步闭环回报训练。** 比较同一已满前缀、相同保留字节和多个可行未来目标下，保留与删除同一证据的回报差。ActPrune 的当前动作导数、D&R 的专家动作监督均是实质对照。此差异目前仅是候选假设。[ActPrune §3](https://arxiv.org/html/2611.39215v1) · [D&R §3–5](https://arxiv.org/html/2610.00982v1)
3. **三维空间载体何时值得付出字节成本。** 同一信息、同一动作头、同总字节，对点、帧 token 与 Gaussian 做遮挡/无几何歧义的交互对照。Gaussian 特有的受益条件待实验，若点或帧同样好，可以保留学习问题并移除 Gaussian 中心论点。[GaussLite §III–IV](https://arxiv.org/html/2606.30809v1) · [WholeBodyMem 表 IV](https://arxiv.org/html/2610.31166v2)

**首轮状态。** 六项启动任务已完成。接下来逐项固定仓库、核查入口及数据协议，对上述缺口追查非 Gaussian 先例，最后用预算、可识别性与可执行性取舍 A/B/C。权重可得性、可运行基线、规模估算及算法效果仍是开放项。本文件保存首轮判断，后续裁决见 [总报告](00_executive_summary.md)。
