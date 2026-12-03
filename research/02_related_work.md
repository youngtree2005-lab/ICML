# 文献地图与检索边界

截至 2026-12-02，首轮 15 篇，扩展后 [文献矩阵](literature_matrix.csv) 收录 47 篇。前 15 行保留首轮顺序。原文定位、正式发表与预印本状态、作者实现、预算口径、作者讨论及本组推断分列。原文未给统一显存下限的地方不反推数字；矩阵里的 R 级候选表示源码材料可支持的核查范围。

## 检索与覆盖回执

检索范围以 2023-01 至本日为主，额外纳入决策充分性、点云对照与流式淘汰的早期原作。项目无本地论文库。按候选名称、完整标题、作者、arXiv 号检索 arXiv、OpenReview、PMLR、CVF、会议及作者网站；再检索 `Gaussian memory task-driven manipulation`、`action-sensitive Gaussian pruning`、`one memory multiple goals`、`query-agnostic online eviction`、`counterfactual eviction future utility`、`value-directed POMDP compression` 等同义机制。按 arXiv/DOI/正式题名去重；正式出版标题变化时保留版本映射。

- GaussianVLM / VistaVLA / GaussVLA / 3DS-VLA 四项均定位原文。VISTA 使用 Nagami 等的在线语义制图工作，名称相似的 VLA 偏好优化及驾驶世界模型不属于此条目。[VISTA 作者页](https://stanfordmsl.github.io/VISTA/) · [VistaVLA](https://arxiv.org/abs/2607.12356) · [GaussVLA 正式版](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_00121.html)
- GAF / ManiGaussian / Splat-MOVER / Physically Embodied GS / Object-Aware GS 五项均定位。GAF 以 v5 的改题和作者名单为准。Physically Embodied 的预印本副标题与 PMLR 终稿不同；它与 Splat-MOVER 同属 CoRL 2024，论文集刊于 2025。Object-Aware 是 workshop。[GAF 作者页](https://chaiying1.github.io/projects/GAF/) · [PEGS 正式版](https://proceedings.mlr.press/v270/abou-chakra25a.html) · [Splat-MOVER 正式版](https://proceedings.mlr.press/v270/shorinwa25a.html) · [Object-Aware 作者页](https://object-aware-gaussian.github.io/)
- GaussMemory / ActPrune / VISTA / WholeBodyMem 四项均定位。新增 ReuseMem 原文及附录正面否定了“同一次记录可供多个后来目标”这一候选创新。GaussMemory 正式发表信息有作者实验室记录。ActPrune 为 11 月 29 日预印本。[IROS 论文目录的作者记录](https://ishikawa-vision.org/papers/fusion_paper-e.html) · [ActPrune](https://arxiv.org/abs/2611.39215) · [ReuseMem](https://arxiv.org/html/2611.21115v2)
- 引用追踪有双向记录。GaussMemory §II-B 引回 ManiGaussian 和 GaussianVLM，ActPrune 的相关工作把 ManiGaussian 与 PEGS 连至后续闭环剪枝；GaussLite §II 引回 Clio 的任务信息瓶颈，ReuseMem §4 与 D&R 的实验沿 RoboMME 追至历史依赖评测。作者后续版本通过 arXiv 历史、正式论文集及 GitHub 固定版本核对。这是有证据的检索范围，未覆盖所有未公开投稿。[GaussMemory](https://arxiv.org/html/2608.14986v1) · [ActPrune](https://arxiv.org/html/2611.39215v1) · [GaussLite](https://arxiv.org/html/2606.30809v1) · [ReuseMem](https://arxiv.org/html/2611.21115v2)

## 五条文献线

作者后续工作也提供了一个边界。Clio 团队的 ASHiTA 已将高层语言任务拆成子任务，再按层级选择场景图细节。其初始输入仍是一项已给出的任务；将任务分解与空间记忆结合已有此前例。[Clio 官方仓的后续工作记录](https://github.com/MIT-SPARK/CLIO) · [ASHiTA，CVPR 2025 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Chang_ASHiTA_Automatic_Scene-grounded_HIerarchical_Task_Analysis_CVPR_2025_paper.pdf)

**A．三维语义与压缩。** 原始 3DGS 联合优化可渲染基元；LangSplat 蒸馏语言特征，Gaussian Grouping 蒸馏实例身份，LightGaussian 按渲染贡献剪枝并压缩属性。GaussianVLM 用提示读出少量 token，GaussLite 已经在同 Gaussian 数下向语言 ROI 集中资源。这一组定义了必须比较的几何、语义和读出策略。它们各自的画质、分割和问答指标无法回答闭环成功是否提高。[3DGS](https://arxiv.org/abs/2308.04079) · [LangSplat](https://openaccess.thecvf.com/content/CVPR2024/html/Qin_LangSplat_3D_Language_Gaussian_Splatting_CVPR_2024_paper.html) · [Gaussian Grouping](https://arxiv.org/abs/2312.00732) · [LightGaussian](https://arxiv.org/abs/2311.17245) · [GaussianVLM §III](https://arxiv.org/html/2507.00886v1) · [GaussLite §III](https://arxiv.org/html/2606.30809v1)

**B．操作与主动感知。** Splat-MOVER 的可编辑物体场跨抓取阶段保持；Object-Aware 用动态 RGB-D 修正对象；VISTA 让机器人走向最有信息的视点。控制动作、主动观察和存储写入是三个可分别干预的环节。若让一个方法多看一眼，收益至少有一部分可能来自传感输入。[Splat-MOVER 附录 F](https://arxiv.org/html/2405.04378v4) · [Object-Aware §II–III](https://openreview.net/pdf?id=gdRI43hDgo) · [VISTA 算法 1](https://arxiv.org/html/2507.01125v1)

**C．动态场与决策。** 4D-GS 随时间预测形变；ManiGaussian 用动作驱动未来渲染；GAF 从随时间运动的 Gaussian 同时建模场景和动作；PEGS 用真实观测修正物理预测。GaussMemory 直接学习持久记忆更新，ActPrune 则用动作敏感度实际删除基元。B 方案若只做“预测再校正”，已有机制足以解释大部分设计。[4D-GS](https://arxiv.org/abs/2310.08528) · [ManiGaussian](https://arxiv.org/html/2403.08321v2) · [GAF](https://arxiv.org/html/2506.14135v5) · [PEGS](https://proceedings.mlr.press/v270/abou-chakra25a.html) · [GaussMemory](https://arxiv.org/html/2608.14986v1) · [ActPrune](https://arxiv.org/html/2611.39215v1)

**D．策略、历史与恢复。** OpenVLA、Octo、π0/π0.5、SmolVLA、Diffusion Policy 提供行动头和训练范式。3DS-VLA 是非 Gaussian 空间强对照，GaussVLA 和 VistaVLA 表明添加 Gaussian tokenizer 并不足以构成独立贡献。MemoryVLA、D&R、WholeBodyMem 和 ReuseMem 分别研究工作记忆、学习选历史 token、早期消失线索、事后给目标。CMA 用交叉历史审计物理价值，适合校验“恢复被删条目后到底能不能做对”。[OpenVLA](https://arxiv.org/abs/2406.09246) · [Octo](https://roboticsproceedings.org/rss20/p090.html) · [openpi](https://github.com/Physical-Intelligence/openpi) · [SmolVLA](https://arxiv.org/abs/2506.01844) · [Diffusion Policy](https://arxiv.org/abs/2303.04137) · [3DS-VLA](https://proceedings.mlr.press/v305/li25g.html) · [MemoryVLA](https://arxiv.org/abs/2508.19236) · [D&R](https://arxiv.org/html/2610.00982v1) · [CMA](https://arxiv.org/html/2609.27247v1)

**E．决策充分性与流式写入。** PSR 用未来可观测测试表示状态。POMDP 的价值定向压缩、控制信息瓶颈、双模拟和价值等价分别讨论什么信息足以保留策略价值、如何抛弃干扰及如何限定可测试的策略类。这为使用多步效用提供动机，不能直接给出神经写入器的最优性保证。EMR、SVMemAgent 已能在问题未知时学习淘汰，SPACE 已用同一视频后缀比较不同删除的长时损失；若分叉由机器人的不同动作引起，各分支须重新生成未来观测。[PSR](https://papers.neurips.cc/paper_files/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf) · [价值定向压缩](https://papers.neurips.cc/paper_files/paper/2002/hash/14ea0d5b0cf49525d1866cb1e95ada5d-Abstract.html) · [控制 IB](https://roboticsconference.org/2020/program/papers/101.html) · [DBC](https://arxiv.org/abs/2006.10742) · [价值等价](https://arxiv.org/abs/2011.03506) · [EMR](https://aclanthology.org/P19-1434/) · [SVMemAgent](https://arxiv.org/html/2609.18540v1) · [SPACE](https://arxiv.org/html/2609.32592v1)

**待解的不确定性。** VistaVLA、GaussMemory 的公开实现未确认；D&R 原文指向项目页，主页源码的 Code 按钮标为待发布。预印本后续变更、仓库转公开和应用中数据分布变化，都可能改变结论。[VistaVLA](https://arxiv.org/abs/2607.12356) · [GaussMemory](https://arxiv.org/abs/2608.14986) · [D&R 作者网页源码](https://github.com/dnr-memory/dnr-memory.github.io/blob/main/index.html)
