# 研究问题取舍与投稿风险

**裁决：pivot；只推进收窄问题的低成本证伪。** 暂用题目 *Learning What to Evict Before the Next Goal Is Known*。若实验确证空间结构在同字节下有独有收益，再把 Gaussian 写入题目。General 类型合理性的依据是流式部分可观测控制中的学习问题、监督与可检验机制。[ICML 2027 Contribution Types](https://icml.cc/Conferences/2027/ContributionTypes)

## 三个候选

| 候选 | 中心学习问题与所需证据 | 最危险的重合 | 判断 |
|---|---|---|---|
| A．固定预算下决策相关记忆 | 原 A 的任务条件读写已有直接工作。收窄为下一目标揭示前、库已饱和时，用多目标闭环回报差学习替换；要证明相同字节、控制器、监督量下胜过当前动作敏感度及跨目标 BC 代理 | GaussMemory、ActPrune、ReuseMem；非 Gaussian 对手 SVMemAgent、SPACE、D&R | **选收窄版 A**。可以先枚举可行写入检验有无可辨识的增益，失败成本最低。[GaussMemory](https://arxiv.org/html/2608.14986v1) · [ReuseMem](https://arxiv.org/html/2611.21115v2) · [SPACE](https://arxiv.org/html/2609.32592v1) |
| B．动作条件预测与校正 | 物体刚体姿态、场景外观/几何变形、可供性交互状态、特定行动后果不是同一预测目标；需分别验证误差能否预测后续成功/恢复 | GAF、ManiGaussian、PEGS 已覆盖动作驱动未来场或物理预测—视觉校正。单纯改写状态方程差异太小 | 作为对照及辅助；仅当错误反馈在特定接触变化下具有可分离效用才另立主线。[GAF §III](https://arxiv.org/html/2506.14135v5) · [ManiGaussian §3](https://arxiv.org/html/2403.08321v2) · [PEGS](https://proceedings.mlr.press/v270/abou-chakra25a.html) |
| C．跨任务共享表示 | 留出物体、关系、任务身份、布局、释义，量化同一记忆在多个任务上的控制损失；区分新任务与训练任务新姿态 | ReuseMem 已复用同一记录；3DS-VLA、π0.5 已有空间或开放环境泛化。更强预训练/额外深度可解释收益 | 保留为 A 的关键泛化试验。当前没有证据表明仅靠特征适配能构成更清楚的 ICML 主张。[ReuseMem](https://arxiv.org/html/2611.21115v2) · [3DS-VLA](https://proceedings.mlr.press/v305/li25g.html) · [π0.5](https://proceedings.mlr.press/v305/black25a.html) |

**最可信的候选主张**是：达到容量上限后，即使不知道下一条指令，仍可用同一前缀上多个可行目标的配对闭环损失学习哪些历史证据值得永久保留；这种信号的价值可以与只学下一动作或回答最终问题的代理相区分。尚未发现同时验证这一组条件的直接先例。判别证据必须来自 E2/E3/E5。**最弱主张**是把语言、Gaussian tokenizer 和 VLA 接在一起，或称首次按动作重要性剪枝。原题最接近 GaussMemory，收窄后在评测上最接近 ReuseMem，在删除监督上最接近 SPACE/ActPrune。[GaussVLA](https://arxiv.org/html/2608.24959v1) · [GaussMemory](https://arxiv.org/html/2608.14986v1) · [ReuseMem](https://arxiv.org/html/2611.21115v2) · [ActPrune](https://arxiv.org/html/2611.39215v1) · [SPACE](https://arxiv.org/html/2609.32592v1)

## 十个评审问题与对应试验

| 审稿人会质疑什么 | 可判别的回答或止损决定 |
|---|---|
| 1．问题是否已被解决 | 未知未来查询的固定容量写入已在 EMR/SVMemAgent 中出现；ReuseMem 已有多目标共享前缀和容量统计。只检验容量耗尽后持续流入**控制相关**证据、动作会改变后续世界的情形。[EMR](https://aclanthology.org/P19-1434/) · [SVMemAgent](https://arxiv.org/html/2609.18540v1) · [ReuseMem](https://arxiv.org/html/2611.21115v2) |
| 2．算法是否只是重命名已有剪枝 | 在同状态、同字节的写入操作间做成对干预，部署端仅用前缀预测其多步回报差。直接比较 ActPrune-style、行为克隆代理、QA/终局奖励及 SPACE-style 后缀预测损失。让所有学习方法共享监督调用预算。[ActPrune](https://arxiv.org/html/2611.39215v1) · [SPACE](https://arxiv.org/html/2609.32592v1) |
| 3．为什么用 Gaussian | 同一 writer、相同总字节分别配点、帧和 Gaussian，按视角改变/遮挡重现/无空间歧义分层。若点或帧同样强，保留方法结论、去掉 Gaussian 必需性。[3DS-VLA](https://proceedings.mlr.press/v305/li25g.html) · [GaussLite](https://arxiv.org/html/2606.30809v1) |
| 4．为什么任务条件有用 | 早期只提供当时已知任务和未来目标分布的训练经验；换令以后对同一记忆读出。比较目标盲 writer、当前目标 writer、揭示后的 reader，以及不合法的预知目标上界，分别计作用 |
| 5．为何需要动作历史/反馈 | 在同观察下交换合法历史/动作，去除执行残差或加入与事件频率匹配但无信息的反馈；按是否发生状态改变、执行失败分层。若额外真值解释收益则 H3 不成立。[CMA](https://arxiv.org/html/2609.27247v1) |
| 6．有无可解释的理论动机 | 价值压缩和控制 IB 给出参考。把差异明确限定在指定策略、目标分布和干预族内；先导枚举中的 0.75 上界不外推。除非可检验条件成立，不宣称最优压缩或 regret 定理。[价值定向压缩](https://papers.neurips.cc/paper_files/paper/2002/hash/14ea0d5b0cf49525d1866cb1e95ada5d-Abstract.html) · [控制 IB](https://roboticsconference.org/2020/program/papers/101.html) |
| 7．会不会记住任务模板或测试身份 | 目标在提交前缀后随机揭示，所有后缀在前缀级分组切 split；独立测试未见任务、布局及改写；加入图像足够和未来任务频率变化的负对照 |
| 8．Baseline/消融是否足够公平 | 预登记 E1–E7、全持久字节与临时显存两套账；相同 RGB-D、参数、控制器、训练步数、反事实/交互数；多 seed 配对。若只胜 FIFO、输多目标专家代理，则删除机制缺证 |
| 9．是否只是一台机器人的应用结果 | 用同一证伪问题跨两类任务/布局验证，再在不同 3D 表示或第二模拟器复核。若只有一种硬件有效且方法结论不泛化，重估 Application-driven 的定位。[ICML 官方类型](https://icml.cc/Conferences/2027/ContributionTypes) |
| 10．失败来自存不下、取不出还是操作不行 | 并列全历史/全观测教师、真实保存/强制读取、强制恢复被删条目、正确动作上界；检查恢复后能否闭环成功，以区分写入信息损失、检索失败、控制失败。[SSA §3.2](https://arxiv.org/html/2611.33625v1) · [CMA §III](https://arxiv.org/html/2609.27247v1) |

## 第 11 节的开发门槛

| 条件 | 本轮状态 | 最短补证 |
|---|---|---|
| 2027 官方要求 | 已核 CFP、日期、格式、类型及公开主题；OpenReview 未公开核到的细分控件另标 | 开站时核对控件和最新政策。[官方 CFP](https://icml.cc/Conferences/2027/CallForPapers) |
| 精读至少八个近邻、逐轴审计 | 达到；16 个方法在逐轴表对照，优先论文给出章节/表/代码或发布缺口 | 更新新版本、补公开代码后对照实现。[审计矩阵](03_novelty_audit.md) |
| 有证据支持的缺口、可描述学习算法 | 有范围限定的候选缺口、配对效用监督及独立反例；尚无实证优势 | 先导闭环 oracle 相对强代理须有可重复信号 |
| 可运行的 policy 和 Gaussian baseline | 已有两个独立原生入口及资产证据，**未获本环境的运行确认** | 同步获得 Linux GPU/RGB-D 小样本后，生成完整 rollout 与渲染/指标；记录 SHA 和 hash |
| 数据／动作／相机可对齐 | 官方字段支持，双相机回放、相机轴、复位及达成谓词均未实测 | 同前缀双后缀先检查可达性、重投影、恢复重放误差 |
| 等预算比较 | 有可操作协议，尚未拿到逐步字节账本/延时测量 | 用序列化极值、帧环、KV、索引、递归中间状态核算所有方法 |
| 时间与资源 | 本机约 8 GB 显存；GPU 配额、预算、实际吞吐未确认 | 先导计时后判断 2027-01-22 AoE 前是否足以做完整结果 |

**停止条件。** 若全历史教师也做不好、后缀不可达或干预不能隔离记忆损失，先修改评测。若闭环 oracle 与强短视基线结果无差，就停止该监督方案。若 oracle 有空间但学习器只能靠额外数据/参数获益，回到方法比较；若多种载体同样奏效则调整标题。正式开发与投稿都取决于门槛证据，当前无需预测录用概率。
