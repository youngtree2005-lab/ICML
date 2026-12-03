# 近邻逐项审计与选题修正

**决定：原 A 需要 pivot。** GaussMemory 直接覆盖有预算的任务驱动 Gaussian 写入、更新、剪枝与动作监督。把当前动作贡献作为剪枝准则又与 ActPrune 重叠。ReuseMem 进一步覆盖采集时未知下一指令、同一段记录服务多个目标、按动作损失检索，以及持久字节统计。[GaussMemory §III–IV](https://arxiv.org/html/2608.14986v1) · [ActPrune §3](https://arxiv.org/html/2611.39215v1) · [ReuseMem §3–4、附录 A.2/C.2](https://arxiv.org/html/2611.21115v2)

全部来源于 2026-12-02 查阅的作者原文、正式论文集或作者提供的仓库。下表是论文层证据；“未见”仅指所述方法或评估没有呈现该项。作者代码可得性另见 [代码审计](baseline_audit.csv)。十个问题分为两个横表，共用同一论文标识。“反馈”特指用已执行动作和观察到的结果更改记忆。

## 论文的机制与预算

| 工作 | 任务条件选 Gaussian | 按未来动作价值选择/压缩 | 跨步记忆 | 用历史动作/执行反馈更新 | 固定预算证据 |
|---|---|---|---|---|---|
| GaussianVLM | 语言条件全局读出、位置 ROI | 未见 | 预建静态场景 | 未见 | 40k 采样、128+4 读出；表 IV 变换 query 类型 |
| VISTA | 语言引导视点/路径 | 语义和几何探索增益 | 在线语义 Gaussian 图 | 新观测/位姿融图；未见操作结果监督 | 局部规划预算，未见等持久字节操作对照 |
| VistaVLA | 特征含语义；合并和 learned queries 未证由指令选择 | 动作 L1 训练策略，未见逐条价值 | 每控制步重新生成 | 未见持久写入 | 表 3c 单个真机任务扫读出数 |
| GaussVLA | GST 是学习的空间查询；语言进入后续 DA-CoT | 未来动作流辅助监督，未见条目价值标注 | 有限观测窗 | 未见持久 Gaussian 写入器 | 表 5 查询数/时延扫点 |
| GAF | 操作几何、gripper mask；无语言任务条件 | 运动预测、配准、动作去噪；未见按价值淘汰 | 预测动态场，下步重推 | 当前观测闭环；未见存储级反馈规则 | 未见 |
| ManiGaussian | 语言条件策略；未见任务淘汰 | 动作决定形变，未来画面监督 | 建模未来一帧，可重新推理 | 辅助形变用动作；未见持久库 | 未见等容量扫描 |
| Splat-MOVER | 查询定位目标 Gaussian | affordance/抓取排序 | 可编辑跨阶段场景 | 按末端变换移动目标；滑移缺校正 | 特征降维，未见等存储比较 |
| 3DS-VLA | 语言选物、生成点云关键点 | 下一动作监督；无 Gaussian 淘汰 | 有顺序关键点 | 到达切换下一约束 | 未见 |
| Physically Embodied GS | 未见任务筛选 | 物理模拟与像素残差 | 持久物理 Gaussian 状态 | 已有机器人运动和观测残差校正 | 未见策略记忆预算 |
| Object-Aware GS | CLIP 查询选择对象及其 splats | 几何抓取评分 | 物体/基元跨帧追踪 | 动态 RGB-D 更新；未见显式执行回报 | 未见 |
| GaussMemory | 已知任务/子任务条件注意力读写 | 行动损失训练写入及存续；未见跨未来任务的删除回报标签 | 是 | 完成 token、视觉匹配和更新门；未证显式历史动作序列与外部失败标记共同写入 | 32K 容量上限，64 个读出，图 8 做容量消融 |
| ActPrune | 语言条件冻结策略间接影响打分 | **已按动作敏感度剪枝**，一次 Jacobian 衡量当前输出；无多目标多步回报 | 上游场随回合更新 | 首次读世界模型时剪枝，每步 RGB-D 拟合保留集 | 每场景同数，机器人全保留，1–5% 非机器人容量曲线 |
| GaussLite | 任务 ROI 控制播种、梯度和尺度 | 重建目标 | 在线地图 | 观测和位姿更新 | 匹配 Gaussian 数，报 ROI PSNR |
| ReuseMem | 非 Gaussian；写入时未知后来目标、读出时有目标 | 多当前状态的 expert-action loss 排序证据，训练检索 | 一份可复用归档 | 按观测记录 occurrence；归档饱和后停止接纳，近期窗仍更新 | 2,048 条、24 历史槽，图 10 与附录 C.2 报字节 |
| WholeBodyMem | 已知任务引导事件选帧 | 动作和答案监督读出 | 视觉证据/对象缓存 | 追踪事件更新，未见失败回报淘汰 | 表 IV 比相同 539 视觉 token；完整模型另有对象 token |
| D&R | 非 Gaussian 递归选择 | 明确以动作条件互信息训练 top-K | 是，历史 token | end-to-end 动作监督；未见失败信号驱动重写 | 64 tokens 主结果、不同 K 对照 |

## 协议、目标与剩余差异

GaussMemory 的图 8 扫了容量，图 10 又给出了一个 Long-10 回合的逐步活跃基元数。作者明确指出该回合一直低于 32K 上限。因此，后续实验要公布**多少回合真的写满，以及写满后才出现了多少新证据**，仅调小配置中的容量值不足以回答持续替换问题。[GaussMemory §IV-C/D、图 8/10](https://arxiv.org/html/2608.14986v1)

“切换”列区分训练时轮换任务、执行已知子任务、已知目标下线索消失，以及**已写入后才揭示新目标**。“泛化”说明实际测试变化。末列为本项目推断。

| 工作与原文 | 切换 | 未见任务／场景证据 | 长时序／失败恢复 | 显式训练目标 | 与拟议工作的差异 |
|---|---|---|---|---|---|
| [GaussianVLM §III/IX、表 III–IV](https://arxiv.org/html/2507.00886v1) | 无回合中改令 | ScanNet++ 计数 OOD | 非控制 | 文本预测/位置对齐 | 静态读出 |
| [VISTA §III–VI、式 4](https://arxiv.org/html/2507.01125v1) | 目标预先给定 | 未知环境实机搜物，六场景重建 | 多次探索；无操作恢复率 | 在线图拟合、轨迹增益 | 主动选观测 |
| [VistaVLA §3、表 2–3](https://arxiv.org/html/2607.12356v2) | Pro-Swap 为布局变化 | LIBERO-Pro-Swap、相机/空间条件 | LIBERO-Long；未见恢复干预 | Gaussian 表征训练、动作 L1 | 每步重建；64 查询最佳的表格仅每点 10 次 |
| [GaussVLA §3.3–3.6、表 4–5](https://arxiv.org/html/2608.24959v1) | CALVIN 顺序指令 | PRO 和 CALVIN ABCD→D 子集；后者训练含 D | 五指令链；无专设恢复 | 流匹配、未来动作流、深度一致性 | 历史持久写入缺证；表 4 与正文参数口径不一致 |
| [GAF §III–V](https://arxiv.org/html/2506.14135v5) | 未见换令 | 9 个 RLBench 任务的未见物体位姿 | 输出多步动作；无专设恢复 | 未来视觉+动作修正 | 与 B 强重叠；语言属未来方向 |
| [ManiGaussian §3–5、表 1–2](https://arxiv.org/html/2403.08321v2) | 多任务训练 | 10 个已训练任务中的变化 | 长任务子组；无失败恢复试验 | BC 与未来场景/语义 | 动态预测已覆盖 |
| [Splat-MOVER §3–6、附录 F](https://arxiv.org/html/2405.04378v4) | 多阶段计划 | 实物及开放词表演示；缺任务留出协议 | 四种多阶段实机操作；滑移例外 | 视觉/语义/可供性，规划抓取 | 动作后的可编辑场已覆盖 |
| [3DS-VLA §3、6、表 1–4](https://proceedings.mlr.press/v305/li25g.html) | 已知关键点序列 | 未见物体实例、视角等，单独区分任务身份 | 有双臂及失败分析；无恢复率协议 | 下一动作 | 3D 点云也是强对照 |
| [Physically Embodied GS §3–4、附录 D](https://proceedings.mlr.press/v270/abou-chakra25a.html) | 未见 | 合成及真实场景、留出视角 | 连续跟踪、可纠错；未见策略恢复 | 物理约束、光度校正 | 已覆盖动作后物理/观测纠偏 |
| [Object-Aware GS §II–III](https://openreview.net/pdf?id=gdRI43hDgo) | 未见 | 新角度、零样本目标演示 | 堆叠/卸载；无受控恢复 | 目标级位姿与光度拟合、策略模仿 | 无未来目标下的保留价值 |
| [GaussMemory §III–IV、表 I–III、图 8](https://arxiv.org/html/2608.14986v1) | 指令内子阶段完成 | LIBERO、VLABench 两条 track；未证 held-out task ID | 长任务/分阶段；未见受控意外恢复试验 | 扩散动作、完成 BCE、时序/位置辅助 | 缺共前缀未知未来目标的干预式驱逐比较 |
| [ActPrune §3–4，表 1/5/6](https://arxiv.org/html/2611.39215v1) | 未见 | PhysMani-Bench 16 个任务速度组合；一个策略 | 动态闭环；无换令恢复 | 不训练新打分器 | 单次当前敏感度与后续持续替换可区分 |
| [GaussLite §III–V、表 III](https://arxiv.org/html/2606.30809v1) | 自然语言任务给定 | Replica 及校园实景 | 在线制图；无策略恢复 | ROI 重建保真度 | 同 Gaussian 数证据已存在 |
| [ReuseMem §3–4、附录 A/C](https://arxiv.org/html/2611.21115v2) | **已测同历史多后来请求**；有复位与连续两种 | 专造仿真四任务及实机；不推及任意未见请求 | 跨请求 sequence success；非标准失败注入 | 专家动作损失选择检索证据 | 达上限后停写；要比的是持续学习式替换 |
| [WholeBodyMem §III–VI、表 IV](https://arxiv.org/html/2610.31166v2) | 早期线索未知答案，任务本身可见 | 不同种子、单任务训练 | 消失线索操作；无换令恢复 | 流匹配、答案 CE | 读出公平不等于全缓存公平 |
| [D&R §3–5、图 6](https://arxiv.org/html/2610.00982v1) | 未见按未知后续请求成对分叉 | RoboMME 16 任务及真机迁移证据 | 长时序记忆；未见统一失败注入 | 动作似然代理控制效用 | 须与非 Gaussian 的 learned eviction 正面对比 |

## 非 Gaussian 反例与裁决

| 初始主张 | 判定 | 改写后的研究边界 |
|---|---|---|
| 任务条件空间读出、语义等预算分配 | **已被明确提出** | GaussianVLM、GaussLite；前者做问答，后者做建图 |
| 任务驱动 Gaussian 跨时读写及动作相关剪枝 | **已被明确提出** | GaussMemory 直接对原 A，ActPrune 给出逐基元打分 |
| 先积累历史再为未知后续目标作决策 | **已被明确提出** | ReuseMem 有共同记录和请求分叉，Memo 有下一个才揭示的目标。[Memo §3–4、附录 A.6](https://arxiv.org/html/2510.19732v1) |
| 未知未来查询、硬容量在线淘汰 | **已被明确提出** | EMR 在流式 QA 学删除；SVMemAgent 在固定 K 帧下学替换，以最终问答监督。[EMR §3](https://aclanthology.org/P19-1434.pdf) · [SVMemAgent §3.1/3.3](https://arxiv.org/html/2609.18540v1) |
| 用删除后的长期结果或恢复被删条目分配信用 | **已被明确提出** | SPACE 在同一后续视频上对删除选择续推 32 步，SSA 在训练失败时强制保留条目观察是否恢复。[SPACE §3.1–3.2](https://arxiv.org/html/2609.32592v1) · [SSA §3.2](https://arxiv.org/html/2611.33625v1) |
| 用反事实试验或 rate–distortion 解释“决策记忆” | **有相似思想但机制不同** | CMA 在同一当前观测交叉过去历史，一动作块评价；DeMem 允许在回答时看到查询，另有在线与 regret 理论。[CMA §III](https://arxiv.org/html/2609.27247v1) · [DeMem §3.1、式 3](https://arxiv.org/html/2605.10870v1) |
| 共同前缀、任务改变的评估本身 | **已被明确提出** | ReuseMem 和 CALVIN-MAX 均需参照，后者含任务执行中改变条件。[CALVIN-MAX 附录 J.2](https://arxiv.org/html/2611.31868v1) |
| 在未来目标揭示前，对已耗尽持久字节的流式状态继续写入，用多个可行目标各自的**闭环多步回报差**训练替换 | **尚未找到直接先例**，限本次语料 | 强反驳是将 ReuseMem 的设置、SVMemAgent 的写入预算和 SPACE 的删除反事实组合起来。实验必须检验长时回报监督带来什么，以及几何载体是否必要 |
| 这种选择能在机器人上改善跨任务成功且优于点/帧 | **证据不足，需继续查证** | 这是待验证结果。先在能枚举保留集的任务测 oracle 与强基线间距 |

独立审阅使用同模型家族的 GPT-6-Astra，要求审阅者优先寻找推翻当前切入点的跨领域先例。审阅补入 EMR、SVMemAgent、SPACE、SSA、DeMem 和 CMA。上表的判定来自逐篇核查。另复核了 SPACE 的 Assembly101 训练入口、Memo 的 T 迷宫示例和 SSA 的实验入口。这些代码分别支持定位视频、具身记忆和序列预测的实验边界；机器人闭环干预的证据仍须单独取得。[SPACE 训练源码](https://github.com/GilliaN-HJ/SPACE/blob/main/scripts/train_assembly101.py) · [Memo 示例](https://github.com/Memory-icrl/memo/blob/main/examples/08_tmaze.py) · [SSA 实验入口](https://github.com/Ege-Cakar/State-Space-Attention/blob/main/experiments/run_config.py)
