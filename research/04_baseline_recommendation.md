# Baseline 代码审计与最小对照

**最低配置用共同的语言条件动作头，比较 Gaussian、点和帧三种记忆载体，并在同一载体内更换写入规则。** 原生锚点推荐 LIBERO BC-Transformer 和原始 3DGS；OpenVLA 的 LIBERO 成品作为独立策略核验。GaussMemory、ActPrune、ReuseMem 属于必答的竞争工作，部分核心实现未公开，实验应同时标出论文证据和独立实现的规则。[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [原始 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) · [OpenVLA 评估入口](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/experiments/robot/libero/run_libero_eval.py)

## 代码、论文与机器上的可复现性

[逐项 CSV](baseline_audit.csv) 覆盖 30 个方法或配置，其中 26 行有完整 commit SHA，π0 和 π0.5 共用一个仓库。另四行在作者论文、项目及题名检索后仍未核实实现，因而无法给出 SHA。审计在 2026-12-02 读取 GitHub 仓库目录、依赖与选定脚本源码，核对委托检查的子模块、tag/release、公开 issue 及关键资产入口。最新时间优先用 GitHub committer；只能取 patch 作者时间时已单列其口径。issue 是报告者的观察，本轮没有把它们认作已复现故障。

沿用简报的 R0–R4。R0 为论文/项目网页或主流程尚未发布。R1 要有能推理的 checkpoint，R2 还需可得数据和评估，R3 还需基本完整的训练/评估，R4 要实际按论文条件复现。CSV 的“候选”是材料能支撑的静态等级，未运行的行不能当作已通过 R1/R2。缺论文主流程但已有部分组件的库单列组件可用性。当前系统为 Windows，默认 Python 3.13.5，无 torch、MuJoCo、robosuite、RLBench 或 Gaussian rasterizer；本轮没有升级或安装环境。

| 角色 | 实际检查到什么 | 对实验的后果 |
|---|---|---|
| 原生几何 | train.py 有 Gaussian 优化，render.py 与 metrics.py 有独立评估；原作 README 提醒 bugfix 后指标会与发布时不同 | 先验证给定相机/场景能渲染与计分。原生新视图主表仅校准几何。[源码](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) |
| 原生策略 | LIBERO BC 训练/评估按任务、策略、run 和 epoch 读取权重。默认是双 RGB 加本体，序列长10；深度列表为空 | 共同策略固定本体/语言、两视角，按视觉输入标注各臂。真正只看 RGB 像素的模型须额外去本体，单报。[默认数据配置](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/data/default.yaml) · [独立评估源码](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/evaluate.py) |
| 有权重的策略核验 | OpenVLA 有四套 LIBERO 权重和 rollout 入口；90% 中心裁切影响其官方协议 | 此项做已知策略的通路核验。若要验证主结论可迁移，需让同一冻结骨干公平接收每种表示后重新比较。[作者说明](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9) · [发布权重](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial/tree/main) |
| 语义/任务条件表示 | LangSplat 可从预训练 RGB 场加载 checkpoint，再训练特征场与评估。GaussianVLM 实现 GS 读出和 ROI 池化；作者 HF 有 76.5 MB 文件，inference.py 期待配置权重，issue #1 仍询问完整权重 | LangSplat 原生任务做语义核验；将冻结语义相关度当写入评分时应称“语义对照”。GaussianVLM 仅做 QA 原生或其读出机制适配，公开资产是否覆盖主表待验证。[LangSplat](https://github.com/minghanqin/LangSplat/tree/d70edb86df0fcbda19dc0d9739a3e5140a5e65fc) · [GaussianVLM](https://github.com/insait-institute/GaussianVLM/tree/052848fb17e3aec2129accd035be912f44053a10) · [权重目录](https://huggingface.co/amhalacheva/GaussianVLM/tree/main) · [issue #1](https://github.com/insait-institute/GaussianVLM/issues/1) |
| Gaussian 动态模型 | ManiGaussian 的 train/eval 脚本存在，官方预训练链接失效；GAF 有两级训练，官方 README 仍待集成评估，refiner 环境文件实际在 refine/environment.yml；PEGS 的开源重实现限刚体 | 优先把 ManiGaussian 作为 **RLBench 扩展**；若动作标注/辅助相机不同，用单独原生表。GAF、PEGS 用于辨清已覆盖的机制。[ManiGaussian](https://github.com/GuanxingLu/ManiGaussian/tree/7f8f67dc6940f7ba9acf0018bd1f00e3740a70fa) · [失效链接](https://cloud.tsinghua.edu.cn/d/b09de0a8d23f41b9b4ee/) · [GAF](https://github.com/ChaiYing1/GAF/tree/a436579c5f98e858ccc848ef48a287aefe91ba1a) · [PEGS](https://github.com/rai-opensource/embodied_gaussians/tree/c97ec671f97af25985e0af8844c0aac8d8119b97) |
| 公开组件和闭环边界 | VISTA 需使用主仓固定的 Map/Plan/Semantic-SplatBridge 子模块，ROS bag 回放为地图/规划入口；Splat-MOVER 的场景编辑与抓取排序代码存在，实机成功表需 Kinova | 不把 bag 回放、生成抓取姿态、场景图像或问答分数当操作成功。[VISTA 规划器](https://github.com/StanfordMSL/VISTA-Plan/blob/3a87472cb56288941a83b06c67c9d28380f4e768/src/vista_plan/scripts/planner.py) · [Splat-MOVER 排序源码](https://github.com/StanfordMSL/Splat-MOVER/blob/1bb64bce040cfa0711c347b076398dbbb2559e2b/utils/grasp_utils.py) |
| 高风险近邻 | GaussVLA 与 ReuseMem 的公开仓主要是项目页，ActPrune 同题仓只有 README，D&R 原文称代码可得但所链接主页源码标待发布。GaussMemory、VistaVLA 仍未核实官方实现 | 明确标“按论文移植的规则”，记录是否保留原文的机器人 Gaussian 豁免、近期窗、停写条件。不能给代理贴作者复现标签。[GaussVLA](https://github.com/GaussVLA/GaussVLA/tree/a53f11f9f46b00503b75b21d30994a7b1e39da5e) · [ReuseMem](https://github.com/yoondol/reusemem/tree/2b27dbdb532cd221c17d0e57480b9cd374073911) · [ActPrune](https://github.com/skill-diver/ActPrune/tree/0c97e11b466c399e1ff59929410135b2caa5a393) · [D&R 网页源码](https://github.com/dnr-memory/dnr-memory.github.io/blob/8c0bf1275dec0853c8a240f68b0468833ffcdb95/index.html) |

## 主表与机制对照

**同一动作头的视觉行**为 RGB、RGB-D、点云、静态 3DGS、语义 Gaussian、按提示读出的 Gaussian、动作条件动态 Gaussian、拟议写入器。除前两行刻意研究深度的增量外，其余行共享 RGB-D、位姿、本体、指令、训练数据和部署视角。另在相同 RGB-D 输入上运行帧 token 历史，作为空间载体的反例。点云用相同点数与相同字节两种报告；可用 PointNet++/Point-BERT 编码，但必须对预训练、参数和历史读出做匹配。[PointNet++](https://github.com/charlesq34/pointnet2) · [Point-BERT](https://github.com/Julie-tang00/Point-BERT)

**同一载体的写入行**至少含满后停归档（带同样的近期窗）、FIFO/均匀 reservoir、当前动作敏感度、跨目标专家动作损失、拟议的多目标闭环回报差。扩展到 GaussMemory 风格的任务条件读写和 D&R 风格的非 Gaussian top-K，并对恢复后是否能完成任务做诊断。强监督方案使用相等模拟器调用数和相同标注，以隔离标签预算。[ReuseMem](https://arxiv.org/html/2611.21115v2) · [ActPrune](https://arxiv.org/html/2611.39215v1) · [GaussMemory](https://arxiv.org/html/2608.14986v1) · [D&R](https://arxiv.org/html/2610.00982v1)

**原生数字与本项目数字分表。** 3DS-VLA 默认配置只列 5 项×8 episode，正式论文是 21 项单臂任务、每项 25 次；π0/π0.5 公布基础/微调权重和训练代码，完整预训练数据不能逐条重现。不得引用这些原生成功率给新协议排名。资源紧张时只保留共同策略和表示/写入协议，推迟多骨干复现。[3DS-VLA 配置](https://github.com/clorislili/3ds-vla/blob/3e51fedffa25f3039e2c58d85628b39c91be9a59/3ds-vla/test_env/conf/eval.yaml) · [3DS-VLA 正式论文](https://proceedings.mlr.press/v305/li25g.html) · [openpi](https://github.com/Physical-Intelligence/openpi)

**阶段状态。** 已完成源码级选型和 30 行可复核记录。仍缺策略和 Gaussian 的实际 smoke 输出、同状态分叉复位测试，以及各臂在本机/拟用 GPU 的真实峰值。可执行原生命令、缺项与止损点见 [复现计划](reproduction_plan.md)。
