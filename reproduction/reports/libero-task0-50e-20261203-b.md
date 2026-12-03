# 第二阶段基线复现报告

## 首次权重的直接重评

另在 GPU 4 直接严格加载首次留存的权重，重新执行全部 20 个原生初态，成功 16/20，共 3,790 步，达到时限的初态为 [7, 8, 13, 18]。共有 40/40 张初始图像与首次运行的持久副本逐字节一致。本次额外复核用时 715.2 秒，每个动作向量与终止标志均有原始日志。[原权重重评轨迹](../baselines/libero_bc/runs/libero-task0-50e-20261203-a/recovery_evaluation) · [原始几何覆盖率](retained_geometry_readouts.md)

## 实例更换后的独立重跑

首次运行的权重和 86 项私有文件在实例更换后通过校验。前一次完整作业的逐步日志未从原实例恢复。本次从种子 100 重新训练，日志和结果从第一步起写入个人共享盘。两次权重文件的 SHA-256 分别是 `1c6507c43a01e1c7251de60c2ee3e739988a49f3f0f1959406e8ee1cf7ace551` 和 `6647d4da784387e03f1c1480e534db65fe05a8389a587d1c9e096263803546e4`。CPU 比较了 213 个参数和缓冲张量，其中 0 个有差异。40 张原生初态相机 PNG 中 40 张逐字节相同，27 个序列化几何归档中 27 个逐字节相同。首次原生评估成功 16/20，本次 16/20。两次使用同一批固定初态，分母为 20。[逐项比较](libero-task0-50e-20261203-b/repeat_comparison.json) · [首次现场记录](libero_task0_50e_first_run.md)

原始 3DGS 达到单场景 R2。LIBERO BC 在单任务达到 R3；训练 50 轮，20 个固定初态成功 16 个。 两项实测使用各自官方原生输入。阶段 E 在同一个 LIBERO 物理状态上另做了等预算读出和双目标闭环。

| 基线 | 实测 | 可支持的结论 |
|---|---|---|
| 原始 3DGS，作者 30K | Train 的全部 38 个留出相机，980×545，1,026,508 个 Gaussian；PSNR 21.7870 dB，SSIM 0.80765，VGG LPIPS 0.21430 | 单场景完整渲染与评估 R2。论文覆盖多个场景 |
| LIBERO BC，seed 100 | Task 0 上 16/20，80.0%（描述性 Wilson 95% 区间 58.4%–91.9%） | 单任务训练和闭环评估 R3，覆盖官方顺序 0 的前 20 个固定初态 |

原论文的比较口径分别为 Tanks & Temples 整组 30K 的 23.14 dB、0.841、0.183，以及 LIBERO-Spatial 整套 MTL ResNet-T 的 AUC 0.83 ± 0.00。此处一个场景和单任务成功比例分别解释。两条独立基线均未达到整篇主结果 R4。[3DGS 原论文](https://arxiv.org/abs/2308.04079) · [LIBERO 原论文](https://arxiv.org/abs/2306.03310) · [几何逐视角报告](gate2-20261203-a.md)

## 单任务训练与评估

输入为 50 条官方演示、5,068 个长度 10 的序列窗口。模型从种子 100 重新初始化。第 0 轮只做前向，随后原生 AdamW 运行 7,950 次，处理 253,400 个序列样本。每轮有 158 批 32 个样本及最后一批 12 个样本。第 1、50 轮的平均批 NLL 分别为 -3.7590、-19.5199。CPU 从逐步记录重算 50 个轮均值、核对余弦学习率，并严格回载全部 5,383,307 个可训练参数。[训练配置](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/configuration/configuration.json) · [逐步记录](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/training/updates.jsonl) · [CPU 复核](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/cpu_verification.json)

权重在观察成功率以前选定为第 50 轮。完整 checkpoint SHA-256 为 `6647d4da784387e03f1c1480e534db65fe05a8389a587d1c9e096263803546e4`。固定两路 128×128 RGB 加关节和夹爪，20 Hz，7 维动作，单回合上限 600 步。20 个初态各一次，共 3,790 个控制步，4 个回合到达时限。每个回合使用 100 加初态索引的种子，顺序软件渲染。CPU 从所有动作重算 20 个摘要，核对了 40 张初始图像的像素摘要。平均每回合 36.39 秒。单封闭回合使用冻结最终权重，跨权重种子的方差尚未测量。[初态与轨迹](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/evaluation) · [权重清单](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/checkpoint_manifest.json)

![单任务逐轮损失与二十个初态的终止步数](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/figures/training_and_rollouts.png)

训练在物理 GPU 5 用时 987.08 秒，PyTorch 峰值分配 4672.2 MiB。含评估的总作业窗口 1739.9 秒，物理设备采样峰值 6,163 MiB，目录采样峰值 252.7 MiB。CPU 使用 OSMesa/llvmpipe，设备采样与张量分配对应不同量。仿真中策略前向耗时中位数 4.27 ms，第 95 百分位 4.71 ms。[设备和进程记录](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/logs/attempt-1/usage.json)

## 同前缀目标切换与几何预算

官方 Spatial 十个任务文件里的成功谓词都指定第一个黑碗。本项目在同一物理场景保留两只碗，分别评估盘与小模具之间的碗 A、以及小模具旁边的碗 B。B 的指令取自相邻官方任务，自定义谓词指定第二个物体。三个固定初态的两分支逐一比对了三次前缀物理状态、双目 RGB 与深度哈希。A 成功 2/3，成功初态 [0, 2]；B 成功 0/3，成功初态 []。两分支记录两个物体谓词，3 个超时回合曾满足另一个目标谓词。单任务训练只包含 A，且三条前缀不足以推断新目标总体可达性。[预登记](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/paired_pilot/registered_protocol.md) · [原生任务源](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/bddl_files/libero_spatial) · [逐步判据和差异](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/paired_pilot)

等字节 5、10、20 KiB 和等数量 256、512、1,024 两套对照共享前缀 RGB-D、校准、抽样顺序、128×128 双视图和冻结策略。点使用 16 字节，包含半径的各向同性 Gaussian 使用 20 字节。每次探针清空策略历史，同一读出条件的完整 RGB/几何输入使用相同的采样种子。重复实测了原视角和前视相机平移 3 cm 后的视角。CPU 从原生状态重建 27 个序列化归档并核对 216 个单视图读出的像素误差与覆盖率。行动 L2 是相对完整 RGB 所预测动作的差异；两个目标读取同一归档，独立前缀数仍为三。[点记录](../baselines/points/runs/libero-task0-50e-20261203-b/probes.jsonl) · [Gaussian 记录](../baselines/static_gaussian/runs/libero-task0-50e-20261203-b/probes.jsonl)

| 归档预算 | 点 / Gaussian 数量 | 原视角动作 L2，点 / Gaussian | 平移后动作 L2，点 / Gaussian |
|---|---|---|---|
| 5 KiB | 320 / 256 | 0.5640 / 0.6474 | 0.6743 / 0.7479 |
| 10 KiB | 640 / 512 | 0.5135 / 0.5464 | 0.6139 / 0.6249 |
| 20 KiB | 1280 / 1024 | 0.5231 / 0.5300 | 0.6189 / 0.6039 |

![三档等字节预算下单步动作与完整 RGB 的距离](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/paired_pilot/matched_readouts.png)

该读出使用解析生成的静态 RGB-D Gaussian，覆盖与绘制核也随表示变化。实验可复查冻结策略的输入敏感度，尚无法分离几何参数化和读出器各自的贡献。原生策略一直使用 RGB 与本体，诊断的度量深度供所有几何方法共享。三个短前缀用五个零动作构成，缺少持续到达的新控制证据。GPU 4 的双目标作业累计 452.9 秒，设备显存采样峰值 645 MiB。[CPU 检验](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/paired_pilot/cpu_verification.json) · [两种匹配方式全表](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/paired_pilot/aggregate.json)

## 研究决策与剩余实验

**PIVOT。先补足两个目标的全输入控制，再检验饱和后的记忆写入。** 当前实测提供了可用的单任务 RGB 策略和同前缀几何读出。证据尚不能证明任务感知 Gaussian 写入提高闭环成功。下一项实现是同场景两目标的演示与控制器正对照，逐初态验证两个目标均可达，再使关键线索在预算饱和之后出现。最小主实验在相同实际字节、共同可见历史和固定动作头下比较停写、FIFO、当前动作敏感度及远期决策效用写入。达到全历史成功、删除破坏、恢复挽救三个检查后，再扩展训练种子和独立前缀。

LangSplat 需要逐场景语言特征与对应权重，ManiGaussian 使用 RLBench，OpenVLA 将改变预训练与策略容量，均保持延后。GaussianVLM、VistaVLA、GaussVLA 等近邻的代码可用性和协议差异沿用第一阶段审计。未实现的语义、动态或学习式写入方法尚无本地成功率。[锁定矩阵](../01_locked_baseline_matrix.md) · [研究审计](../../research/03_novelty_audit.md) · [数值总表，共 287 行](../07_reproduction_results.csv)

原生评估到达时限的初态索引为 [7, 8, 13, 18]。[各回合的终止步](../baselines/libero_bc/runs/libero-task0-50e-20261203-b/evaluation/summary.json)
