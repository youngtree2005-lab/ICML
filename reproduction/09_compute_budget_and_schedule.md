# Gate 1 用量和 Gate 2 待批预算

## Gate 2 实测后的预算

GPU 4 已完成 Train 的 38 视角评估。GPU 5 的单任务 100 步更新耗时 12.30 秒，训练中 PyTorch 峰值分配为 4,673.8 MiB。下轮可选范围及实测估算依据见[后续资源预算](reports/gate2-20261203-a/next_phase.md)。

**2026-12-03 18:38 后的复核。** 当前登录实例已无法访问原运行目录，下面的 Gate 2 表按缓存已就绪计价。新的冷启动预算已计入重建传输和总临时盘，等待另行批准。[当前审批预算](reports/gate2_cold_start.md)

| 项目 | 服务器实测 |
|---|---|
| 指定 GPU 进程用时 | 4 号卡 0.52 分钟，5 号卡 11.18 分钟，合计 0.195 GPU 小时。包含冷启动、CPU 仿真与指标计算 |
| 盘和流量 | 运行目录在核对时占用 24.04 GiB，文件系统可用 4.65 TiB。已列明的有效传输载荷合计 7.07 GiB。Git 协议、依赖元数据及重试未逐字节计量 |
| 3DGS | 前三个留出视角单张原生前向 2.6–72.0 ms，渲染分配峰值 635.4 MiB。VGG 指标使用单独进程 |
| LIBERO | 7 个技术回合每回合 87.7–94.7 秒，均值 91.8 秒，策略分配峰值 31.35 MiB |

基于本次设备及软件渲染路径，以下工作均待用户另行批准。[分项载荷和进程时间](reports/gate1-20261203-a/resources.json)

| 可批准的下一步 | 资源估算及解释 |
|---|---|
| 3DGS 单场景完整留出评估 | GPU 4，上限 0.5 GPU 小时，新增磁盘上限 4 GiB。已缓存此场景、检查点和指标权重。核对作者分辨率后评估 38 个 Train 留出视角。该范围仍不足以复现完整 Tanks & Temples 汇总 |
| LIBERO，若取得匹配的已训练权重 | GPU 5，task 0 的 20 个初态顺序评估。按实测每回合时长估计 30.6 分钟，预留 0.75 GPU 小时、2 GiB 临时结果。随机策略常跑满 600 步，已训练策略的实际终止时间会改变耗时 |
| LIBERO，若需自行训练 | 先用现有 task 0 数据做最多 100 个训练更新，提议上限 0.5 GPU 小时和 4 GiB 临时磁盘，测训练步时与显存。上游默认 50 epochs、batch 32；完整十任务数据共 5.81 GiB，当前已缓存一个任务，还需 5.33 GiB 数据。完整训练另按每 epoch 的真实批次数乘 50 和实测步时估算，当前没有训练步时测量 |

上游默认每次评估 20 次、间隔 5 个 epoch、每回合最多 600 步。小试采用单环境顺序执行，并用 CPU 的 llvmpipe 渲染图像。训练耗时不可用推理时延代替。[原生训练配置](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/train/default.yaml) · [原生评估配置](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/eval/default.yaml)
