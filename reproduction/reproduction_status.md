# 服务器复现状态

Gate 1 的 Phase C 已完成。3DGS 达到 R2，LIBERO BC 达到 R1，R4 数量为 0。结果分支为 `reproduction/gate1-20261203-a`，按基线保留原始数值、配置、进程时间、正常及故障日志。两个基线的 SHA256SUMS 均在服务器生成并核验。正式训练及扩大评估的下一步需要用户确认。

| 项目 | 当前记录 |
|---|---|
| 原生几何 | 固定官方 Train 30K PLY，GPU 4，3 个留出视角重复两遍 |
| 原生动作策略 | LIBERO-Spatial，order 0 / task 0，固定种子 BCTransformerPolicy，GPU 5，CPU 软件渲染 |
| 已完成命令 | 原生渲染1/3/3个视角，VGG LPIPS 重算，原生 BC 的真实前向和1/3/3个回合，逐样本校验 |
| 遗留缺口 | 缺追溯到同架构、同种子和套件的原生已训练动作权重。现有轨迹无法生成科学成功率 |
| 资源 | 独立 Python 3.10.16 和 cu128，GPU 进程合计 0.195 小时，文件系统可用 4.65 TiB |

[3DGS 逐视角记录](baselines/original_3dgs/runs/gate1-20261203-a/results/subset-1/metrics.json) · [LPIPS 记录](baselines/original_3dgs/runs/gate1-20261203-a/results/lpips.json) · [LIBERO 逐回合记录](baselines/libero_bc/runs/gate1-20261203-a/summary.json) · [逐动作日志示例](baselines/libero_bc/runs/gate1-20261203-a/results/subset-1/init_0/steps.jsonl)

[资源预算及待确认项目](09_compute_budget_and_schedule.md) · [复现结果](07_reproduction_report.md)
