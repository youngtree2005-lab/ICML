# 服务器复现状态

## 资源与复核入口

最近的公开检出校验命令为 `python3 reproduction/reports/libero-task0-50e-20261203-b/verify_publication.py CHECKOUT libero-task0-50e-20261203-b`。训练和两组闭环使用独立的 LIBERO 环境，原生 20 初态使用物理 GPU 5，原权重复测和双目标诊断在 GPU 4 串行。用户已授权两卡灵活调度。具体设备、磁盘与资源实占见[当前实例清单](reports/libero-task0-50e-20261203-b/recovery_hardware.json)和[运行报告](reports/libero-task0-50e-20261203-b.md)。

## 最终实测与下一步

原始 3DGS 达到单场景 R2。LIBERO BC 在单任务达到 R3；训练 50 轮，20 个固定初态成功 16 个。 配对目标 A 2/3、B 0/3，GPU 4、5 共完成三个预算的诊断与原生评估。PIVOT。先补足两个目标的全输入控制，再检验饱和后的记忆写入。[报告](reports/libero-task0-50e-20261203-b.md)

## Gate 2 已完成的两项实验

3DGS 已完成 Train 的 38 视角原分辨率评估。LIBERO BC 已完成单任务 100 次优化器更新与 CPU 权重回载。训练后闭环成功率待测。[完整报告](reports/gate2-20261203-a.md)

## 2026-12-03 双基线重建验收

物理 GPU 4 的 3DGS 单视角渲染和物理 GPU 5 的 LIBERO 真实演示前向与 Gate 1 精确匹配。两个独立环境分别核对 37 和 115 个已安装包。后续全场景评估与策略训练仍待单独批准。[重建报告](reports/rebuild-20261203-a.md) · [复核记录](reports/rebuild-20261203-a-handoff/README.md)

## Gate 1 归档记录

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
