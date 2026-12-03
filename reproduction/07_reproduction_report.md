# 基线复现结果

## 50 轮单任务复现与阶段 E

原始 3DGS 达到单场景 R2。LIBERO BC 在单任务达到 R3；训练 50 轮，20 个固定初态成功 16 个。 PIVOT。先补足两个目标的全输入控制，再检验饱和后的记忆写入。[完整报告](reports/libero-task0-50e-20261203-b.md)

## Gate 2 结果

3DGS 已完成 Train 的 38 视角原分辨率评估。LIBERO BC 已完成单任务 100 次优化器更新与 CPU 权重回载。训练后闭环成功率待测。[完整报告](reports/gate2-20261203-a.md)

## Gate 1 复现结果

| 基线 | 复现等级 | 实测 |
|---|---|---|
| 原始 3DGS | R2，公开检查点评估 | Train，30K，半分辨率，3 个固定留出视角。逐图算术平均 PSNR 23.3938 dB，SSIM 0.879695，VGG LPIPS 0.110453 |
| LIBERO BC-Transformer | R1，原生推理及仿真 | 真实演示含 50 条轨迹，原生数据集产生 5,068 个序列。共 7 个技术回合、4,200 个策略动作，训练策略成功率留空 |

3DGS 小试只含 Train 场景的三个固定视角，两遍重复共用同一组图像。LIBERO 的三个初态也在两次运行间配对。重复验证的是相同输入下输出是否一致，不能充当新的统计样本。LIBERO 的 7 维输出未经外部裁剪直接送入上游仿真。小试观察到的原始动作分量范围为 [-2.422, 2.862]。单步策略前向加权平均 4.18 ms。[3DGS 逐视角记录](baselines/original_3dgs/runs/gate1-20261203-a/results/subset-1/metrics.json) · [LPIPS 记录](baselines/original_3dgs/runs/gate1-20261203-a/results/lpips.json) · [LIBERO 逐回合记录](baselines/libero_bc/runs/gate1-20261203-a/summary.json) · [逐动作日志示例](baselines/libero_bc/runs/gate1-20261203-a/results/subset-1/init_0/steps.jsonl)

现阶段达到 R4 的基线为 0。原论文的跨场景几何指标和多任务策略 AUC 均未复现。两套原生小试分别验证渲染和控制接口，数据域、输出变量和指标不同，无法组成方法优劣比较。LangSplat、ManiGaussian 和 OpenVLA 未进入这次已锁定的小试。[3DGS 逐视角记录](baselines/original_3dgs/runs/gate1-20261203-a/results/subset-1/metrics.json) · [LPIPS 记录](baselines/original_3dgs/runs/gate1-20261203-a/results/lpips.json) · [LIBERO 逐回合记录](baselines/libero_bc/runs/gate1-20261203-a/summary.json) · [逐动作日志示例](baselines/libero_bc/runs/gate1-20261203-a/results/subset-1/init_0/steps.jsonl)

当前实测尚未检验决策感知写入是否提高操作成功率。最小主实验应在同一 LIBERO 前缀后切换目标，用同一冻结且经过训练的动作头、相同观测和存储字节预算，配对比较停写、FIFO、动作敏感度写入，并加入 XYZ 与静态 Gaussian 表示对照。取得合格的共同动作头后才能开展。[3DGS 逐视角记录](baselines/original_3dgs/runs/gate1-20261203-a/results/subset-1/metrics.json) · [LPIPS 记录](baselines/original_3dgs/runs/gate1-20261203-a/results/lpips.json) · [LIBERO 逐回合记录](baselines/libero_bc/runs/gate1-20261203-a/summary.json) · [逐动作日志示例](baselines/libero_bc/runs/gate1-20261203-a/results/subset-1/init_0/steps.jsonl)

表格中的 3DGS `wall_seconds` 记录同步渲染前向时间，`peak_vram_mib` 是该批渲染进程的 PyTorch 分配峰值。LPIPS 的独立显存在小试报告内。LIBERO 按初态和重复记录整个仿真回合的耗时与分配峰值，`policy_forward_ms_mean` 单列策略耗时。每个已完成回合都能追溯至逐步动作文件。[逐项 CSV](07_reproduction_results.csv)
