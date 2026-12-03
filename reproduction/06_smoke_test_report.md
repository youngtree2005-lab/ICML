# Gate 1 双基线小试

## 烟测后的完整子集复现

官方 Train 留出视角和 LIBERO 单任务固定初态已完成。配对实验的相机校验、真实字节与新视角烟测均有记录。[阶段报告](reports/libero-task0-50e-20261203-b.md)

运行编号 `gate1-20261203-a`。使用两套独立 Python 3.10.16 环境，均为 PyTorch 2.7.1+cu128。3DGS 仅使用物理 GPU 4，LIBERO BC 的策略仅使用物理 GPU 5。两张卡均为 RTX 5090。[3DGS 逐视角记录](baselines/original_3dgs/runs/gate1-20261203-a/results/subset-1/metrics.json) · [LPIPS 记录](baselines/original_3dgs/runs/gate1-20261203-a/results/lpips.json) · [LIBERO 逐回合记录](baselines/libero_bc/runs/gate1-20261203-a/summary.json) · [逐动作日志示例](baselines/libero_bc/runs/gate1-20261203-a/results/subset-1/init_0/steps.jsonl)

| 验收 | 原始 3DGS | LIBERO BC-Transformer |
|---|---|---|
| A · 原生前向 | 读取作者 30K PLY，1,026,508 个 Gaussian，执行原始 CUDA rasterizer | 真实 demo 首帧，两路 RGB、关节及夹爪。输出有限的 7 维动作，首次同步前向 320.6 ms |
| B · 单场景或单回合 | 校验相机矩阵及中心，渲染一个留出视角，输出与真值均为 490×272 | 初态 0，在原生仿真中运行 600 步，终止原因为 horizon。软件渲染器为 llvmpipe (LLVM 12.0.0, 256 bits) |
| C · 固定子集 | 38 个留出视角中，前三个为 00001.jpg, 00009.jpg, 00017.jpg | 初态 0、1、2 顺序运行。动作权重为随机初始化，种子 100 |
| D · 独立重复 | 3/3 对预测和真值 PNG 哈希一致，三个指标的最大绝对差 0 | 3/3 动作轨迹一致，3/3 初始画面及标定一致，3/3 终止原因和步数一致 |

每个模型进程均限制到对应物理卡。渲染过程中 PyTorch 分配峰值 635.4 MiB，VGG LPIPS 单独计量 255.0 MiB。LIBERO 策略分配峰值 31.35 MiB。按 PID 采样的进程显存包含 CUDA 上下文，观测峰值分别为 678 和 636 MiB，采样间隔约一秒。每次策略初始化均加载相同的 BERT 语言权重。已核实的动作策略权重仍缺失，因此训练策略成功率留空。[3DGS 逐视角记录](baselines/original_3dgs/runs/gate1-20261203-a/results/subset-1/metrics.json) · [LPIPS 记录](baselines/original_3dgs/runs/gate1-20261203-a/results/lpips.json) · [LIBERO 逐回合记录](baselines/libero_bc/runs/gate1-20261203-a/summary.json) · [逐动作日志示例](baselines/libero_bc/runs/gate1-20261203-a/results/subset-1/init_0/steps.jsonl)
