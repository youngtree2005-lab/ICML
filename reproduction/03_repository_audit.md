# Phase B · 两个上游项目

## 已验证的复现等级

原始 3DGS 的官方检查点、渲染和指标达到 Train 单场景 R2。LIBERO 的原生从头训练、严格回载和闭环评估达到 task 0 的 R3。[实测报告](reports/libero-task0-50e-20261203-b.md)

| 项目 | Original 3DGS | LIBERO BC-Transformer |
|---|---|---|
| 原始来源 | Graphdeco/Inria，main，54c035f7834b564019656c3e3fcc3646292f727d。锁定提交的提交者时间为 2024-10-30 UTC | Lifelong-Robot-Learning，master，8f1084e3132a39270c3a13ebe37270a43ece2a01。锁定提交在补丁中的作者日期为 2025-03-15，非提交者日期 |
| 来源条件 | Graphdeco 研究及评估许可。权重、Tanks & Temples 输入单独遵从发布方条款 | 项目代码 MIT。维护者数据卡与仓库 README 的数据许可证字段不一致，见 05 |
| 作者环境 | Python 3.7.13、PyTorch 1.12.1、CUDA toolkit 11.6。C++ / nvcc 构建扩展。渲染不需要 ROS 或仿真器 | README 为 Python 3.8.13、PyTorch 1.11.0+cu113。固定 requirements 含 robosuite 1.4.0、robomimic 0.2.0、transformers 4.21.1。模拟器为 MuJoCo，不需要 ROS |
| 设备适配 | 已核实 diff-gaussian-rasterization、simple-knn、fused-ssim 的 gitlink；SIBR 是单独的查看器。用户态 CUDA 12.8 编译在此硬件上待验证 | 同一物理 GPU 上需分别核实 PyTorch 和离屏渲染设备。当前 cu121 的 sm_90 上限导致 sm_120 的简单算子失败 |
| 上游入口 | train.py 拟合、render.py 加载场景和 PLY、metrics.py 输出 results.json 与 per_view.json。原生渲染生成 test/ours_30000/renders 和 gt | libero/lifelong/main.py 训练，evaluate.py 装入带 cfg 的 multitask_model_ep*.pth，读取 HDF5 并生成 task 对应的 .stats。独立评估入口将 env_num 写为 20，初态按位置循环取 |
| 资源 | 官方场景和预训练目录已在线索引，精确到成员大小/CRC。上游说明当前代码与论文版本有差异 | 官方任务、演示路径及哈希已核实。能训练的代码公开，指定任务、模型与种子的现成策略权重仍未核实 |
| 复现等级 | 源码支持训练、评估，静态可行性 R3 候选 | 源码支持从零训练、评估，静态可行性 R3 候选 |
| 本项目实跑 | 尚无模型等级；系统算子失败记录在 04 | 尚无模型等级；缺已知权重会限制成功率解释 |

精确的 3DGS gitlink 见本目录下 baselines/original_3dgs/archive_index.json。LIBERO 的评估参数 --benchmark 接受小写 libero_spatial，训练 Hydra 配置使用 LIBERO_SPATIAL。固定提交的 multitask --ep 实际断言接受 0、5、…、45。小试若改为三个初态，使用单独适配器并记录映射，保留上游工作树和 20 环境入口。[3DGS README 与许可](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) · [原始渲染入口](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/render.py) · [LIBERO README/许可](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) · [依赖](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/requirements.txt) · [独立评估代码](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/evaluate.py)

当前已复核代码和来源索引。兼容性、仿真资产完整性、训练权重版本、数值漂移均须由实际运行验证。首测遇到新错误时，以失败命令、版本和日志记录原因。[3DGS 已知问题入口](https://github.com/graphdeco-inria/gaussian-splatting/issues) · [LIBERO 已知问题入口](https://github.com/Lifelong-Robot-Learning/LIBERO/issues)
