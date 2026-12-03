# Gate 2 参数核实

2026-12-03 在服务器读取固定版本源码、作者模型配置、COLMAP 相机索引和 JPEG 文件头。以下为两个可独立批准项目的输入参数。Gate 1 的逐样本实测冻结在 [已核验提交](https://github.com/youngtree2005-lab/ICML/tree/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction)。

## 3DGS · Tanks & Temples Train

- 作者模型包中 `train/cfg_args` 的 SHA-256 为 `de85dea658139c0e2a887504292baa9426ad9c5834bbba530dfa2e41d5496d7f`。该配置指定 `resolution=1`、`images='images'`、`eval=True`、三阶球谐与黑色背景。[官方模型与场景](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/) · [已校验的配置清单](../baselines/original_3dgs/runs/gate1-20261203-a/results/asset_hashes.json)
- 读取官方 COLMAP 的 301 个已注册图像名，按固定代码排序、每八张取一张，得到 38 个留出视角。读取全部 38 张 JPEG 的文件头确认原分辨率均为 **980×545**。前 3 张为 `00001.jpg`、`00009.jpg`、`00017.jpg`，最后一张为 `00297.jpg`。图像名按 UTF-8、LF 分行、含末行 LF 计算 SHA-256 为 `be480fd9290c58fda36756b708f87b9c611e02f40b1706aae3356fc73524f48c`。[官方划分实现](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/scene/dataset_readers.py)
- 批准后的参数为官方 `render.py`、`--iteration 30000 --skip_train --eval -r 1 --data_device cpu`，仅物理 GPU 4，单独的输出目录。公开 PLY、图像与 VGG 权重均已缓存。上限 0.5 GPU 小时、额外 4 GiB。Gate 1 的 490×272 指标作为独立的小试结果保留。[渲染入口](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/render.py) · [预算](../09_compute_budget_and_schedule.md)

## LIBERO BC · 单任务训练成本标定

- 本次真实 HDF5 经原生加载器生成 5,068 个序列。按作者 batch size 32、普通随机采样和保留末批的配置，一个单任务 epoch 有 159 批。上游 `pretrain=false` 时 epoch 0 使用 `eval_observe`，从 epoch 1 开始调用 `observe` 反向传播并更新参数。标定应直接计数成功完成的优化器更新。[原生数据记录](../baselines/libero_bc/runs/gate1-20261203-a/results/native-forward/run.json) · [上游训练循环](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/algos/multitask.py)
- 作者使用 AdamW，学习率 0.0001、betas 为 (0.9, 0.999)、weight decay 为 0.0001、梯度范数上限 100。提议的标定最多更新 100 次，使用一个任务已有的演示和 GPU 5，资源上限 0.5 GPU 小时、额外 4 GiB。标定用于获得每步时间和训练显存，完整十任务训练仍须重新预算。[优化器配置](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/train/optimizer/adam_w.yaml) · [原生更新逻辑](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/algos/base.py)
- 另外检查了第三方同名 BCTransformerPolicy 记录。其 AGEM 记录路径标注 seed 10000，该公开快照唯一以张量扩展名结尾的文件为 `anchor_field_artifact.pt`。这条线索不能提供当前登记的 Multitask、seed 100 原生动作权重。[固定候选快照](https://huggingface.co/B111ue/fcl-vla-functional-support-canary/tree/a28b3c53bf609460fb8d7bcdcd06269bf0fb9547) · [原作者策略权重审计](../baselines/libero_bc/policy_runtime_audit.json)
