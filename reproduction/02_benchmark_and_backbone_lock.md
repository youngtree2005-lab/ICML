# 基准和策略锁定

## 锁定配置的实测结果

原生 BC-Transformer 在官方 task 0 的 20 个初态中成功 16 个。两个目标和视角变化另有登记。[结果](reports/libero-task0-50e-20261203-b.md)

主基准为 LIBERO-Spatial，主策略为 LIBERO 官方 `bc_transformer_policy` 的 multitask 版本。提交 8f1084e3132a39270c3a13ebe37270a43ece2a01。固定数字任务 0 来自 order 0 的明确映射，名称为 `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate`。Hugging Face 数据版 f13aa24a3da8c43c7225569f28c562979fa0e35a；同目录还有九个任务。数据卡文件索引可核完整大小及 SHA-256。原生主表与本项目的未知后续目标评测分开。[任务顺序](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/benchmark/__init__.py) · [数据目录](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial)

- 策略默认使用两路 128×128 RGB、关节和夹爪，序列长度 10，动作 7 维。仿真使用前视和腕视，相机深度在原生策略关闭。记录实际控制频率、末端坐标及 renderer 设备；新增深度通道必须事先核对相机内外参、图像翻转、深度尺度及腕相机随步变化。[数据配置](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/data/default.yaml) · [环境定义](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/env_wrapper.py)
- 优先使用可追溯且与该配置和 split 匹配的已训练权重。缺少这类权重时，可用固定初始化（seed 100）测 A/B 的技术路径。它的表现只写在诊断记录中。真正的任务成功率需取得既有权重或另行批准训练，并记录 SHA-256。单任务训练不得称为原版十任务 multitask 复现。
- 建议小试固定初态索引 0、1、2，随机种子 100，再整组重复一次。它们构成 C/D，先报告三条各自结果，不能把重复作为六个独立样本。完整设置从官方评估入口读取；正式样本若更改，另配 split 文件。训练/验证按整条 demonstration 分组，后续成对后缀共享的所有前缀只能落在同一组。所有适配条件共享冻结权重、episode 和动作头。
- 后续 LIBERO-Mem 用于新协议；不与本轮的 Spatial 原生成功率混为一个基准。
