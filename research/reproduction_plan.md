# 复现路线与命令出处

核对日期 2026-12-02。以下是以后在独立 Linux 环境中复现的**计划**。本轮只读源码，没有执行下列下载、训练或 rollout。保留上游脚本的路径与参数拼写。尖括号及大写路径变量表示要用本地路径替换；示例的固定 seed、设备和任务是本项目选值，先按所列 SHA 检出并初始化上游要求的 submodules。工作量与耗时凡未注明作者实测，均为排期估算。

## 1．共同策略，LIBERO BC-Transformer

- 来源与版本为 `Lifelong-Robot-Learning/LIBERO@8f1084e3132a39270c3a13ebe37270a43ece2a01`。Python 3.8.13、torch 1.11.0+cu113、MuJoCo/robosuite。数据先用 LIBERO-Spatial。没有确认公开的指定 seed 多任务 BC 权重，预期从零生成。等级为 R3 结构候选。[README](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) · [评估参数解析与路径](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/evaluate.py)
- 官方安装顺序包括 `conda create -n libero python=3.8.13`、激活环境、`pip install -r requirements.txt`、按 README 安装 cu113 torch、`pip install -e .`。下列为官方模板填入合法值；数据命令只选一套。评估的 benchmark 要小写。多任务分支接受的 epoch 是 0、5、…、45，选 45 前必须已有对应文件；其余算法按 load_task 取文件。

```bash
python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial --use-huggingface
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python libero/lifelong/main.py seed=100 benchmark_name=LIBERO_SPATIAL policy=bc_transformer_policy lifelong=multitask
python libero/lifelong/evaluate.py --benchmark libero_spatial --task_id 0 --algo multitask --policy bc_transformer_policy --seed 100 --ep 45 --device_id 0
```

预期 `experiments/LIBERO_SPATIAL/Multitask/BCTransformerPolicy_seed100/run_*/multitask_model_ep45.pth` 与 episode 统计。训练需从有数据的指定路径开始；仿真需 EGL。单卡最低需求未核实，排期预留 12–24 GB、一套 4–24 GPU 小时，先以实测替换。两路 RGB 和本体是默认输入。实现自己的 RGB-D、点、Gaussian 和饱和写入后都必须复用同一动作头与相同输入清单。它们尚无上游命令。[默认配置](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/configs/data/default.yaml)

## 2．原生 Gaussian 几何

`graphdeco-inria/gaussian-splatting@54c035f7834b564019656c3e3fcc3646292f727d`。作者 environment.yml 用 Python 3.7.13、torch 1.12.1、CUDA toolkit 11.6；需 C++/CUDA 编译器与 rasterizer 子模块。数据为配 COLMAP 的场景或 NeRF Synthetic。可下载作者场景模型，本轮未取包。[固定 README 与环境](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) · [作者数据与结果](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

```bash
conda env create --file environment.yml
conda activate gaussian_splatting
python train.py -s <scene> --eval
python render.py -m <model>
python metrics.py -m <model>
```

若验证预训练场景，用作者的 `python render.py -m <model> -s <scene>` 后跑同一 metrics 入口；评估须与该模型的 train/test 视图相符。预期可看到训练后 PLY、测试渲染和 metrics 输出的 PSNR/SSIM/LPIPS。作者给出论文级设置 24 GB，整套 full_eval 在其 A6000 约 7 小时；单个小场景排期 0.5–2 GPU 小时，未实测。本项目 grade 为静态 R3 候选。代码更新可能改变权重重评结果。[渲染源码](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/render.py) · [评估源码](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/metrics.py)

## 3．有现成权重的策略通路，OpenVLA

`openvla/openvla@c8f03f48af692657d3060c19588038c7220e9af9`。先按 README 安装 LIBERO 依赖，重现环境 Py3.10.13、PyTorch2.2.0、transformers4.40.1、flash-attn2.5.5。四套独立权重，以下原生评估使用 Spatial 成品。原文和附加 LIBERO 表分开记录。静态 R3 候选。[固定官方仓](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9) · [权重](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial/tree/main)

```bash
python experiments/robot/libero/run_libero_eval.py --model_family openvla --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-spatial --task_suite_name libero_spatial --center_crop True
```

默认 10×50 trials，`--num_trials_per_task` 是实际支持的小规模 smoke 参数，预计生成本地成功率日志与 rollout 视频。此命令会自动取权重，须先安排空间。本次只建议用成品测通路；vla-scripts/finetune.py 的作者 LoRA 训练示例是 Bridge 数据，不能将其冒充上述 LIBERO 权重复现配方。作者 LoRA 小批量约需至少 27 GB，batch16 的示例约 72 GB；推理规划预留 24–48 GB，首轮一任务规模估 0.5–2 GPU 小时，整套按实际 episode/s 重估。官方结果在 A100 上按三个种子报告。[评估源码](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/experiments/robot/libero/run_libero_eval.py) · [微调入口](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/vla-scripts/finetune.py)

## 4．语义 Gaussian，LangSplat

`minghanqin/LangSplat@d70edb86df0fcbda19dc0d9739a3e5140a5e65fc`。environment.yml 用 Py3.7.13、torch1.12.1、toolkit11.6；作者另列扩展 SDK11.8。预处理资源和预训练场景来自 README 提供的 Drive/Baidu 链接。输入须有原 RGB Gaussian checkpoint、COLMAP、预提取语言特征及各层编码。数据选择一个公开 LERF 场景或 3D-OVS 子集，原生等级为静态 R3 候选。[仓库的资源和 Step 1–5](https://github.com/minghanqin/LangSplat/tree/d70edb86df0fcbda19dc0d9739a3e5140a5e65fc)

```bash
python train.py -s "$dataset_path" -m "output/$casename" --start_checkpoint "$dataset_path/output/$casename/chkpnt30000.pth" --feature_level "$level"
python render.py -s "$dataset_path" -m "output/$casename" --feature_level "$level"
cd eval
sh eval.sh
```

按 README 对目标层运行并配置 `gt_folder`。预期为逐视图语言场与定位/分割输出；有成品时可用 `python render.py -m "output/$CASENAME" --include_feature`。作者给 24 GB 论文质量设置，单场景预处理、拟合、重评暂估 2–8 GPU 小时。场景语言自编码器及测试视图协议不得混用，三维操作还需独立 adapter。[评估实现](https://github.com/minghanqin/LangSplat/blob/d70edb86df0fcbda19dc0d9739a3e5140a5e65fc/eval/evaluate_iou_loc.py)

## 5．第二模拟器与非 Gaussian 空间基线

**ManiGaussian** `GuanxingLu/ManiGaussian@7f8f67dc6940f7ba9acf0018bd1f00e3740a70fa`，RLBench、CoppeliaSim 4.1、Py3.9、安装过程跨 torch 1.10/cu113 和 2.0/cu117。官方权重页失效，从零训练和评估的静态流程候选 R3；默认种子在脚本内为 0。下面列出上游原生命令，训练脚本会结束同名 tmux 会话，实际使用需为本实验选择独有名称。[安装](https://github.com/GuanxingLu/ManiGaussian/blob/7f8f67dc6940f7ba9acf0018bd1f00e3740a70fa/docs/INSTALL.md) · [权重链接](https://cloud.tsinghua.edu.cn/d/b09de0a8d23f41b9b4ee/)

```bash
bash scripts/gen_demonstrations_all.sh
bash scripts/train_and_eval_w_geo_sem_dyna.sh ManiGaussian_BC 0,1 12345 "${exp_name}"
method=ManiGaussian_BC bash scripts/eval.sh ManiGaussian_BC "${exp_name}" 0
```

最后一行含一项静态核对后的修正：作者 eval.sh 将首参存入 `method_name`，两个分支却展开 `method.name=$method`。独立运行时通过环境提供 method，保留同一作者评估入口；没有实测此修正后续是否成功。预期在 logs 下有 checkpoint、逐任务成功率/结果文件。作者完整训练 2×RTX4090、少于两天。训练及测试的视角权限和真值监督要与主表分离。[训练脚本](https://github.com/GuanxingLu/ManiGaussian/blob/7f8f67dc6940f7ba9acf0018bd1f00e3740a70fa/scripts/train_and_eval_w_geo_sem_dyna.sh) · [评估脚本](https://github.com/GuanxingLu/ManiGaussian/blob/7f8f67dc6940f7ba9acf0018bd1f00e3740a70fa/scripts/eval.sh)

**3DS-VLA** `clorislili/3ds-vla@3e51fedffa25f3039e2c58d85628b39c91be9a59`，Py3.8、torch2.1.0+cu121、CoppeliaSim Edu4.1。HF 有 checkpoint-9.pth、checkpoint-478000.pth 和配套素材，作者数据有 RLBench、demos、train JSON。按仓库准备 LLaMA 和外部视觉组件，分别遵守其条款。[固定仓库](https://github.com/clorislili/3ds-vla/tree/3e51fedffa25f3039e2c58d85628b39c91be9a59) · [权重](https://huggingface.co/Clorisss/3ds-vla/tree/main) · [数据](https://huggingface.co/datasets/Clorisss/RLBench/tree/main)

```bash
bash 2-finetune.sh
bash 3-TestinSim.sh
```

现成权重可从评估步进入，预期为 RLBench 回合成功日志。按实际文件名去掉 README 末尾标点。eval.yaml 默认仅 5×8；复核主表须重新配置 21×25，另核双臂/实机设置。单卡下限和耗时未核，排期预留一张 48 GB 级卡验证加载、1–4 GPU 小时查一个小子集，资金与硬件尚未落实。静态 R3 候选。[默认评估配置](https://github.com/clorislili/3ds-vla/blob/3e51fedffa25f3039e2c58d85628b39c91be9a59/3ds-vla/test_env/conf/eval.yaml)

## 新的同预算对照如何产生

stop-admission、FIFO、reservoir、当前行动敏感度、专家行动代理以及多目标闭环效用均为**拟实现**的共同 writer 比较。GaussMemory/ActPrune/ReuseMem 的论文机制有证据，公开源码情况见 [基线审计](baseline_audit.csv)；不存在经过验证的“在本协议运行”命令。先保存上游 SHA、环境锁、权重/数据 hash、相机回投误差、首个完整 episode、预算逐步日志，再分别验原生输出和适配后的输出。静态读取或 CPU 逻辑示例都不能将任何条目升级为 R4。
