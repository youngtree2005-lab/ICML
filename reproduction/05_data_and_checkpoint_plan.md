# 数据与权重

## 已获得的权重与数据

单任务官方 HDF5、固定 BERT、50 轮原生动作权重均完成校验。单任务权重和输出图像保存在私有共享目录。[权重指纹](baselines/libero_bc/runs/libero-task0-50e-20261203-b/checkpoint_manifest.json)

## 2026-12-03 · 已使用资产

3DGS 已逐成员校验 305 个 Train 场景文件和 3 个作者模型文件。实际使用 30K PLY、公开 ImageNet VGG16 和 LPIPS v0.1 标定权重。LIBERO 已校验 task 0 的 HDF5 和固定 BERT，未取得匹配的已训练动作权重。原始资产留在服务器。[场景实测清单](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/original_3dgs/runs/gate1-20261203-a/results/asset_hashes.json) · [感知指标权重及分数](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/original_3dgs/runs/gate1-20261203-a/results/lpips.json) · [LIBERO 证明](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/libero_bc/runs/gate1-20261203-a/summary.json)

## Gate 1 前的数据计划

## LIBERO BC

已核实作者账号公开数据集、代码 task order 0 和对应演示的 Git LFS 元数据。Spatial 十个演示文件共 6,237,050,764 字节。首次只需要 task 0 的 508,779,600 字节 HDF5，其 SHA-256 记录在 CSV 及 baselines/libero_bc/inputs_manifest.json。下载后校验大小及完整哈希，按整条 demo 记录 ID；检查相机数组、时间长度、动作、关节/夹爪、仿真状态与语言任务描述，再启动仿真。上述为计划；HDF5 内容和内外参目前没有实测。原生观测使用两路 RGB，深度默认关闭。构造点云需重放并获取校准深度；每步记录腕相机外参。[固定数据集](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial) · [任务与环境](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero)

代码 MIT。仓库 README 将数据标作 CC BY 4.0，HF 数据卡标为 Apache-2.0；保留两处证据。数据进入私有 scratch，公开的是哈希、配置与本项目可发布的测量。若计算端到 HF 仍不通，由本机获取固定版本再传至用户计算目录，传输双方做同一哈希校验。检查运行所用的任务嵌入模型/词表版本和访问条件，计入 Gate 1 软件预算。指定 BC 权重无已核实下载地址/哈希，不能填虚构模型或把预训练 VLA 换进主比较。[上游 README](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/README.md) · [数据卡](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/blob/f13aa24a3da8c43c7225569f28c562979fa0e35a/README.md)

上游默认用 bert-base-cased 嵌入十条任务语言。已核实维护者 google-bert/bert-base-cased 的固定版本 cd5ef92a9fb2f889e972770a36d4ed042daf221e 和 Apache-2.0 许可。PyTorch 权重 435,779,157 字节，另有词表和配置，均已记录在本基线的 readiness_update.json。这些是文本编码器资产；动作策略权重仍缺。[上游嵌入代码](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/utils.py) · [固定模型目录](https://huggingface.co/google-bert/bert-base-cased/tree/cd5ef92a9fb2f889e972770a36d4ed042daf221e)

再次逐项核对了动作策略权重来源。作者下载页四个 Best Model Checkpoints 标签的 href 实测均为空；固定 Git 树含 1,367 项且未截断，未出现 .pth、.pt、.ckpt 或 .safetensors 文件；项目 release 数为 0，数据作者 HF 账号的公开模型数为 0。维护者在 issue #2 曾说明拟发布。结论限定为这些来源仍未找到可核验的原版 BC 权重。该 issue 同时说明评估初态与演示初态来自同一分布，但二者没有逐条配对。[作者下载页](https://libero-project.github.io/datasets) · [作者说明](https://github.com/Lifelong-Robot-Learning/LIBERO/issues/2) · [固定 Git 树](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)

## Original 3DGS

作者 models.zip 公共目录 117 个成员。首测只选 train 下 iteration_30000 的 PLY 及 cfg_args、cameras.json；核实压缩与解压尺寸，PLY CRC-32 为 85d6d4ca。场景输入压缩包有 1,072 个成员，train 下 305 个文件，压缩合计 184,199,681 字节。相机 COLMAP cameras.bin、images.bin、points3D.bin 的成员名已核实。下载后从有效的 COLMAP 内外参和原始图片确定能用的视角并记录；在固定训练/测试划分上报告测试画面。原始照片、权重及衍生原图不进入 GitHub。作者未在该索引中提供独立 SHA-256，本地验分成员 CRC、大小并计算 SHA-256。CRC 仅作传输完整性校验。[作者数据与权重入口](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [渲染与许可](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d)

Gate 1 前仅读取元数据。下载时必须要求精确的 HTTP 206 与 Content-Range，超额或返回全包时中止，临时下载在验完整后才发布到资产目录。
