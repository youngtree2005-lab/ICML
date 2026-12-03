# 服务器、设备映射与隔离环境

## 已运行环境

两张物理 RTX 5090 可按实验调度。策略在锁定的 Python 3.10.16、torch 2.7.1+cu128 上训练，OSMesa/llvmpipe 负责双相机仿真，独立的 3DGS 环境与作者 30K 权重已完成单场景评估。[显存与耗时](reports/libero-task0-50e-20261203-b.md)

## GPU 4、5 的占卡 PID 处理

按用户 2026-12-03 的授权，启动已批准的实验需要腾出显卡时，用 `nvidia-smi -i 4,5` 和 `gpu-occupier status` 对上目标物理卡及其占卡脚本的当前 PID，直接执行 `gpu-occupier stop <PID>`，随后复查该卡。跳过手册中的进程归属查询。3DGS 使用物理 GPU 4，LIBERO BC 使用物理 GPU 5。

## 2026-12-03 · 已建环境

两个独立环境均已运行 PyTorch 2.7.1+cu128 的 sm_120 CUDA 内核。物理 GPU 4 在 nvcc 12.8.93 下编译并导入三个固定的 3DGS 扩展，GPU 5 用原生 BC 推理，仿真端用 CPU 的 llvmpipe。首次接手复核在服务器独立检出下，重新完成依赖导入与指定物理卡的 CUDA 加法。[3DGS 包清单](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/original_3dgs/runs/gate1-20261203-a/packages.txt) · [LIBERO 包清单](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/baselines/libero_bc/runs/gate1-20261203-a/packages.txt) · [复核说明](https://github.com/youngtree2005-lab/ICML/blob/184c91ebb3ce0b5a9e58576f4061ffa71b73f2dc/reproduction/reports/gate1-20261203-a/RUNBOOK.md)

## 系统环境及安装前证据

2026-12-02 15:18:59 UTC，经 SSH 在计算端执行 scripts/server_preflight.py。脚本按物理索引查询 GPU，并先将 CUDA 枚举出的 UUID 与两张获准设备逐一比对，再执行张量加法。可复核的原始观测见 logs/server_preflight.json。

| 项目 | 观测 |
|---|---|
| 物理 GPU 4 / 5 | 均为 RTX 5090、计算能力 12.0、驱动 580.95.05；每张总 32,607 MiB，当时显存使用 0 MiB，驱动报告可用 32,110 MiB，利用率 0% |
| 系统环境 | Ubuntu 20.04.6；Python 3.8.10、torch 2.3.1+cu121、torchvision 0.18.1、nvcc 12.6.68、gcc/g++ 9.4、cmake 3.30.3、ninja 可用 |
| GPU 实测 | 系统 torch 支持列表最高 sm_90。两张卡的整型加法均报 `no kernel image is available for execution on the device`。原生设备枚举成功 |
| CPU / RAM | Xeon Gold 6530，128 个可见逻辑 CPU，cgroup 配额相当于 32 核、内存上限 96 GiB。宿主可见总内存约 499 GiB |
| 存储 | home 所在文件系统总 5,153,960,755,200 字节，余 5,151,013,605,376 字节。个人配额未测。个人目录和文档指明的本人共享目录均未找到工程或权重 |
| 网络 | GitHub HTTPS 和 Inria 的指定归档/Range 可达。计算端访问 HF 元数据网络不可达，本机可读该版资料。带宽端到端未测 |
| 包 | 系统环境未发现 h5py、LIBERO、robosuite、MuJoCo 或目标 rasterizer 的已安装发行包 |

北京时间 12 月 3 日 00:10:41 再次查询，物理 4/5 各已用 20,511 MiB、可用 11,600 MiB，利用率各 32%。两卡系统 torch 的整型加法仍失败。home 文件系统可用 5,149,787,013,120 字节。默认 SSH 跳板连续丢失连接，改用已登记、校验相同主机密钥的备用地址后核验成功。见 logs/server_preflight_repeat.json。

北京时间 12 月 3 日 00:24 在新进程中验证，CUDA 逻辑 0 的 UUID 与物理 GPU 5 相符。系统 libEGL.so.1 和 OSMesa 当时不可加载，无法创建已验证的原生仿真渲染环境。已定位 Ubuntu 的匹配 OSMesa 包，预计增加 3,054,136 字节下载；用户目录解包方案及验证命令见 09。实际渲染需安装后再测。[robosuite 1.4.0 离屏绑定](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/utils/binding_utils.py)

| 独立前缀 | 用途及计划 | 安装后验收 |
|---|---|---|
| gs_base | 物理 4；Python 3.10.16、torch 2.7.1+cu128、torchvision 0.22.1；另配用户态 nvcc 12.8，固定三个扩展 | kernel、单相机 render forward、实际显存、PLY/视角指标 |
| libero_bc | 物理 5；同版本 Python/torch，独立安装上游仿真和策略依赖。无扩展构建依赖时不装 nvcc | kernel、策略构造与动作、EGL 物理设备核对、回合、实际显存 |

计划由 nvidia-smi 按相应物理索引解析 GPU UUID，再分别设置 CUDA_VISIBLE_DEVICES，单卡进程使用逻辑 cuda:0。EGL 的编号可能另行枚举，启动仿真前须用设备路径/PCI 映射核实，无法验证时明确记录 CPU 离屏回退或中止。保存独立 pip freeze、解释器路径、编译工具版本、依赖下载清单和实际硬件验证日志。主机驱动及系统 Python 保持原状。用户确认 Gate 1 后才创建环境。[PyTorch Blackwell 支持](https://pytorch.org/blog/pytorch-2-7/) · [官方 cu128 版本组合](https://pytorch.org/get-started/previous-versions/)
