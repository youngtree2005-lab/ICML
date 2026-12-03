# Gate 1 记录复核

在检出本结果分支的服务器上，从仓库根目录执行下列命令。只核对既有输出，使用 Python 标准库与 sha256sum，全程使用 CPU。

```bash
git rev-parse HEAD
for baseline in original_3dgs libero_bc; do
  (cd "reproduction/baselines/$baseline/runs/gate1-20261203-a" && sha256sum --check --quiet SHA256SUMS) || exit 1
done
python3 reproduction/reports/gate1-20261203-a/validate.py
```

验证程序从逐图和逐步记录重算三项均值、回合与动作数量、轨迹摘要，核对独立重复，并检查结果表。原始图像和公开大权重留在计算端。哈希清单让读者核对公开数值，图像像素与输出的配对在计算端由原始 PNG 再次验证。

## 在已有独立环境中复核安装

设置 RUN 为本次服务器运行根目录。两个虚拟环境、原始 Git checkout 和固定模型资产均在该目录下。以下命令核实分配的 GPU、版本、可执行内核和上游扩展，不启动模型训练。

```bash
R="$HOME/icml-reproduction/gate1-20261203-a"
G4=$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)
G5=$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$G4" "$R/envs/gs_base/bin/python" -B -c 'import torch, diff_gaussian_rasterization, simple_knn._C, fused_ssim; assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0); assert (torch.ones(1,device="cuda")+2).item()==3; print("3DGS imports and CUDA kernel OK")'
LD_LIBRARY_PATH="$R/envs/libero_bc/private-mesa/usr/lib/x86_64-linux-gnu" CUDA_VISIBLE_DEVICES="$G5" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa "$R/envs/libero_bc/bin/python" -B -c 'import h5py,robosuite,mujoco,torch; assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0); assert (torch.ones(1,device="cuda")+2).item()==3; print("LIBERO dependencies and CUDA kernel OK")'
```

软件和模型复核另见每个基线 runs/gate1-20261203-a 下的 packages.txt、configuration 和 logs。native_smoke.sh 给出模型推理的真实入口，包含路径、渲染后端、种子、相机数与回合数。需要重新运行模型时，使用新的输出名，原有目录会拒绝覆盖。完整训练与扩大评估另行批准。

## 独立数值检查

在检出根目录执行 `python3 reproduction/reports/gate1-20261203-a/verify_values.py`。它从逐图、逐回合与逐步原始数值重算 CSV 的 42 行，每项检查基线、运行、样本、指标、数值和证据路径。

服务器另用 CPU float64 从七对已保存 PNG 独立计算 PSNR 和 SSIM，验证了图像长度、像素字节摘要和逐图数值。服务器保存大文件，公开仓库提供逐图差值及验证程序。[逐图核验数据](../../baselines/original_3dgs/cpu_pixel_check_gate1-20261203-a.json)
