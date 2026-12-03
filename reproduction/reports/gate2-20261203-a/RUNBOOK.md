# Gate 2 运行与复核

运行标识为 `gate2-20261203-a`。环境来自已验收的 `rebuild-20261203-a`，两项实验复用该目录的固定源码、输入和隔离 Python。GPU 4 使用作者的 renderer 和 evaluator，各阶段通过 Python 的 runpy 执行对应的原始入口，以便读取 PyTorch 峰值。GPU 5 使用原生数据加载器、语言嵌入和 Multitask.observe，按实际完成的 optimizer.step 记步。

在新的服务器结果检出中，以下命令校验已发布证据。把 `CHECKOUT` 设置为该检出的根路径。

```bash
set -eu
id=gate2-20261203-a
for d in "$CHECKOUT/reproduction/baselines/original_3dgs/runs/$id" "$CHECKOUT/reproduction/baselines/libero_bc/runs/$id" "$CHECKOUT/reproduction/reports/$id"; do
  (cd "$d" && sha256sum --quiet --check SHA256SUMS)
done
```

本次实际启动命令如下。环境根目录为 `E`，本次运行根目录为 `G`。监督脚本绑定物理卡 UUID 并监测耗时与临时盘。复跑须指定新的运行目录并复用已验收的源码与输入。

```bash
python3 -u -B "$G/tools/gate2_run.py" original_3dgs "$G" "$E"
python3 -u -B "$G/tools/gate2_run_v2.py" libero_bc "$G" "$E"
```

3DGS 的逐图记录以原始相机文件名和官方生成的输出编号对应。两个程序分别运行 render.py 与 metrics.py 的原生逻辑，环境变量 TORCH_HOME 指向已核验的 VGG 与 LPIPS 权重缓存。LIBERO 成功尝试为 attempt-2，attempt-1 因多进程 Unix 套接字路径过长而结束，实际更新为 0。修复使用指向同一运行目录的短临时路径。完整包版本和重建命令可从两个基线的 rebuild-20261203-a 目录及共享重建说明获取。

基线目录中的 cpu_verification.json 分别记录从现场 PNG 独立计算的指标偏差、从保存的原生 checkpoint 在 CPU 严格加载后得到的权重哈希。服务器个人共享盘保存 76 张原始 PNG 和一份 100 步 checkpoint，GitHub 归档提供指标、日志、图表和哈希。几何结果的统计单位为一个留出视角，BC 步时的单位为一次真实参数更新。
