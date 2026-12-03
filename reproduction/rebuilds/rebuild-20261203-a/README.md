# 双基线环境重建与验收

两项验收分别使用物理 GPU 4 和 5。原始 3DGS 使用作者的 Train 30K 检查点渲染第一个留出视角。LIBERO 在真实演示首帧上运行随机初始化、种子为 100 的原生 BCTransformerPolicy，动作维度为 7。完整场景评估、策略训练和任务成功率评估另行登记。

## 复核已归档的结果

在服务器的新 shell 中，把 `CHECKOUT` 设为结果分支的独立检出路径。活动实例上保留原运行目录时，下面的命令还会重新读取两份原始输出、现场 PNG、输入哈希和安装清单。校验器只使用 Python 标准库。

```bash
set -eu
REF="$CHECKOUT/reproduction"
ID=rebuild-20261203-a
RUN="$HOME/icml-reproduction/$ID"
KIT="$REF/rebuilds/$ID"
for d in "$KIT" "$REF/baselines/original_3dgs/runs/$ID" "$REF/baselines/libero_bc/runs/$ID"; do
  (cd "$d" && sha256sum --quiet --check SHA256SUMS)
done
CHECK=$(mktemp -d)
for b in original_3dgs libero_bc; do
  python3 -B "$KIT/scripts/verify_rebuild.py" --run "$RUN" --reference "$REF" \
    --baseline "$b" --output "$CHECK/$b.json"
  python3 - "$CHECK/$b.json" "$REF/baselines/$b/runs/$ID/comparison.json" <<'PY'
import json, sys
with open(sys.argv[1]) as a, open(sys.argv[2]) as b:
    assert json.load(a) == json.load(b)
PY
done
```

`comparison.json` 记录每项判断及两次运行的原始数值。3DGS 同时检查渲染 PNG 与参考 PNG 的 SHA-256、相机和 308 个场景及模型成员。LIBERO 检查演示摘要、动作形状、七个分量、模型来源、随机种子和输入序列数。两个环境均对照 Gate 1 的最终安装版本。

## 在新实例复建

以下 Bash 命令适用于本项目使用的 Linux x86-64 服务器。先在会话中设置 `CHECKOUT`，并为 `RUN` 选择一个全新的用户目录。磁盘应能容纳两个独立环境、共用下载缓存、原生扩展及场景。GPU 4 与 GPU 5 的编号针对本项目服务器。已核实的版本、构建文件与官方 SHA-256 保存在本目录和各基线的 configuration 目录。

```bash
set -eu
REF="$CHECKOUT/reproduction"
ID=rebuild-20261203-a
KIT="$REF/rebuilds/$ID"
mkdir "$RUN"
mkdir -p "$RUN"/{tools,records/baselines,logs,cache/tmp,envs,repos,assets,runs,build}
cp "$KIT"/scripts/* "$RUN/tools/"
cp "$KIT"/manifests/* "$RUN/logs/"
for b in original_3dgs libero_bc; do
  mkdir -p "$RUN/records/baselines/$b" "$RUN/runs/$b"
  cp "$REF/baselines/$b/runs/gate1-20261203-a/configuration/"* "$RUN/records/baselines/$b/"
done
cp "$REF/baselines/original_3dgs/runs/$ID/configuration/packages.json" "$RUN/logs/gs-package-manifest.json"
cp "$REF/baselines/libero_bc/runs/$ID/configuration/packages.json" "$RUN/logs/bc-package-manifest.json"
python3 -B "$RUN/tools/bootstrap.py" "$RUN" mamba
bash "$RUN/tools/restore_python.sh" "$RUN"
python3 -B "$RUN/tools/bootstrap.py" "$RUN" cuda
bash "$RUN/tools/sources.sh" "$RUN" original_3dgs
bash "$RUN/tools/sources.sh" "$RUN" libero_bc
ln -s "$RUN/repos/libero_bc" "$RUN/repos/libero_verified"
for kind in torch gs bc; do
  python3 -u -B "$RUN/tools/fetch_locked_packages.py" "$RUN" "$kind"
done
bash "$RUN/tools/core_install.sh" "$RUN"
bash "$RUN/tools/install_extra.sh" "$RUN" gs
bash "$RUN/tools/install_extra.sh" "$RUN" bc
bash "$RUN/tools/build_gs.sh" "$RUN"
```

本次 LIBERO 源码通过作者的 codeload 压缩包和独立取得的 Git 提交、目录对象恢复，完整目录树与固定提交匹配。上面的标准 Git 取回路径使用相同提交。验收入口会通过 Git 再次核对源码。

为 GPU 5 的环境提取用户态 OSMesa。运行这组命令的实例已有匹配的 Mesa GLAPI 与 LLVM 12 系统库。

```bash
mesa="$RUN/envs/libero_bc/private-mesa"
mkdir -p "$mesa"
curl -fL --max-filesize 3054136 -o "$RUN/cache/osmesa.deb" \
  'https://archive.ubuntu.com/ubuntu/pool/main/m/mesa/libosmesa6_21.2.6-0ubuntu0.1~20.04.2_amd64.deb'
echo "e0ac0f44feabbd8754622e8de5337c5fafb5af6ea0666543075472397a6461a7  $RUN/cache/osmesa.deb" | sha256sum --check
dpkg-deb -x "$RUN/cache/osmesa.deb" "$mesa"
python3 -B "$RUN/tools/lpips_assets.py" "$RUN"
gs="$RUN/records/baselines/original_3dgs"
python3 -u -B "$gs/fetch_scene_parallel.py" "$RUN/cache/train-ranges" "$RUN/assets/train-gate1"
```

在 `$RUN/assets/datasets/libero_spatial/` 放入已登记的单任务 HDF5，在 `$RUN/assets/bert/` 放入固定修订的五个 BERT 文件。逐文件大小和 SHA-256 见 LIBERO 运行目录的 `configuration/verified_inputs.json`，原生入口还会核对小文件的 Git blob。计算端无法直接下载时，可以传入已校验的这六个输入。[固定数据集修订](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a) · [固定语言编码器修订](https://huggingface.co/google-bert/bert-base-cased/tree/cd5ef92a9fb2f889e972770a36d4ed042daf221e)

```bash
bash "$RUN/tools/accept_rebuild.sh" "$RUN" gs
bash "$RUN/tools/accept_rebuild.sh" "$RUN" bc
for b in original_3dgs libero_bc; do
  python3 -B "$RUN/tools/verify_rebuild.py" --run "$RUN" --reference "$REF" \
    --baseline "$b" --output "$RUN/logs/$b-comparison.json"
done
```

每次原生验收使用一个新的输出目录。固定运行中编译扩展时设置 `TORCH_CUDA_ARCH_LIST=12.0`、`MAX_JOBS=4`。验收脚本只枚举指定物理卡的设备标识和 PID，卡上的占位进程由手册的 `gpu-occupier stop PID` 处理。运行日志中的 `queued_utc` 包含等待依赖的时间，验收窗口另见 `resources.json`。
