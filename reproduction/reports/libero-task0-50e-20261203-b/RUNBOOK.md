# 复查单任务训练与同前缀诊断

在服务器的发布检出根目录执行以下命令。需要 Bash、Python 3 和 sha256sum。CPU 权重与几何复核另用已锁定的 LIBERO 独立环境。

```bash
set -eu
R=libero-task0-50e-20261203-b
TOP=$(pwd)
for T in libero_bc points static_gaussian; do
  (cd "reproduction/baselines/$T/runs/$R" && sha256sum --quiet -c SHA256SUMS)
done
(cd "reproduction/reports/$R" && sha256sum --quiet -c SHA256SUMS)
python3 "reproduction/reports/$R/verify_publication.py" "$TOP"
```

## 从已有环境重跑

令 `ENVIRONMENT` 指向通过重建验收的服务器项目，`RUN` 指向一个新的空实验目录，`PRIVATE` 指向该运行独立的共享目录。环境内已包含有校验值的单任务演示、BERT、本地 Mesa、固定版本的两个上游仓库及两套独立 Python。此前的重建报告记录环境、依赖和输入清单。[重建报告](../rebuild-20261203-a.md)

```bash
set -eu
: "${ENVIRONMENT:?}" "${RUN:?}" "${PRIVATE:?}"
R=libero-task0-50e-20261203-b
C="reproduction/baselines/libero_bc/runs/$R/configuration"
Q="reproduction/baselines/libero_bc/runs/$R/paired_pilot/configuration"
test ! -e "$RUN/baselines"
mkdir -p "$RUN/tools" "$RUN/jobs" "$RUN/logs" "$PRIVATE"
cp "$C/"{full50_supervisor.py,gate2_bc.py,single_task_bc.py,verify_single_task_final.py,job.sh} "$RUN/tools/"
cp "$Q/"{run_spatial_pilot.py,spatial_pilot.py,spatial_geometry.py,verify_spatial_pilot.py} "$RUN/tools/"
bash "$RUN/tools/job.sh" "$RUN" full python3 -u -B "$RUN/tools/full50_supervisor.py" libero_bc "$RUN" "$ENVIRONMENT" --experiment single-task-50
bash "$RUN/tools/job.sh" "$RUN" paired python3 -u -B "$RUN/tools/run_spatial_pilot.py" "$ENVIRONMENT" "$RUN"
```

第二个作业只依赖第 50 轮检查点。此次实际运行在第一项切入评估后并行启动。GPU 5 训练并运行 20 初态，GPU 4 使用相同最终权重完成配对诊断。原生训练入口为固定提交的 `Multitask.learn_all_tasks`，动作由原生 `BCTransformerPolicy.get_action` 产生。上游独立评估 CLI 的轮次选项止于 45，本项目使用显式路径严格加载选定的第 50 轮权重。输出字段和工作目录由薄封装管理。每轮先记录原始更新、样本数和 NLL，第 0 轮不更新参数。[原生训练源码](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/algos/multitask.py) · [原生独立评估](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/evaluate.py)

## 从原始轨迹和权重重算

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export LP_NUM_THREADS=2 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
export LD_LIBRARY_PATH="$ENVIRONMENT/envs/libero_bc/private-mesa/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
PY="$ENVIRONMENT/envs/libero_bc/bin/python"
BASE="$RUN/baselines/libero_bc"
"$PY" -B "$RUN/tools/verify_single_task_final.py" "$ENVIRONMENT" "$BASE" "$BASE/attempt-1"
"$PY" -B "$RUN/tools/verify_spatial_pilot.py" "$ENVIRONMENT" "$RUN" "$PRIVATE/geometry"
```

全量已训练权重、40 张初始相机 PNG、可重建的几何归档和目标视图保存在服务器共享盘。公开仓库中的原始更新、动作轨迹、相机校准、摘要与结果表足以复算所报告的步数、成功率、区间和读出汇总。三个初态在每种自定义目标下重复使用，全量原生评估为同任务 20 个初态、同一训练种子。

## 实例更换与首次权重

首次留存的完整 epoch 50 权重 SHA-256 为 `1c6507c43a01e1c7251de60c2ee3e739988a49f3f0f1959406e8ee1cf7ace551`。重跑使用独立工作目录，从第一个更新起写入服务器共享盘。训练数据加载器的 Unix 套接字位于节点本地临时目录。GPU 4 的两个评估请求通过同一个排他锁串行运行。令 `FIRST` 为保存首次权重的共享归档目录。

```bash
DIR=reproduction/baselines/libero_bc/runs/libero-task0-50e-20261203-a/recovery_evaluation
cp "$DIR/configuration/replay_persisted_checkpoint.py" "$RUN/tools/"
python3 -B "$RUN/tools/run_spatial_pilot.py" "$ENVIRONMENT" "$RUN" "$FIRST"
```

首次权重重评的时间上限为 1,800 秒，目录上限为 512 MiB。两次从头训练产生的所有参数及缓冲张量由本目录中的 `compare_recovered_run.py` 在 CPU 逐项比较。重新评估及重跑均使用同样的 20 个固定初态。
