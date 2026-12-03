"""Build the public tables and figures from completed, verified Gate 2 server outputs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))


def copy(source, target):
    save(target, source.read_bytes())


def log(source, target, run, envroot):
    text = source.read_text(errors="replace").replace(str(run), "${RUN}").replace(str(envroot), "${ENVIRONMENT}")
    text = text.replace(str(Path.home()), "${HOME}")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    save(target, "\n".join(line.rstrip() for line in text.splitlines()).strip() + "\n")


def sums(path):
    rows = [p for p in sorted(path.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    save(path / "SHA256SUMS", "".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " +
                                       p.relative_to(path).as_posix() + "\n" for p in rows))


def figure_gs(rows, output):
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.6), sharex=True, constrained_layout=True)
    for ax, key, label, color in zip(axes, ("PSNR", "SSIM", "LPIPS"), ("PSNR (dB)", "SSIM", "LPIPS (VGG)"),
                                      ("#22658b", "#24785a", "#b45434")):
        vals = [r[key] for r in rows]
        ax.plot(range(len(vals)), vals, marker="o", markersize=3, lw=1.2, color=color)
        ax.axhline(statistics.mean(vals), linestyle="--", color="#48545b", linewidth=1)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_title("Train · 38 held-out views at 980 × 545", loc="left")
    axes[0].text(.99, .96, "Dashed lines show scene means", transform=axes[0].transAxes,
                 ha="right", va="top", fontsize=8, bbox={"facecolor":"white", "edgecolor":"none", "alpha":.85})
    ticks = [0, 8, 16, 24, 32, 37]
    axes[-1].set_xticks(ticks, labels=[rows[i]["camera"] for i in ticks])
    axes[-1].set_xlabel("Held-out camera in the official split")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def figure_bc(rows, output):
    fig, (ax, cost) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, constrained_layout=True)
    xs = [r["update"] for r in rows]
    ax.plot(xs, [r["loss"] for r in rows], color="#22658b", lw=1.4)
    ax.set_ylabel("Training NLL")
    ax.set_title("LIBERO-Spatial · task 0 · seed 100 · batch 32", loc="left")
    cost.plot(xs, [1000*r["end_to_end_seconds"] for r in rows], color="#b45434", lw=1.2,
              label="With data loading")
    cost.plot(xs, [1000*r["observe_seconds"] for r in rows], color="#24785a", lw=1.1,
              label="Native update")
    cost.set_ylabel("Time (ms, log scale)")
    cost.set_yscale("log")
    cost.legend(frameon=False, loc="upper right")
    cost.set_xlabel("Completed optimizer update")
    for panel in (ax,cost):
        panel.grid(axis="y", alpha=.22)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    run, envroot = map(lambda s: Path(s).resolve(), sys.argv[1:])
    rep = run / "publication/reproduction"
    gs_name, bc_name = "original_3dgs", "libero_bc"
    bases = {b: rep / "baselines" / b / "runs" / run.name for b in (gs_name, bc_name)}
    gsdir, bcdir = bases[gs_name], bases[bc_name]
    gs = run / "baselines" / gs_name / "attempt-1"
    bc = run / "baselines" / bc_name / "attempt-2"
    failed = bc.parent / "attempt-1"
    for source, target, job, scripts in (
        (gs, gsdir, "gs", ("gate2_render.py", "gate2_run.py", "verify_gate2.py", "verify_pixels.py")),
        (bc, bcdir, "bc", ("gate2_bc.py", "gate2_run.py", "gate2_run_v2.py", "verify_gate2.py"))):
        for filename in ("summary.json", "cpu_verification.json"):
            copy(source / filename, target / filename)
        for attempt in sorted(source.parent.glob("attempt-*")):
            for filename in ("stdout.log", "samples.jsonl", "usage.json"):
                log(attempt / filename, target / "logs" / attempt.name / filename, run, envroot)
        for filename in scripts:
            copy(run / "tools" / filename, target / "configuration" / filename)
        (target / "figures").mkdir(parents=True, exist_ok=True)
        log(run / "logs" / ("verify_" + job + ".log"), target / "logs/cpu_verification.log", run, envroot)
    for filename in ("per_view.json", "results.json", "cfg_args"):
        copy(gs / "model" / filename, gsdir / ("configuration" if filename == "cfg_args" else "official") / filename)
    copy(gs / "camera_scores.json", gsdir / "camera_scores.json")
    copy(bc / "updates.jsonl", bcdir / "updates.jsonl")
    copy(bc / "configuration.json", bcdir / "configuration/effective.json")
    assert not (failed / "updates.jsonl").read_bytes()
    a, b, ug, ub = [read(p) for p in (gs / "summary.json", bc / "summary.json", gs / "usage.json", bc / "usage.json")]
    ag, ab = map(lambda p:read(p / "cpu_verification.json"), (gs, bc))
    assert ug["exit"] == ub["exit"] == 0 and ag["pairs"] == 38 and ab["steps_in_log"] == 100
    assert all(x["cumulative_seconds"] <= 1800 and x["disk_sampled_peak_bytes"] < 4*2**30 for x in (ug,ub))
    rows = read(gs / "camera_scores.json")
    steps = [json.loads(s) for s in (bc / "updates.jsonl").read_text().splitlines()]
    figure_gs(rows, gsdir / "figures/heldout_views.png")
    figure_bc(steps, bcdir / "figures/optimizer_updates.png")
    common = rep / "reports" / run.name
    copy(Path(__file__), common / "archive_gate2.py")
    save(common / "RUNBOOK.md", """# Gate 2 运行与复核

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
""")
    manifest = envroot / "assets/train-gate1/asset_hashes.json"
    ply = next(x for x in read(manifest)["model"]["files"] if x["member"].endswith("/point_cloud.ply"))
    prev = read(rep / "baselines/original_3dgs/runs/gate1-20261203-a/summary.json")
    previous_bc = read(rep / "baselines/libero_bc/runs/gate1-20261203-a/summary.json")
    rel = {k:v.relative_to(rep).as_posix() for k,v in bases.items()}
    g, l = rel[gs_name], rel[bc_name]
    metrics = a["metrics"]
    ms = b["median_end_to_end_seconds"] * 1000
    original_table = rep / "07_reproduction_results.csv"
    with original_table.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields, old_rows = reader.fieldnames, [row for row in reader if row["run_id"] != run.name]
    new = []
    base_g = {"baseline": gs_name, "run_id": run.name, "source_commit": a["source_commit"],
              "dataset_revision": "asset_manifest_sha256:" + hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "suite": "Tanks & Temples", "task_or_scene": "Train", "split": "upstream LLFF hold 8",
              "seed": 0, "checkpoint_sha256": ply["sha256"], "locally_trained_steps": 0, "resolution": "980x545x3",
              "gaussian_count": prev["gaussian_count"], "persistent_bytes": prev["gaussian_parameter_bytes"],
              "hardware":"physical GPU 4 / RTX 5090"}
    for key, unit in (("PSNR","dB"),("SSIM","score"),("LPIPS","VGG distance")):
        for r in rows:
            new.append({**base_g, "view_or_init_id": r["camera"], "cameras":1, "metric":key, "unit":unit,
                        "value":r[key], "evidence_path":g + "/camera_scores.json"})
        new.append({**base_g, "view_or_init_id":"all 38", "cameras":38, "metric":key, "unit":unit,
                    "value":metrics[key]["official_mean"], "uncertainty":"fixed scene census; distribution in summary.json",
                    "evidence_path":g + "/summary.json"})
    base_b = {"baseline":bc_name,"run_id":run.name,"source_commit":b["source_commit"],
              "dataset_revision":"f13aa24a3da8c43c7225569f28c562979fa0e35a","suite":"LIBERO-Spatial",
              "task_or_scene":"order 0 / task 0","split":"one task training demonstrations, cost calibration",
              "seed":100,"locally_trained_steps":100,"cameras":2,"resolution":"128x128 RGB each",
              "checkpoint_sha256":b["checkpoint_sha256"],"hardware":"physical GPU 5 / RTX 5090",
              "evidence_path":l + "/summary.json"}
    for metric, unit in (("optimizer_loop_seconds","s"),("median_observe_seconds","s"),("median_end_to_end_seconds","s"),
                         ("peak_torch_allocated_mib","MiB"),("peak_torch_reserved_mib","MiB"),("loss_mean","training NLL")):
        new.append({**base_b,"metric":metric,"value":b[metric],"unit":unit})
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader(); writer.writerows(old_rows + new)
    save(original_table, buf.getvalue())
    assert len(new) == 123 and len(old_rows) >= 42
    minutes = b["batches_in_complete_epoch"] * 50 * b["mean_end_to_end_seconds"] / 60
    report = f"""# Gate 2 复现结果

两项获批实验使用已经验收的独立环境及固定输入。3DGS 完成 Train 单场景全部留出视角的渲染评估。LIBERO BC 完成单任务训练成本标定，闭环任务成功率待测。

| 项目 | 已验证结果 | 范围 |
|---|---|---|
| 原始 3DGS，物理 GPU 4 | PSNR {metrics['PSNR']['official_mean']:.6f} dB，SSIM {metrics['SSIM']['official_mean']:.7f}，VGG LPIPS {metrics['LPIPS']['official_mean']:.7f} | 作者的 Train 30K 检查点，{prev['gaussian_count']:,} 个高斯，301 个相机中的全部 38 个留出视角，980 × 545 |
| LIBERO BC，物理 GPU 5 | 100 次 AdamW 更新，3,200 个序列样本。每步端到端中位数 {ms:.2f} ms，原生 observe 中位数 {b['median_observe_seconds']*1000:.2f} ms，PyTorch 峰值分配 {b['peak_torch_allocated_mib']:.1f} MiB | LIBERO-Spatial 顺序 0、任务 0，50 条真实演示，5,068 个窗口，batch 32、窗口长 10、种子 100 |

## 3DGS 单场景评估

固定源码的 `render.py` 按 `--iteration 30000 --skip_train --eval -r 1 --data_device cpu` 运行，随后由 `metrics.py` 对保存的 RGB PNG 计算指标。作者旧配置缺少当前入口的两个字段，运行目录中的配置按当前源码默认值补入空深度目录与关闭曝光实验模式。核对了所有留出相机、38 对图像的哈希、分辨率及参考图与原始 JPEG 解码像素的一致性。CPU float64 独立复算相对官方实现的最大绝对差为 PSNR {ag['max_abs_psnr_delta_db']:.8f} dB、SSIM {ag['max_abs_ssim_delta']:.8f}。VGG LPIPS 取自官方逐图输出，三项均值均已从逐图值复算。[逐视角结果](../{g}/camera_scores.json) · [CPU 复核](../{g}/cpu_verification.json) · [官方输出](../{g}/official/results.json)

视角间标准差为 PSNR {metrics['PSNR']['view_sd']:.3f} dB、SSIM {metrics['SSIM']['view_sd']:.4f}、LPIPS {metrics['LPIPS']['view_sd']:.4f}。38 个视角是该场景留出集合的全体，相邻相机相关。这些离散度描述视角差异，跨场景推断需要更多场景。[统计口径](../{g}/summary.json)

![38 个留出视角的几何渲染指标，虚线为场景均值](../{g}/figures/heldout_views.png)

## LIBERO 单任务训练成本

沿用上游 SequenceVLDataset、RandomSampler、BCTransformerPolicy 和 Multitask.observe。数据来自一个任务，标定从相同种子的随机动作权重开始，跳过第 0 轮评估，执行当前训练轮的前 100 批。学习率 0.0001，梯度范数上限 100。逐步日志、优化器钩子、Adam 的内部步计数均为 100。训练前后参数哈希不同，保存的 checkpoint 已在 CPU 用原生模型严格加载，全部 {ab['finite_trainable_parameters']:,} 个可训练参数有限且哈希与训练末态匹配。[逐步记录](../{l}/updates.jsonl) · [训练配置](../{l}/configuration/effective.json) · [回载证明](../{l}/cpu_verification.json)

优化器循环共 {b['optimizer_loop_seconds']:.3f} 秒，平均每步 {b['mean_end_to_end_seconds']*1000:.2f} ms。训练集上的连续动作负对数似然首批为 {b['loss_first']:.4f}，末批为 {b['loss_last']:.4f}。不同批次的损失及单种子耗时用于诊断，本次闭环评估回合数为 0。[汇总与 checkpoint 哈希](../{l}/summary.json)

![100 个优化器更新的训练负对数似然与耗时](../{l}/figures/optimizer_updates.png)

## 资源、失败与后续决策

3DGS 进程窗口 {ug['elapsed_seconds']:.2f} 秒，渲染及指标各用 {a['stages'][0]['seconds']:.2f} 和 {a['stages'][1]['seconds']:.2f} 秒，GPU 4 设备显存采样峰值 {ug['device_sampled_peak_used_mib']:,} MiB。LIBERO 第一次尝试因 Unix 套接字路径过长在首批之前退出，更新数为 0。修正临时目录路径后，成功尝试用时 {ub['elapsed_seconds']:.2f} 秒，两次合计 {ub['cumulative_seconds']:.2f} 秒，GPU 5 成功尝试的设备显存采样峰值 {ub['device_sampled_peak_used_mib']:,} MiB。两项均在各自 1,800 秒预算内，基线工作目录的采样峰值分别为 {ug['disk_sampled_peak_bytes']/2**20:.1f} 和 {ub['disk_sampled_peak_bytes']/2**20:.1f} MiB。原始 PNG 和训练权重另存服务器个人共享盘。[GPU 4 资源记录](../{g}/logs/attempt-1/usage.json) · [GPU 5 两次尝试](../{l}/logs)

原始 3DGS 的等级为 R2，本次覆盖单个场景。LIBERO 已通过 R1 原生闭环烟测并完成本次训练标定，训练后闭环表现尚未测量。几何渲染和策略训练成本属于不同任务，当前证据未检验固定字节预算下的决策收益。对本次同一任务的 159 批 × 50 轮，用所测平均步时线性估算，纯更新耗时约 {minutes:.1f} 分钟，额外的初始评估、仿真和保存时间须单计。Gate 1 技术回合的平均耗时为 {previous_bc['episode_wall_seconds_mean']:.1f} 秒，训练后策略的回合耗时仍待测量。下一步可在相同的三个固定初态上评估这份 100 步 checkpoint，并与已归档的随机初始化结果逐初态核对。单任务或十任务完整训练、任务切换及写入策略对照均需另行确定预算。[Gate 1 参考](../baselines/libero_bc/runs/gate1-20261203-a/summary.json)
"""
    save(rep / "reports" / (run.name + ".md"), report)
    for filename, heading in (("07_reproduction_report.md","Gate 2 结果"),("reproduction_status.md","Gate 2 已完成的两项实验")):
        p = rep / filename
        prior_text = p.read_text()
        ref = "reports/" + run.name + ".md"
        if ref not in prior_text:
            line = "3DGS 已完成 Train 的 38 视角原分辨率评估。LIBERO BC 已完成单任务 100 次优化器更新与 CPU 权重回载。训练后闭环成功率待测。"
            if filename == "07_reproduction_report.md":
                save(p, "# 基线复现结果\n\n## " + heading + "\n\n" + line + "[完整报告](" + ref + ")\n\n" +
                     prior_text.replace("# Gate 1 复现结果","## Gate 1 复现结果",1))
            else:
                top, sep, tail = prior_text.partition("\n")
                save(p, top+"\n\n## "+heading+"\n\n"+line+"[完整报告]("+ref+")\n\n"+tail.lstrip("\n"))
    for d in (gsdir, bcdir, common):
        sums(d)
    print("verified and archived",len(rows),"views,",len(steps),"updates,",len(new),"new CSV rows")


if __name__ == "__main__":
    main()
