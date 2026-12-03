"""Build the stage-D/E tables directly from the two verified server runs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


PARENT = "2fe81b079177e9831761d1177fe9f5dbe67fa6f5"
DEMO_REV = "f13aa24a3da8c43c7225569f28c562979fa0e35a"


def read(p):
    return json.loads(p.read_text())


def line_records(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def obj(p, value):
    write(p,json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def copy(a,b):
    b.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(a,b)


def scrub(a,b,run,env):
    text = a.read_text(errors="replace").replace(str(run),"${RUN}").replace(str(env),"${ENVIRONMENT}").replace(str(Path.home()),"${HOME}")
    write(b,text)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sums(root):
    write(root/"SHA256SUMS","".join(digest(p)+"  "+p.relative_to(root).as_posix()+"\n" for p in sorted(root.rglob("*")) if p.is_file() and p.name!="SHA256SUMS"))


def figures(bc,eps,epochs,pilot,groups):
    out=bc/"figures"
    out.mkdir(exist_ok=True)
    fig,(left,right)=plt.subplots(1,2,figsize=(10,3.9),constrained_layout=True)
    left.plot([e["epoch"] for e in epochs],[e["native_mean_batch_loss"] for e in epochs],color="#146686")
    left.set(xlabel="Epoch",ylabel="Mean batch training NLL",title="Task 0 · seed 100")
    colors=["#188066" if e["native_done"] else "#b84e35" for e in eps]
    right.bar([e["init_state"] for e in eps],[e["steps"] for e in eps],color=colors)
    right.set(xlabel="Official initial-state index",ylabel="Control steps",title="Green = success · red = horizon",ylim=(0,625))
    right.set_xticks([0,4,8,12,16,19])
    for a in (left,right):a.grid(axis="y",alpha=.2)
    fig.savefig(out/"training_and_rollouts.png",dpi=165)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.8),constrained_layout=True)
    for j,shift in enumerate((0.,.03)):
        for kind,color in (("points","#206691"),("gaussian","#b95c31")):
            d=[r for r in groups if r["match"]=="bytes" and r["agentview_shift_m"]==shift and r["kind"]==kind]
            ax[j].plot([r["bytes"]/1024 for r in d],[r["mean_action_l2"] for r in d],marker="o",label=kind,color=color)
        ax[j].set(xlabel="Serialized archive (KiB)",ylabel="Mean action L2 from full RGB",title="Original camera" if j==0 else "Front camera shifted 3 cm")
        ax[j].set_xticks([5,10,20]);ax[j].grid(axis="y",alpha=.2);ax[j].legend(frameon=False)
    fig.savefig(pilot/"matched_readouts.png",dpi=165)
    plt.close(fig)


def append_intro(path,title,body):
    old = path.read_text()
    if title in old:return
    first, _sep, rest = old.partition("\n")
    write(path,first+"\n\n## "+title+"\n\n"+body+"\n\n"+rest.lstrip("\n"))


def main():
    run,env,shared=(Path(p).resolve() for p in sys.argv[1:])
    repo=run/"publication"
    rep=repo/"reproduction"
    name=run.name
    base=run/"baselines/libero_bc"
    a=base/"attempt-1"
    done=read(a/"complete.json")
    tr,ev=base/done["training"],base/done["evaluation"]
    train,evals=read(tr/"training.json"),read(ev/"evaluation.json")
    ver=read(a/"cpu_verification.json")
    u=read(a/"usage.json")
    assert u["exit"]==0 and u["cumulative_seconds"]<=5400 and u["disk_sampled_peak_bytes"]<2*2**30
    pilot=run/"spatial-pilot"
    sp,sv,groups=read(pilot/"summary.json"),read(pilot/"cpu_verification.json"),read(pilot/"aggregate.json")
    pu=[read(p) for p in sorted(pilot.glob("usage-*.json"))]
    assert pu[-1]["exit"]==0 and pu[-1]["cumulative_seconds"]<=5400 and max(p["sampled_peak_directory_bytes"] for p in pu)<2**30
    assert sp["checkpoint_sha256"]==train["checkpoint_sha256"]==evals["checkpoint_sha256"]
    bc=rep/"baselines/libero_bc/runs"/name
    geom={k:rep/("baselines/"+folder+"/runs")/name for k,folder in (("points","points"),("gaussian","static_gaussian"))}
    paired=bc/"paired_pilot";common=rep/"reports"/name
    for path in (bc,paired,common,*geom.values()):path.mkdir(parents=True,exist_ok=True)
    for f in ("training.json","updates.jsonl","epochs.jsonl","configuration.json"):
        copy(tr/f,bc/("training" if f!="configuration.json" else "configuration")/f)
    copy(ev/"evaluation.json",bc/"evaluation/summary.json")
    scrub(ev/"run.json",bc/"evaluation/native_run.json",run,env)
    copy(a/"cpu_verification.json",bc/"cpu_verification.json")
    for p in sorted(base.glob("attempt-*")):
        for f in ("stdout.log","samples.jsonl","usage.json"):
            scrub(p/f,bc/"logs"/p.name/f,run,env)
    copy(run/"tools/full50_supervisor.py",bc/"configuration/full50_supervisor.py")
    for f in ("single_task_bc.py","gate2_bc.py","verify_single_task_final.py","job.sh"):
        copy(run/"tools"/f,bc/"configuration"/f)
    for ep in evals["episodes"]:
        prefix="init_"+str(ep["init_state"])
        orig=base/ep["evidence_directory"]/prefix
        for f in ("steps.jsonl","cameras.json"):copy(orig/f,bc/"evaluation"/prefix/f)
        for f in orig.glob("*.png"):copy(f,shared/"private/libero_bc/initial_cameras"/prefix/f.name)
    ck=tr/train["checkpoint_filename"]
    backed=shared/"private/libero_bc"/ck.name
    copy(ck,backed)
    assert digest(backed)==train["checkpoint_sha256"] and backed.stat().st_size==train["checkpoint_bytes"]
    obj(bc/"checkpoint_manifest.json",{"filename":ck.name,"bytes":ck.stat().st_size,"sha256":digest(ck),
        "server_path_relative_to_run_archive":"private/libero_bc/"+ck.name,"epoch":50,"model_initialization":"fresh native seed 100"})
    for f in ("summary.json","cpu_verification.json","aggregate.json","alternate_target.diff","spatial_goal_audit.json"):
        copy(pilot/f,paired/f)
    for p in sorted(pilot.glob("init_*_?.json")):
        row=read(p)
        copy(p,paired/p.name)
        copy(pilot/row["trace"],paired/row["trace"])
    for glob in ("samples-*.jsonl","usage-*.json","stdout-*.log"):
        for p in sorted(pilot.glob(glob)):scrub(p,paired/"logs"/p.name,run,env)
    scrub(run/"probe-smoke/check.log",paired/"logs/renderer_smoke.log",run,env)
    copy(run/"tools/spatial_paired_pilot.md",paired/"registered_protocol.md")
    for f in ("run_spatial_pilot.py","spatial_geometry.py","spatial_pilot.py","verify_spatial_pilot.py"):
        copy(run/"tools"/f,paired/"configuration"/f)
    if (run/"tools/smoke_spatial_pilot.py").exists():
        copy(run/"tools/smoke_spatial_pilot.py",paired/"configuration/smoke_spatial_pilot.py")
    rows=[r for i in range(3) for r in read(pilot/("probe_"+str(i)+".json"))]
    for kind,target in geom.items():
        sub=[r for r in rows if r["kind"]==kind]
        write(target/"probes.jsonl","".join(json.dumps(r,allow_nan=False)+"\n" for r in sub))
        obj(target/"aggregate.json",[r for r in groups if r["kind"]==kind])
        write(target/"README.md",("# RGB-D 点读出" if kind=="points" else "# 各向同性 RGB-D Gaussian 读出")+
              "\n\n从相同 LIBERO 前缀采样，固定动作头使用两张 128×128 图像。实际序列化字节、对应预算、校准视角及逐次动作见本目录。"
              "[配对实验与源码](../../../libero_bc/runs/"+name+"/paired_pilot/registered_protocol.md)\n")
    epochs=line_records(tr/"epochs.jsonl")
    figures(bc,evals["episodes"],epochs,paired,groups)
    parent_bytes=subprocess.check_output(["git","-C",str(repo),"show",PARENT+":reproduction/07_reproduction_results.csv"])
    old=list(csv.DictReader(io.StringIO(parent_bytes.decode())))
    assert len(old)==165
    fields=list(old[0])
    add=[]
    def metric(label,val,unit,path,**extra):
        row=dict(baseline="libero_bc",run_id=name,source_commit=train["source_commit"],dataset_revision=DEMO_REV,
           suite="LIBERO-Spatial",task_or_scene=train["task"],split="order 0, task 0",seed=100,
           checkpoint_sha256=train["checkpoint_sha256"],locally_trained_steps=7950,cameras=2,resolution="128x128x3",
           hardware="RTX 5090 physical 5",metric=label,value=val,unit=unit,evidence_path=path.relative_to(rep).as_posix())
        row.update(extra);add.append(row)
    for e in epochs:
        metric("epoch_native_mean_batch_nll",e["native_mean_batch_loss"],"continuous-action NLL",bc/"training/epochs.jsonl",
               repeat_id="epoch-"+str(e["epoch"]),locally_trained_steps=e["cumulative_updates"],wall_seconds=e["first_batch_ready_to_last_update_seconds"])
    for e in evals["episodes"]:
        metric("task_completion",int(e["native_done"]),"binary",bc/"evaluation"/("init_"+str(e["init_state"]))/"steps.jsonl",
               view_or_init_id=e["init_state"],seed=e["seed"],wall_seconds=e["wall_seconds"],termination_reason=e["termination"])
    ci=evals["wilson_95_descriptive"]
    metric("success_fraction",evals["success_rate"],"fraction",bc/"evaluation/summary.json",uncertainty=f"Wilson 95% [{ci[0]:.6f}, {ci[1]:.6f}], fixed states")
    for i in range(3):
        for goal in ("A","B"):
            file=paired/("init_"+str(i)+"_"+goal+".json");r=read(file)
            metric("paired_full_input_success",int(r["success"]),"binary",file,hardware="RTX 5090 physical 4",view_or_init_id=i,seed=r["seed"],
                   repeat_id="goal-"+goal,split="paired same-prefix custom task",wall_seconds=r["wall_seconds"],termination_reason=r["termination"])
    for r in groups:
        kind=r["kind"]
        metric("action_l2_from_paired_full_rgb",r["mean_action_l2"],"7D action norm",geom[kind]/"aggregate.json",
               baseline="points" if kind=="points" else "static_gaussian",hardware="RTX 5090 physical 4",persistent_bytes=r["bytes"],
               gaussian_count=r["count"] if kind=="gaussian" else "",split="three prefixes and two goals, one forward per condition",
               repeat_id=f"{r['match']}/{r['scale']}/shift-{r['agentview_shift_m']}m",uncertainty="descriptive paired mean")
    first_public=None
    replay_folders=sorted((run/"original-checkpoint-replay").glob("session-*/evaluation/verification.json"))
    if replay_folders:
        orig=replay_folders[-1].parent
        orig_summary=read(orig/"verification.json")
        native_replay=read(orig/"run.json")
        first_name=read(run/"repeat_comparison.json")["first_run"]
        first_public=rep/"baselines/libero_bc/runs"/first_name
        dest_replay=first_public/"recovery_evaluation"
        assert orig_summary["trials"]==20 and native_replay["state"]=="complete"
        for p in orig.parent.parent.glob("usage-*.json"):
            copy(p,dest_replay/"logs"/p.name)
        for p in list(orig.parent.parent.glob("samples-*.jsonl"))+list(orig.parent.parent.glob("stdout-*.log")):
            scrub(p,dest_replay/"logs"/p.name,run,env)
        scrub(orig/"run.json",dest_replay/"native_run.json",run,env)
        copy(orig/"verification.json",dest_replay/"verification.json")
        copy(run/"tools/replay_persisted_checkpoint.py",dest_replay/"configuration/replay_persisted_checkpoint.py")
        copy(run/"tools/run_spatial_pilot.py",dest_replay/"configuration/gpu4_supervisor.py")
        for ep in native_replay["episodes"]:
            key="init_"+str(ep["init_state"])
            for f in ("steps.jsonl","cameras.json"):
                copy(orig/key/f,dest_replay/key/f)
            metric("retained_checkpoint_task_completion",int(ep["native_done"]),"binary",dest_replay/key/"steps.jsonl",
                   run_id=first_name+"-replay",checkpoint_sha256=orig_summary["checkpoint_sha256"],hardware="RTX 5090 physical 4",
                   view_or_init_id=ep["init_state"],seed=ep["seed"],wall_seconds=ep["wall_seconds"],termination_reason=ep["termination"],
                   uncertainty="paired re-evaluation of the same fixed states")
        metric("retained_checkpoint_success_fraction",orig_summary["success_rate"],"fraction",dest_replay/"verification.json",
               run_id=first_name+"-replay",checkpoint_sha256=orig_summary["checkpoint_sha256"],hardware="RTX 5090 physical 4",
               uncertainty="descriptive Wilson 95% "+str(orig_summary["descriptive_wilson_95"]))
    out=io.StringIO(newline="");writer=csv.DictWriter(out,fields,lineterminator="\n");writer.writerows(add)
    dest=rep/"07_reproduction_results.csv"
    dest.write_bytes(parent_bytes+(b"" if parent_bytes.endswith(b"\n") else b"\n")+out.getvalue().encode())
    assert len(list(csv.DictReader(dest.open())))==len(old)+len(add)
    total=len(old)+len(add)
    report(rep,name,train,evals,ver,u,sp,sv,pu,groups,total)
    if (run/"repeat_comparison.json").exists():
        repeat=read(run/"repeat_comparison.json")
        copy(run/"repeat_comparison.json",common/"repeat_comparison.json")
        compare_text=(
            f"首次运行的权重和 86 项私有文件在实例更换后通过校验。前一次完整作业的逐步日志未从原实例恢复。"
            f"本次从种子 100 重新训练，日志和结果从第一步起写入个人共享盘。两次权重文件的 SHA-256 分别是 "
            f"`{repeat['first_checkpoint_sha256']}` 和 `{repeat['repeat_checkpoint_sha256']}`。"
            f"CPU 比较了 {repeat['state_dict_tensors_compared']} 个参数和缓冲张量，其中 {len(repeat['tensor_differences'])} 个有差异。"
            f"40 张原生初态相机 PNG 中 {repeat['initial_camera_files_byte_identical']} 张逐字节相同，"
            f"27 个序列化几何归档中 {repeat['serialized_geometry_banks_byte_identical']} 个逐字节相同。"
            f"首次原生评估成功 16/20，本次 {evals['successes']}/20。两次使用同一批固定初态，分母为 20。"
            f"[逐项比较]({name}/repeat_comparison.json) · [首次现场记录](libero_task0_50e_first_run.md)"
        )
        append_intro(rep/"reports"/(name+".md"),"实例更换后的独立重跑",compare_text)
    if first_public:
        usage=read(sorted((dest_replay/"logs").glob("usage-*.json"))[-1])
        assert usage["exit"]==0 and usage["cumulative_seconds"]<=1800
        text=(f"另在 GPU 4 直接严格加载首次留存的权重，重新执行全部 20 个原生初态，"
              f"成功 {orig_summary['successes']}/20，共 {orig_summary['steps']:,} 步，达到时限的初态为 {orig_summary['horizon_indices']}。"
              f"共有 {orig_summary['initial_pngs_identical_to_first_run']}/40 张初始图像与首次运行的持久副本逐字节一致。"
              f"本次额外复核用时 {usage['cumulative_seconds']:.1f} 秒，每个动作向量与终止标志均有原始日志。"
              f"[原权重重评轨迹](../{dest_replay.relative_to(rep).as_posix()}) · [原始几何覆盖率](retained_geometry_readouts.md)")
        append_intro(rep/"reports"/(name+".md"),"首次权重的直接重评",text)
    run_link="reports/"+name+".md"
    append_intro(rep/"01_locked_baseline_matrix.md","实际执行范围",
        "原生几何和策略分别达到单场景 R2 与单任务 R3。同前缀的 XYZRGB 点和各向同性 RGB-D Gaussian 已完成三档预算读出。"
        "阶段 E 的完整输入双目标闭环用于检查控制器适用性。[实测范围]("+run_link+")")
    append_intro(rep/"04_environment_and_hardware.md","已运行环境",
        "两张物理 RTX 5090 可按实验调度。策略在锁定的 Python 3.10.16、torch 2.7.1+cu128 上训练，"
        "OSMesa/llvmpipe 负责双相机仿真，独立的 3DGS 环境与作者 30K 权重已完成单场景评估。[显存与耗时]("+run_link+")")
    append_intro(rep/"05_data_and_checkpoint_plan.md","已获得的权重与数据",
        "单任务官方 HDF5、固定 BERT、50 轮原生动作权重均完成校验。单任务权重和输出图像保存在私有共享目录。"
        "[权重指纹](baselines/libero_bc/runs/"+name+"/checkpoint_manifest.json)")
    append_intro(rep/"02_benchmark_and_backbone_lock.md","锁定配置的实测结果",
        f"原生 BC-Transformer 在官方 task 0 的 20 个初态中成功 {evals['successes']} 个。两个目标和视角变化另有登记。[结果]("+run_link+")")
    append_intro(rep/"03_repository_audit.md","已验证的复现等级",
        "原始 3DGS 的官方检查点、渲染和指标达到 Train 单场景 R2。LIBERO 的原生从头训练、严格回载和闭环评估达到 task 0 的 R3。[实测报告]("+run_link+")")
    append_intro(rep/"06_smoke_test_report.md","烟测后的完整子集复现",
        "官方 Train 留出视角和 LIBERO 单任务固定初态已完成。配对实验的相机校验、真实字节与新视角烟测均有记录。[阶段报告]("+run_link+")")
    matrix=rep/"baseline_matrix.csv"
    with matrix.open(newline="") as inf:
        reader=csv.DictReader(inf); names=reader.fieldnames; entries=list(reader)
    states={"original_3dgs":"R2; full 38-view Train split at original size","libero_bc":"R3; native 50 epochs and 20 states on task 0",
            "rgb":"frozen full-input native task 0 and paired custom goals","rgbd":"shared calibrated input to both 3D controls; no direct depth policy score",
            "points":"completed matched-budget single-action probes","static_gaussian":"completed analytic RGB-D isotropic Gaussian probes"}
    for entry in entries:
        if entry["id"] in states:entry["status"]=states[entry["id"]]
    with matrix.open("w",newline="") as out:
        writer=csv.DictWriter(out,names,lineterminator="\n");writer.writeheader();writer.writerows(entries)
    inventory=rep/"05_data_and_checkpoint_manifest.csv"
    with inventory.open(newline="") as inf:
        reader=csv.DictReader(inf);names=reader.fieldnames;assets=list(reader)
    for asset,sha,size,origin in [("task0_epoch50_"+name,train["checkpoint_sha256"],train["checkpoint_bytes"],name)] + (
            [("task0_epoch50_"+first_name,orig_summary["checkpoint_sha256"],21640542,first_name)] if first_public else []):
        if not any(x["asset"]==asset for x in assets):
            assets.append(dict(baseline="libero_bc",asset=asset,official_url="",revision_or_member=origin+"/private/libero_bc/multitask_model_ep50.pth",
                selected_uncompressed_bytes=size,checksum_type="SHA-256",upstream_checksum=sha,
                purpose="experiment-generated native epoch-50 policy; same 20 fixed resets",state="verified on server shared storage"))
    with inventory.open("w",newline="") as out:
        writer=csv.DictWriter(out,names,lineterminator="\n");writer.writeheader();writer.writerows(assets)
    if (common/"recovery_hardware.json").is_file():
        append_intro(rep/"reproduction_status.md","资源与复核入口",
            f"最近的公开检出校验命令为 `python3 reproduction/reports/{name}/verify_publication.py CHECKOUT {name}`。"
            f"训练和两组闭环使用独立的 LIBERO 环境，原生 20 初态使用物理 GPU 5，原权重复测和双目标诊断在 GPU 4 串行。"
            f"用户已授权两卡灵活调度。具体设备、磁盘与资源实占见[当前实例清单](reports/{name}/recovery_hardware.json)"
            f"和[运行报告]({run_link})。")
    copy(Path(__file__),common/"archive_single_task.py")
    for folder in (bc,*geom.values(),common):sums(folder)
    if first_public:
        for folder in (first_public,rep/"baselines/points/runs"/first_name,rep/"baselines/static_gaussian/runs"/first_name):
            sums(folder)
    sums(shared/"private")
    print("Archived",len(add),"new rows;",total,"combined rows; checkpoint",digest(backed))


def report(rep,name,t,e,v,u,s,sv,pu,groups,total):
    bc="baselines/libero_bc/runs/"+name
    interval=e["wilson_95_descriptive"]
    native=e["successes"]; wins=s["goals"]
    short=f"原始 3DGS 达到单场景 R2。LIBERO BC 在单任务达到 R3；训练 50 轮，20 个固定初态成功 {native} 个。"
    link="reports/"+name+".md"
    decision=("继续中等预算的闭环表示对照" if s["closed_loop_representation_gate_passed"] else
              "PIVOT。先补足两个目标的全输入控制，再检验饱和后的记忆写入")
    text=f"""# 第二阶段基线复现报告

{short} 两项实测使用各自官方原生输入。阶段 E 在同一个 LIBERO 物理状态上另做了等预算读出和双目标闭环。

| 基线 | 实测 | 可支持的结论 |
|---|---|---|
| 原始 3DGS，作者 30K | Train 的全部 38 个留出相机，980×545，1,026,508 个 Gaussian；PSNR 21.7870 dB，SSIM 0.80765，VGG LPIPS 0.21430 | 单场景完整渲染与评估 R2。论文覆盖多个场景 |
| LIBERO BC，seed 100 | Task 0 上 {native}/20，{100*e['success_rate']:.1f}%（描述性 Wilson 95% 区间 {100*interval[0]:.1f}%–{100*interval[1]:.1f}%） | 单任务训练和闭环评估 R3，覆盖官方顺序 0 的前 20 个固定初态 |

原论文的比较口径分别为 Tanks & Temples 整组 30K 的 23.14 dB、0.841、0.183，以及 LIBERO-Spatial 整套 MTL ResNet-T 的 AUC 0.83 ± 0.00。此处一个场景和单任务成功比例分别解释。两条独立基线均未达到整篇主结果 R4。[3DGS 原论文](https://arxiv.org/abs/2308.04079) · [LIBERO 原论文](https://arxiv.org/abs/2306.03310) · [几何逐视角报告](gate2-20261203-a.md)

## 单任务训练与评估

输入为 50 条官方演示、5,068 个长度 10 的序列窗口。模型从种子 100 重新初始化。第 0 轮只做前向，随后原生 AdamW 运行 {t['updates']:,} 次，处理 {t['examples_processed']:,} 个序列样本。每轮有 158 批 32 个样本及最后一批 12 个样本。第 1、50 轮的平均批 NLL 分别为 {t['first_epoch_mean_batch_loss']:.4f}、{t['final_epoch_mean_batch_loss']:.4f}。CPU 从逐步记录重算 50 个轮均值、核对余弦学习率，并严格回载全部 {v['training']['finite_trainable_parameters']:,} 个可训练参数。[训练配置](../{bc}/configuration/configuration.json) · [逐步记录](../{bc}/training/updates.jsonl) · [CPU 复核](../{bc}/cpu_verification.json)

权重在观察成功率以前选定为第 50 轮。完整 checkpoint SHA-256 为 `{t['checkpoint_sha256']}`。固定两路 128×128 RGB 加关节和夹爪，20 Hz，7 维动作，单回合上限 600 步。20 个初态各一次，共 {e['total_steps']:,} 个控制步，{20-native} 个回合到达时限。每个回合使用 100 加初态索引的种子，顺序软件渲染。CPU 从所有动作重算 20 个摘要，核对了 40 张初始图像的像素摘要。平均每回合 {e['episode_wall_seconds_mean']:.2f} 秒。单封闭回合使用冻结最终权重，跨权重种子的方差尚未测量。[初态与轨迹](../{bc}/evaluation) · [权重清单](../{bc}/checkpoint_manifest.json)

![单任务逐轮损失与二十个初态的终止步数](../{bc}/figures/training_and_rollouts.png)

训练在物理 GPU 5 用时 {t['native_loop_wall_seconds']:.2f} 秒，PyTorch 峰值分配 {t['peak_torch_allocated_mib']:.1f} MiB。含评估的总作业窗口 {u['cumulative_seconds']:.1f} 秒，物理设备采样峰值 {u['device_sampled_peak_used_mib']:,} MiB，目录采样峰值 {u['disk_sampled_peak_bytes']/2**20:.1f} MiB。CPU 使用 OSMesa/llvmpipe，设备采样与张量分配对应不同量。仿真中策略前向耗时中位数 {v['evaluation']['median_forward_ms']:.2f} ms，第 95 百分位 {v['evaluation']['p95_forward_ms']:.2f} ms。[设备和进程记录](../{bc}/logs/attempt-1/usage.json)

## 同前缀目标切换与几何预算

官方 Spatial 十个任务文件里的成功谓词都指定第一个黑碗。本项目在同一物理场景保留两只碗，分别评估盘与小模具之间的碗 A、以及小模具旁边的碗 B。B 的指令取自相邻官方任务，自定义谓词指定第二个物体。三个固定初态的两分支逐一比对了三次前缀物理状态、双目 RGB 与深度哈希。A 成功 {len(wins['A'])}/3，成功初态 {wins['A']}；B 成功 {len(wins['B'])}/3，成功初态 {wins['B']}。两分支记录两个物体谓词，{sum(x['other_goal_ever_satisfied'] for x in sv['failures'])} 个超时回合曾满足另一个目标谓词。单任务训练只包含 A，且三条前缀不足以推断新目标总体可达性。[预登记](../{bc}/paired_pilot/registered_protocol.md) · [原生任务源](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/bddl_files/libero_spatial) · [逐步判据和差异](../{bc}/paired_pilot)

等字节 5、10、20 KiB 和等数量 256、512、1,024 两套对照共享前缀 RGB-D、校准、抽样顺序、128×128 双视图和冻结策略。点使用 16 字节，包含半径的各向同性 Gaussian 使用 20 字节。每次探针清空策略历史，同一读出条件的完整 RGB/几何输入使用相同的采样种子。重复实测了原视角和前视相机平移 3 cm 后的视角。CPU 从原生状态重建 27 个序列化归档并核对 {sv['recomputed_rgb_readouts']} 个单视图读出的像素误差与覆盖率。行动 L2 是相对完整 RGB 所预测动作的差异；两个目标读取同一归档，独立前缀数仍为三。[点记录](../baselines/points/runs/{name}/probes.jsonl) · [Gaussian 记录](../baselines/static_gaussian/runs/{name}/probes.jsonl)

| 归档预算 | 点 / Gaussian 数量 | 原视角动作 L2，点 / Gaussian | 平移后动作 L2，点 / Gaussian |
|---|---|---|---|
"""
    for scale in (256,512,1024):
        selected={(x["kind"],x["agentview_shift_m"]):x for x in groups if x["match"]=="bytes" and x["scale"]==scale}
        p,g=selected["points",0],selected["gaussian",0]
        text+=f"| {p['bytes']//1024} KiB | {p['count']} / {g['count']} | {p['mean_action_l2']:.4f} / {g['mean_action_l2']:.4f} | {selected['points',.03]['mean_action_l2']:.4f} / {selected['gaussian',.03]['mean_action_l2']:.4f} |\n"
    text+=f"""
![三档等字节预算下单步动作与完整 RGB 的距离](../{bc}/paired_pilot/matched_readouts.png)

该读出使用解析生成的静态 RGB-D Gaussian，覆盖与绘制核也随表示变化。实验可复查冻结策略的输入敏感度，尚无法分离几何参数化和读出器各自的贡献。原生策略一直使用 RGB 与本体，诊断的度量深度供所有几何方法共享。三个短前缀用五个零动作构成，缺少持续到达的新控制证据。GPU 4 的双目标作业累计 {pu[-1]['cumulative_seconds']:.1f} 秒，设备显存采样峰值 {max(x['sampled_peak_device_mib'] for x in pu):,} MiB。[CPU 检验](../{bc}/paired_pilot/cpu_verification.json) · [两种匹配方式全表](../{bc}/paired_pilot/aggregate.json)

## 研究决策与剩余实验

**{decision}。** 当前实测提供了可用的单任务 RGB 策略和同前缀几何读出。证据尚不能证明任务感知 Gaussian 写入提高闭环成功。下一项实现是同场景两目标的演示与控制器正对照，逐初态验证两个目标均可达，再使关键线索在预算饱和之后出现。最小主实验在相同实际字节、共同可见历史和固定动作头下比较停写、FIFO、当前动作敏感度及远期决策效用写入。达到全历史成功、删除破坏、恢复挽救三个检查后，再扩展训练种子和独立前缀。

LangSplat 需要逐场景语言特征与对应权重，ManiGaussian 使用 RLBench，OpenVLA 将改变预训练与策略容量，均保持延后。GaussianVLM、VistaVLA、GaussVLA 等近邻的代码可用性和协议差异沿用第一阶段审计。未实现的语义、动态或学习式写入方法尚无本地成功率。[锁定矩阵](../01_locked_baseline_matrix.md) · [研究审计](../../research/03_novelty_audit.md) · [数值总表，共 {total} 行](../07_reproduction_results.csv)
"""
    failed=[row['init_state'] for row in e['episodes'] if not row['native_done']]
    text+="\n原生评估到达时限的初态索引为 "+str(failed)+"。[各回合的终止步](../"+bc+"/evaluation/summary.json)\n"
    write(rep/link,text)
    append_intro(rep/"07_reproduction_report.md","50 轮单任务复现与阶段 E",short+" "+decision+"。[完整报告]("+link+")")
    append_intro(rep/"reproduction_status.md","最终实测与下一步",short+f" 配对目标 A {len(wins['A'])}/3、B {len(wins['B'])}/3，GPU 4、5 共完成三个预算的诊断与原生评估。"+decision+"。[报告]("+link+")")
    append_intro(rep/"09_compute_budget_and_schedule.md","50 轮与配对诊断实占",f"GPU 5 总计 {u['cumulative_seconds']:.1f} 秒，GPU 4 诊断 {pu[-1]['cumulative_seconds']:.1f} 秒，各在 1.5 GPU 小时内。复用缓存，无额外数据下载。用户允许实验在物理 GPU 4、5 之间灵活调度。[实测]("+link+")")
    append_intro(rep/"08_unified_evaluation_protocol.md","已执行的双目标诊断",decision+"。完整输入闭环和三个预算的单步读出已有逐前缀证据。[预登记与结果]("+link+")")
    append_intro(rep/"README.md","单任务训练和同前缀试验",short+" [结果、轨迹与预算]("+link+")")


if __name__=="__main__":
    main()
