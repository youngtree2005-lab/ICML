"""Check the reproducibility deliverables and all new public raw numerics in a fresh Git checkout."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys


def read(p):
    return json.loads(p.read_text())


def records(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def manifest(root):
    count=0
    for line in (root/"SHA256SUMS").read_text().splitlines():
        expected, name=line.split("  ",1)
        p=(root/name).resolve()
        assert root.resolve() in p.parents and hashlib.sha256(p.read_bytes()).hexdigest()==expected
        count+=1
    expected_files=[p for p in root.rglob("*") if p.is_file() and p.name!="SHA256SUMS"]
    assert len(expected_files)==count
    return count


def main():
    rep=Path(sys.argv[1]).resolve()/"reproduction"
    run=sys.argv[2] if len(sys.argv)>2 else Path(__file__).resolve().parent.name
    required=("00_workspace_and_prior_results_audit.md","01_locked_baseline_matrix.md","baseline_matrix.csv",
              "02_benchmark_and_backbone_lock.md","03_repository_audit.md","03_repository_audit.csv",
              "04_environment_and_hardware.md","05_data_and_checkpoint_plan.md","05_data_and_checkpoint_manifest.csv",
              "06_smoke_test_report.md","07_reproduction_report.md","07_reproduction_results.csv",
              "08_unified_evaluation_protocol.md","09_compute_budget_and_schedule.md","reproduction_status.md")
    assert all((rep/f).stat().st_size>100 for f in required)
    for f in ("03_novelty_audit.md","baseline_audit.csv","05_dataset_and_benchmark.md","06_experiment_plan.md"):
        assert (rep.parent/"research"/f).stat().st_size>100
    roots=[rep/"baselines"/b/"runs"/run for b in ("libero_bc","points","static_gaussian")]
    nfiles=sum(manifest(r) for r in roots+[rep/"reports"/run])
    bc,points,gaussian=roots
    tr=read(bc/"training/training.json")
    epochs=records(bc/"training/epochs.jsonl")
    steps=records(bc/"training/updates.jsonl")
    assert [s["update"] for s in steps]==list(range(1,7951)) and len(epochs)==50
    for e in epochs:
        batch=steps[(e["epoch"]-1)*159:e["epoch"]*159]
        assert sum(s["examples"] for s in batch)==5068
        assert math.isclose(statistics.mean(s["loss"] for s in batch),e["native_mean_batch_loss"],abs_tol=1e-12)
    ev=read(bc/"evaluation/summary.json");ver=read(bc/"cpu_verification.json")
    assert ev["checkpoint_sha256"]==tr["checkpoint_sha256"]==read(bc/"checkpoint_manifest.json")["sha256"]
    sums=[]
    for i,e in enumerate(ev["episodes"]):
        assert e["init_state"]==i and e["seed"]==100+i
        trace=records(bc/"evaluation"/("init_"+str(i))/"steps.jsonl")
        h=hashlib.sha256()
        for j,row in enumerate(trace,1):
            assert row["step"]==j and (j==len(trace) or not row["native_done"])
            h.update(struct.pack("<7f",*row["action"]))
        assert h.hexdigest()==e["action_sha256_f32le"] and e["steps"]==len(trace)
        assert trace[-1]["native_done"]==e["native_done"] and (e["native_done"] or e["steps"]==600)
        sums.append(int(trace[-1]["native_done"]))
    assert sum(sums)==ev["successes"]==ver["evaluation"]["successes"] and len(sums)==20
    pilot=bc/"paired_pilot"
    sp=read(pilot/"summary.json")
    probes=records(points/"probes.jsonl")+records(gaussian/"probes.jsonl")
    assert len(probes)==sp["probe_rows"]==108
    for i in range(3):
        a,b=(read(pilot/("init_"+str(i)+"_"+g+".json")) for g in ("A","B"))
        assert a["prefix"]==b["prefix"]
        for row in (a,b):
            trc=records(pilot/row["trace"])
            h=hashlib.sha256(b"".join(struct.pack("<7f",*s["action"]) for s in trc))
            assert h.hexdigest()==row["action_sha256_f32le"] and len(trc)==row["steps"]
            assert (i in sp["goals"][row["goal"]])==row["success"]==trc[-1]["native_done"]
    groups=read(pilot/"aggregate.json")
    for group in groups:
        q=[r for r in probes if r["kind"]==group["kind"] and r["agentview_world_dx_m"]==group["agentview_shift_m"]
           and {"match":group["match"],"scale":group["scale"]} in r["matching"]]
        assert len(q)==6 and len({r["bytes"] for r in q})==1 and q[0]["bytes"]==group["bytes"]
        assert math.isclose(statistics.mean(r["action_l2"] for r in q),group["mean_action_l2"])
    table=list(csv.DictReader((rep/"07_reproduction_results.csv").open()))
    ours=[r for r in table if r["run_id"]==run]
    previous="libero-task0-50e-20261203-a"
    replay_rows=[r for r in table if r["run_id"]==previous+"-replay"]
    assert len(ours)==101 and len(table)==266+len(replay_rows) and all((rep/r["evidence_path"]).is_file() for r in ours+replay_rows)
    if replay_rows:
        assert len(replay_rows)==21
        for b in ("libero_bc","points","static_gaussian"):
            nfiles+=manifest(rep/"baselines"/b/"runs"/previous)
        root=rep/"baselines/libero_bc/runs"/previous/"recovery_evaluation"
        old_eval=read(root/"native_run.json");actual=read(root/"verification.json")
        assert old_eval["checkpoint_sha256"]==actual["checkpoint_sha256"]=="1c6507c43a01e1c7251de60c2ee3e739988a49f3f0f1959406e8ee1cf7ace551"
        scores=[]
        for idx,ep in enumerate(old_eval["episodes"]):
            raw=records(root/("init_"+str(idx))/"steps.jsonl")
            assert idx==ep["init_state"] and ep["steps"]==len(raw) and raw[-1]["native_done"]==ep["native_done"]
            assert hashlib.sha256(b"".join(struct.pack("<7f",*x["action"]) for x in raw)).hexdigest()==ep["action_sha256_f32le"]
            assert not any(x["native_done"] for x in raw[:-1])
            scores.append(int(raw[-1]["native_done"]))
        assert len(scores)==20 and sum(scores)==actual["successes"]
        for r in replay_rows:
            val=sum(scores)/20 if r["metric"]=="retained_checkpoint_success_fraction" else scores[int(r["view_or_init_id"])]
            assert math.isclose(float(r["value"]),val)
    for r in ours:
        key=r["metric"]
        if key=="epoch_native_mean_batch_nll":
            expected=epochs[int(r["repeat_id"].split("-")[1])-1]["native_mean_batch_loss"]
        elif key=="task_completion":
            expected=sums[int(r["view_or_init_id"])]
        elif key=="success_fraction":
            expected=sum(sums)/len(sums)
        elif key=="paired_full_input_success":
            expected=int(int(r["view_or_init_id"]) in sp["goals"][r["repeat_id"][-1]])
        else:
            assert key=="action_l2_from_paired_full_rgb"
            match,scale,shift=r["repeat_id"].split("/")
            kind="points" if r["baseline"]=="points" else "gaussian"
            matches=[x for x in groups if x["match"]==match and x["scale"]==int(scale) and x["kind"]==kind
                     and x["agentview_shift_m"]==float(shift[6:-1])]
            assert len(matches)==1 and matches[0]["bytes"]==int(r["persistent_bytes"])
            expected=matches[0]["mean_action_l2"]
        assert math.isclose(float(r["value"]),expected,abs_tol=1e-12)
    gs=rep/"baselines/original_3dgs/runs/gate2-20261203-a"
    assert len(read(gs/"camera_scores.json"))==38
    print(json.dumps({"covered_reproduction_deliverables":len(required),"new_manifest_entries":nfiles,"csv_total":len(table),
          "new_csv_numbers_recomputed":len(ours)+len(replay_rows),"retained_checkpoint_replay_rows":len(replay_rows),"native_updates":len(steps),"native_successes":sum(sums),
          "native_trials":len(sums),"paired_successful_init_indices":sp["goals"],"probe_rows":len(probes),"geometry_views":38}))


if __name__=="__main__":
    main()
