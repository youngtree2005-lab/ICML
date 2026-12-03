"""Compare new epoch-50 weights and independent deterministic evidence with the persisted first run."""
import hashlib
import json
import os
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_text())


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import torch
    from easydict import EasyDict
    run, original, durable=map(Path,sys.argv[1:4])
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    first=original/"private/libero_bc/multitask_model_ep50.pth"
    assert h(first)=="1c6507c43a01e1c7251de60c2ee3e739988a49f3f0f1959406e8ee1cf7ace551"
    tr=run/"baselines/libero_bc/attempt-1/training"
    meta=read(tr/"training.json")
    second=tr/meta["checkpoint_filename"]
    assert h(second)==meta["checkpoint_sha256"]
    with torch.serialization.safe_globals([EasyDict]):
        payload_a,payload_b=(torch.load(x,map_location="cpu",weights_only=True) for x in (first,second))
    a,b=payload_a["state_dict"],payload_b["state_dict"]
    def leaves(value, prefix=""):
        if isinstance(value,dict):
            return {k:v for name,child in value.items() for k,v in leaves(child,prefix+"."+str(name) if prefix else str(name)).items()}
        return {prefix:value}
    cfg_a,cfg_b=leaves(payload_a["cfg"]),leaves(payload_b["cfg"])
    changed_config=[k for k in sorted(cfg_a.keys()|cfg_b.keys()) if k not in cfg_a or k not in cfg_b or cfg_a[k]!=cfg_b[k]]
    assert set(a)==set(b)
    differences=[]
    for key in sorted(a):
        assert a[key].dtype==b[key].dtype and a[key].shape==b[key].shape
        if not torch.equal(a[key],b[key]):
            differences.append({"name":key,"max_absolute_delta":(a[key].double()-b[key].double()).abs().max().item()})
    root=run/"baselines/libero_bc/attempt-1/evaluation"
    ev=read(root/"evaluation.json")
    camera_comparisons={}
    for i in range(20):
        p=root/("init_"+str(i))
        for x in p.glob("*.png"):
            orig=first.parent/"initial_cameras"/p.name/x.name
            camera_comparisons[p.name+"/"+x.name]=h(orig)==h(x)
    assert len(camera_comparisons)==40
    geom1=original/"private/geometry"; geom2=durable/"private/geometry"
    old={x.relative_to(geom1):h(x) for x in geom1.rglob("*") if x.is_file()}
    new={x.relative_to(geom2):h(x) for x in geom2.rglob("*") if x.is_file()}
    assert set(old)==set(new) and sum(k.suffix==".bin" for k in old)==27
    changed_geometry=[str(k) for k in sorted(old) if old[k]!=new[k]]
    pair=read(run/"spatial-pilot/summary.json"); verifier=read(run/"spatial-pilot/cpu_verification.json")
    failed=[r["init_state"] for r in ev["episodes"] if not r["native_done"]]
    replay_paths=sorted((run/"original-checkpoint-replay").glob("session-*/evaluation/verification.json"))
    replay_match={}
    if replay_paths:
        first_eval=read(replay_paths[-1].parent/"run.json")
        assert first_eval["state"]=="complete" and len(first_eval["episodes"])==20
        for left,right in zip(first_eval["episodes"],ev["episodes"]):
            assert left["init_state"]==right["init_state"]
            replay_match[left["init_state"]]=left["action_sha256_f32le"]==right["action_sha256_f32le"]
    result={"first_run":"libero-task0-50e-20261203-a","repeat_run":run.name,"first_checkpoint_sha256":h(first),
        "repeat_checkpoint_sha256":h(second),"state_dict_tensors_compared":len(a),"tensor_differences":differences,
        "changed_checkpoint_config_fields":changed_config,"checkpoint_payload_keys":sorted(payload_a),
        "all_parameters_and_buffers_bitwise_equal":not differences,"initial_camera_files_byte_identical":sum(camera_comparisons.values()),
        "initial_camera_files_different":[k for k,match in camera_comparisons.items() if not match],
        "geometry_and_reference_files_byte_identical":len(old)-len(changed_geometry),"geometry_and_reference_files_different":changed_geometry,
        "serialized_geometry_banks_byte_identical":sum(old[k]==new[k] for k in old if k.suffix==".bin"),
        "original_native_successes":16,"repeat_native_successes":ev["successes"],"original_native_steps":3790,"repeat_native_steps":ev["total_steps"],
        "original_horizon_indices":[7,8,13,18],"repeat_horizon_indices":failed,"original_goal_successes":{"A":[0,2],"B":[]},
        "repeat_goal_successes":pair["goals"],"original_paired_steps":2573,"repeat_paired_steps":verifier["action_steps_verified"],
        "initial_run_raw_updates_and_action_traces":"unavailable after instance change",
        "repeat_run_raw_updates_and_action_traces":"complete on the server shared filesystem",
        "retained_checkpoint_vs_retrained_native_action_digests_equal":sum(replay_match.values()),
        "retained_checkpoint_vs_retrained_native_action_digests_compared":len(replay_match),
        "retained_checkpoint_vs_retrained_different_action_init_indices":[i for i,match in replay_match.items() if not match],
        "independent_native_trial_count":20,"independent_paired_prefix_count":3}
    out=run/"repeat_comparison.json"
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="tensor_differences"}))


if __name__=="__main__":
    main()
