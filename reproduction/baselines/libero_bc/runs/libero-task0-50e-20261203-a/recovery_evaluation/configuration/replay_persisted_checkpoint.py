"""Re-evaluate the first preserved native checkpoint without refitting it."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
from types import SimpleNamespace


def main():
    env, first, out=map(lambda p:Path(p).resolve(),sys.argv[1:])
    sys.path.insert(0,str(env/"records/baselines/libero_bc"))
    import device_probe
    device_probe.GPU=4
    from run_subset import execute, save
    uuid=subprocess.check_output(["nvidia-smi","-i","4","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==uuid and device_probe.cuda_matches(uuid)
    plan=json.loads((env/"records/baselines/libero_bc/smoke_config.json").read_text())
    assert not (out/"evaluation").exists()
    out=out/"evaluation";out.mkdir()
    q=first/"private/libero_bc/multitask_model_ep50.pth"
    expected="1c6507c43a01e1c7251de60c2ee3e739988a49f3f0f1959406e8ee1cf7ace551"
    assert hashlib.sha256(q.read_bytes()).hexdigest()==expected
    args=SimpleNamespace(upstream=env/"repos/libero_verified", output=out, renderer="osmesa", bert_dir=env/"assets/bert",
                         demo=env/"assets/datasets"/plan["demonstration"],checkpoint=q,checkpoint_sha256=expected,
                         init_states=list(range(20)),forward_only=False)
    record={"state":"running","subset_success_fraction":None}
    try:
        execute(args,record)
        record["state"]="complete"
    except Exception as exc:
        record.update(state="failed",error=str(exc))
        raise
    finally:
        save(out/"run.json",record)
    assert record["device"]["physical_gpu"]==4 and record["device"]["cuda_uuid_matches"]
    assert [ep["init_state"] for ep in record["episodes"]]==list(range(20))
    photos=0; total=0; wins=0
    for ep in record["episodes"]:
        i=ep["init_state"];sub=out/("init_"+str(i))
        h=hashlib.sha256()
        rows=[json.loads(l) for l in (sub/"steps.jsonl").read_text().splitlines()]
        assert 0<len(rows)==ep["steps"]<=600 and ep["seed"]==100+i
        assert rows[-1]["native_done"]==ep["native_done"] and not any(x["native_done"] for x in rows[:-1])
        assert ep["native_done"] or ep["steps"]==600
        for j,r in enumerate(rows,1):
            assert r["step"]==j and r["forward_seconds"]>0 and len(r["action"])==7 and all(math.isfinite(v) for v in r["action"])
            h.update(struct.pack("<7f",*r["action"]))
        assert h.hexdigest()==ep["action_sha256_f32le"]
        for x in sub.glob("*.png"):
            photos+=int(x.read_bytes()==(q.parent/"initial_cameras"/sub.name/x.name).read_bytes())
        total+=len(rows);wins+=int(rows[-1]["native_done"])
    p=wins/20;z=statistics.NormalDist().inv_cdf(.975)
    ci=[(p+z*z/40+s*z*math.sqrt(p*(1-p)/20+z*z/1600))/(1+z*z/20) for s in (-1,1)]
    result={"source_commit":plan["commit"],"checkpoint_sha256":expected,"physical_gpu":4,"seed":100,
            "successes":wins,"trials":20,"success_rate":p,"descriptive_wilson_95":ci,"steps":total,
            "initial_pngs_identical_to_first_run":photos,"action_digests_verified":20,
            "horizon_indices":[ep["init_state"] for ep in record["episodes"] if not ep["native_done"]],
            "independent_state_count_across_runs":20,"original_observed_successes":16,"original_observed_steps":3790}
    save(out/"verification.json",result);print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
