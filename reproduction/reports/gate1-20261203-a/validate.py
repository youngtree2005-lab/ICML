"""Independently recalculate the public Gate 1 metrics from individual records."""
import csv
import hashlib
import json
import math
import statistics
import struct
from pathlib import Path

root = Path(__file__).resolve().parents[2]
run_id = "gate1-20261203-a"
gs, bc = [root / "baselines" / name / "runs" / run_id for name in ("original_3dgs", "libero_bc")]
load = lambda path: json.loads(path.read_text(encoding="utf-8"))
metric_rows = load(gs / "results/lpips.json")["views"]
batches = [load(gs / "results" / label / "metrics.json")["views"] for label in ("subset-1", "subset-2")]
means = {k: statistics.mean(v[k] for v in batches[0]) for k in ("psnr_db", "ssim")}
means["lpips_vgg"] = statistics.mean(v["lpips_vgg"] for v in metric_rows if v["run"] == "subset-1")
assert len(batches[0]) == len(batches[1]) == 3 and len(metric_rows) == 7
assert all(math.isclose(v,load(gs / "summary.json")["subset_1_mean"][k],rel_tol=1e-12) for k,v in means.items())
assert all((a["id"],a["sha256_png"])==(b["id"],b["sha256_png"]) for a,b in zip(*batches))
for cam in batches[0]:
    values=[r["lpips_vgg"] for r in metric_rows if r["id"]==cam["id"] and r["run"].startswith("subset-")]
    assert len(values)==2 and values[0]==values[1]
traces, camera_records = {}, {}
count=0
for label, ids in (("native-forward",[]),("episode-0",[0]),("subset-1",[0,1,2]),("subset-2",[0,1,2])):
    batch = load(bc / "results" / label / "run.json")
    assert batch["state"]=="complete" and batch["subset_success_fraction"] is None and batch["weight_kind"]=="seeded_initialization"
    assert [e["init_state"] for e in batch["episodes"]]==ids
    for episode in batch["episodes"]:
        idx = episode["init_state"]
        directory = bc / "results" / label / ("init_"+str(idx))
        digest=hashlib.sha256()
        lines=(directory/"steps.jsonl").read_text().splitlines()
        for i,line in enumerate(lines,1):
            step=json.loads(line)
            assert step["step"]==i and len(step["action"])==7 and all(math.isfinite(v) for v in step["action"])
            digest.update(struct.pack("<7f",*step["action"]))
        assert len(lines)==episode["steps"] and digest.hexdigest()==episode["action_sha256_f32le"]
        traces[label,idx]=digest.hexdigest()
        camera_records[label,idx]=load(directory/"cameras.json")["views"]
        count+=len(lines)
assert len(traces)==7 and count==4200
for i in range(3):
    assert traces["subset-1",i]==traces["subset-2",i] and camera_records["subset-1",i]==camera_records["subset-2",i]
with (root/"07_reproduction_results.csv").open() as source:
    rows=list(csv.DictReader(source))
assert len(rows)==42 and all((root/r["evidence_path"]).is_file() for r in rows)
assert not any("success" in r["metric"] for r in rows if r["baseline"]=="libero_bc")
print(json.dumps({"views":len(batches[0]),"repeated_view_hashes":3,"mean":means,"technical_episodes":len(traces),
                  "logged_actions":count,"repeated_action_hashes":3,"result_rows":len(rows),"trained_policy_success":None}))
