"""Recreate the registered RGB-D banks on CPU and verify all probe and rollout records."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import sys

import numpy as np
from PIL import Image
from spatial_geometry import (GAUSSIAN, POINT, VIEWS, bank_hash, calibration,
                              conditions, render)
from spatial_pilot import fingerprint, prefix, read, save


def analytic_test():
    k = np.array([[100.,0.,64.],[0.,100.,64.],[0.,0.,1.]])
    pt = np.zeros(2, dtype=POINT)
    pt["xyz"] = [[0,0,1],[0,0,2]]
    pt["rgb"] = [[255,0,0],[0,0,255]]
    pt["alpha"] = 255
    px, coverage = render(pt,k,np.eye(4))
    assert np.array_equal(px[63,64],[255,0,0]) and coverage == 1/(128*128)
    gs = np.zeros(2, dtype=GAUSSIAN)
    for key in ("xyz","rgb"):
        gs[key] = pt[key]
    gs["alpha"] = 128
    gs["sigma"] = .01
    px, coverage = render(gs,k,np.eye(4))
    assert np.array_equal(px[63,64],[128,0,64]) and coverage > 1/(128*128)


def verify_traces(root, summary):
    wins = {"A":[], "B":[]}
    actions = 0
    failures = []
    for i in range(3):
        pair = [read(root/("init_"+str(i)+"_"+g+".json")) for g in ("A","B")]
        assert pair[0]["prefix"] == pair[1]["prefix"]
        for row in pair:
            g = row["goal"]
            assert row["checkpoint_sha256"] == summary["checkpoint_sha256"] and row["seed"] == 100+i
            data = [json.loads(a) for a in (root/row["trace"]).read_text().splitlines()]
            h = hashlib.sha256()
            key = "bowl_"+("1" if g=="A" else "2")+"_on_plate"
            assert 0 < len(data) == row["steps"] <= 600 and (row["success"] or row["steps"] == 600)
            for step, x in enumerate(data,1):
                assert x["step"] == step and len(x["action"]) == 7 and all(math.isfinite(v) for v in x["action"])
                assert x["native_done"] == x[key] and (not x["native_done"] or step==len(data))
                h.update(struct.pack("<7f",*x["action"]))
            assert row["action_sha256_f32le"] == h.hexdigest() and data[-1][key] == row["success"]
            for b in (1,2):
                assert row["ever_bowl_"+str(b)+"_on_plate"] == any(x["bowl_"+str(b)+"_on_plate"] for x in data)
            if row["success"]:
                wins[g].append(i)
            else:
                failures.append({"init":i,"goal":g,"other_goal_ever_satisfied":row["ever_bowl_"+("2" if g=="A" else "1")+"_on_plate"]})
            actions += len(data)
    assert summary["goals"] == wins
    assert summary["closed_loop_representation_gate_passed"] == (min(map(len,wins.values())) >= 2 and bool(set(wins["A"]) & set(wins["B"])))
    return actions, failures


def geometry(envroot, root, private):
    import torch
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from libero.lifelong.utils import control_seed
    suite = get_benchmark("LIBERO_SPATIAL")(0)
    task = suite.get_task(0)
    source = envroot/"repos/libero_verified/libero/libero"
    states = torch.load(source/"init_files"/task.problem_folder/task.init_states_file,weights_only=False,map_location="cpu")
    all_rows = []
    for i in range(3):
        private_case = private/("init_"+str(i))
        private_case.mkdir(parents=True,exist_ok=True)
        rows = read(root/("probe_"+str(i)+".json"))
        keys = {(r["goal"],r["agentview_world_dx_m"],r["kind"],r["count"]) for r in rows}
        assert keys == {(g,d,k,n) for g in ("A","B") for d in (0.,.03) for k,n in conditions()} and len(keys)==len(rows)
        control_seed(100+i)
        env = OffScreenRenderEnv(bddl_file_name=str(source/"bddl_files"/task.problem_folder/task.bddl_file),
                                 camera_depths=True,camera_heights=128,camera_widths=128)
        try:
            obs, h, bank, _ = prefix(env,np.asarray(states[i]),100+i,True)
            assert h == read(root/("init_"+str(i)+"_A.json"))["prefix"]
            for (kind,count), arr in bank.items():
                (private_case/(kind+"_"+str(count)+".bin")).write_bytes(arr.tobytes())
            for shift in (0.,.03):
                if shift:
                    cam = env.sim.model.camera_name2id("agentview")
                    rot = env.sim.data.body_xmat[env.sim.model.cam_bodyid[cam]].reshape(3,3)
                    env.sim.model.cam_pos[cam] += rot.T @ np.array([shift,0.,0.])
                    env.sim.forward()
                    obs = env.env._get_observations(force_update=True)
                params = calibration(env.sim)
                for name in VIEWS:
                    Image.fromarray(obs[name+"_image"]).save(private_case/(str(shift)+"_"+name+".png"))
                save(private_case/("calibration_"+str(shift)+".json"),{v:[m.tolist() for m in pp] for v,pp in params.items()})
                for r in (v for v in rows if v["agentview_world_dx_m"]==shift):
                    kind, count = r["kind"],r["count"]
                    arr = bank[kind,count]
                    assert r["bytes"] == arr.nbytes and r["bank_sha256"] == bank_hash(arr)
                    assert r["matching"] == conditions()[kind,count] and r["policy_forward_seconds"] > 0
                    assert math.isclose(np.linalg.norm(np.array(r["action"])-r["reference_action"]),r["action_l2"],rel_tol=1e-5,abs_tol=1e-7)
                    for name in VIEWS:
                        target = obs[name+"_image"]
                        assert fingerprint(target)==r["target_pixel_sha256"][name]
                        px, cov = render(arr,*params[name])
                        score = float(np.abs(px.astype("f4")-target).mean()/255)
                        assert math.isclose(r["rgb_mae_0_1"][name],score,abs_tol=1e-10) and r["coverage"][name]==cov
            all_rows.extend(rows)
        finally:
            env.close()
    return all_rows


def main():
    env, run, private = (Path(a).resolve() for a in sys.argv[1:])
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    root = run/"spatial-pilot"
    os.environ["LIBERO_CONFIG_PATH"] = str(run/"baselines/libero_bc/attempt-1/training/libero_config")
    sys.path.insert(0,str(env/"repos/libero_verified"))
    analytic_test()
    summary = read(root/"summary.json")
    actions, failures = verify_traces(root,summary)
    rows = geometry(env,root,private)
    assert summary["probe_rows"]==len(rows)==108
    aggregate = []
    for match in ("bytes","count"):
        for scale in (256,512,1024):
            for shift in (0.,.03):
                for kind in ("points","gaussian"):
                    group = [r for r in rows if {"match":match,"scale":scale} in r["matching"] and r["kind"]==kind and r["agentview_world_dx_m"]==shift]
                    assert len(group)==6 and len({r["bytes"] for r in group})==1
                    aggregate.append({"match":match,"scale":scale,"kind":kind,"count":group[0]["count"],"bytes":group[0]["bytes"],
                                      "agentview_shift_m":shift,"prefixes":3,"goals":2,"mean_action_l2":statistics.mean(r["action_l2"] for r in group),
                                      "mean_agentview_rgb_mae":statistics.mean(r["rgb_mae_0_1"]["agentview"] for r in group),
                                      "mean_wrist_rgb_mae":statistics.mean(r["rgb_mae_0_1"]["robot0_eye_in_hand"] for r in group)})
    save(root/"aggregate.json",aggregate)
    save(root/"cpu_verification.json",{"analytic_projection_and_occlusion_checks":True,"unique_probe_rows":len(rows),
         "recomputed_rgb_readouts":len(rows)*2,"distinct_archives_rebuilt_per_prefix":len(conditions()),
         "matched_prefixes":3,"action_steps_verified":actions,"successes_by_init":summary["goals"],"failures":failures})
    print("Verified",len(rows),"probes,",actions,"closed-loop actions,",len(aggregate),"matched summaries")


if __name__=="__main__":
    main()
