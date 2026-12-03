"""Frozen-policy feasibility, goal switch and matched-budget probes on identical LIBERO prefixes."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from spatial_geometry import VIEWS, bank_hash, calibration, conditions, new_banks, render, write_frame


def read(p):
    return json.loads(p.read_text())


def save(p, o):
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(o, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def task_files(upstream, plan, out):
    folder = upstream / "libero/libero/bddl_files/libero_spatial"
    native = folder / (plan["task_name"] + ".bddl")
    base = native.read_text()
    source = next(folder.glob("*next_to_the_ramekin_and_place*.bddl"))
    language = lambda t: t.split("(:language ", 1)[1].split(")", 1)[0]
    alt_language = language(source.read_text())
    original_lang = language(base)
    alt = base.replace("(:language " + original_lang + ")", "(:language " + alt_language + ")")
    middle, goal = alt.split("(:obj_of_interest", 1)
    interests, rest = goal.split("(:init", 1)
    placement, check = rest.split("(:goal", 1)
    assert interests.count("akita_black_bowl_1") == check.count("akita_black_bowl_1") == 1
    alt = (middle + "(:obj_of_interest" + interests.replace("akita_black_bowl_1","akita_black_bowl_2") +
           "(:init" + placement + "(:goal" + check.replace("akita_black_bowl_1","akita_black_bowl_2"))
    dest = out / "alternate_target.bddl"
    dest.write_text(alt)
    (out / "alternate_target.diff").write_text("".join(difflib.unified_diff(base.splitlines(True),alt.splitlines(True),
                                                        fromfile=native.name,tofile=dest.name)))
    audit = {}
    for f in sorted(folder.glob("*.bddl")):
        goal = " ".join(f.read_text().split("(:goal", 1)[1].split())
        audit[f.name] = {"sha256": fingerprint(f.read_bytes()), "goal": goal}
    assert len(audit) == 10 and len({r["goal"] for r in audit.values()}) == 1
    save(out / "spatial_goal_audit.json", audit)
    return {"A": native, "B": dest}, alt_language


def prefix(env, state, seed, build):
    env.reset()
    env.seed(seed)
    obs = env.set_init_state(state)
    banks = new_banks() if build else {}
    hashes, errors = [], []
    for t in range(6):
        if t in (0,2,5):
            hashes.append({"time": t, "state": fingerprint(env.get_sim_state()),
                           "views": {v: fingerprint(obs[v+"_image"]) for v in VIEWS},
                           "depth": {v: fingerprint(obs[v+"_depth"]) for v in VIEWS}})
            if build:
                errors.append(write_frame(banks,env.sim,obs,len(hashes)-1))
        if t < 5:
            obs, _, done, _ = env.step(np.zeros(7))
            assert not done
    return obs, hashes, banks, errors


def prober(algo, obs, emb, cfg, seed):
    from libero.lifelong.utils import control_seed
    from run_subset import policy_action
    control_seed(seed)
    algo.reset()
    action, latency = policy_action(algo, obs, emb, cfg)
    return action, latency


def geometry_probe(env, obs, banks, algo, embeddings, cfg, index, out):
    rows = []
    cam = env.sim.model.camera_name2id("agentview")
    original_pos = env.sim.model.cam_pos[cam].copy()
    start_world = env.sim.data.cam_xpos[cam].copy()
    parent = env.sim.model.cam_bodyid[cam]
    move = np.asarray([.03,0.,0.])
    for shift in (False, True):
        if shift:
            env.sim.model.cam_pos[cam] += env.sim.data.body_xmat[parent].reshape(3,3).T @ move
            env.sim.forward()
            assert np.allclose(env.sim.data.cam_xpos[cam] - start_world, move, atol=1e-6)
            ref = env.env._get_observations(force_update=True)
        else:
            ref = obs
        params = calibration(env.sim)
        image_hashes = {v: fingerprint(ref[v+"_image"]) for v in VIEWS}
        for goal, emb in embeddings.items():
            seed = 100 + index
            reference, _ = prober(algo, ref, emb, cfg, seed)
            for (kind,count), original in banks.items():
                blob = original.tobytes()
                bank = np.frombuffer(blob, dtype=original.dtype)
                assert len(blob) == bank.nbytes and bank_hash(bank) == bank_hash(original)
                masked = dict(ref)
                coverage, mae = {}, {}
                begin = time.perf_counter()
                for name in VIEWS:
                    result, coverage[name] = render(bank, *params[name])
                    masked[name+"_image"] = result
                    mae[name] = float(np.abs(result.astype("f4")-ref[name+"_image"]).mean()/255)
                render_seconds = time.perf_counter()-begin
                predicted, elapsed = prober(algo, masked, emb, cfg, seed)
                rows.append({"init": index, "goal": goal, "agentview_world_dx_m": .03 if shift else 0.,
                             "kind":kind,"count":count,"bytes":len(blob),"bank_sha256":bank_hash(bank),
                             "matching":conditions()[kind,count],"target_pixel_sha256":image_hashes,
                             "coverage":coverage,"rgb_mae_0_1":mae,"reference_action":reference.tolist(),
                             "action":predicted.tolist(),"action_l2":float(np.linalg.norm(reference-predicted)),
                             "readout_seconds":render_seconds,"policy_forward_seconds":elapsed})
    env.sim.model.cam_pos[cam] = original_pos
    env.sim.forward()
    save(out / ("probe_"+str(index)+".json"), rows)


def closed(env, obs, algo, cfg, embedding, goal, seed, path):
    from libero.lifelong.utils import control_seed
    from run_subset import policy_action
    control_seed(seed)
    algo.reset()
    native_target = int(goal == "B") + 1
    ever = [False,False]
    trace = hashlib.sha256()
    start = time.perf_counter()
    with path.open("x", buffering=1) as handle:
        for step in range(1,601):
            action, elapsed = policy_action(algo, obs, embedding, cfg)
            obs, _, done, _ = env.step(action)
            predicates = [bool(env.env._eval_predicate(["on", "akita_black_bowl_"+str(i), "plate_1"])) for i in (1,2)]
            assert bool(done) == predicates[native_target-1]
            ever = [a or b for a,b in zip(ever,predicates)]
            trace.update(np.asarray(action, dtype="<f4").tobytes())
            print(json.dumps({"step":step,"action":action.tolist(),"forward_seconds":elapsed,
                              "bowl_1_on_plate":predicates[0],"bowl_2_on_plate":predicates[1],"native_done":bool(done)}),file=handle)
            if done:
                break
    return {"steps":step,"success":bool(done),"termination":"native_success" if done else "horizon",
            "ever_bowl_1_on_plate":ever[0],"ever_bowl_2_on_plate":ever[1],"action_sha256_f32le":trace.hexdigest(),
            "wall_seconds":time.perf_counter()-start}


def main():
    envroot, trained, out = (Path(p).resolve() for p in sys.argv[1:4])
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(envroot/"records/baselines/libero_bc"))
    from device_probe import cuda_matches
    from run_subset import git, load_native_policy, stage_inputs
    import torch
    uuid = subprocess.check_output(["nvidia-smi","-i","4","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == uuid and cuda_matches(uuid) and torch.cuda.device_count() == 1
    t = read(trained/"training.json")
    assert t["selected_epoch"] == 50 and t["updates"] == 7950
    plan = read(envroot/"records/baselines/libero_bc/smoke_config.json")
    setup = out / "runtime"
    attempt = 1
    while setup.exists():
        attempt += 1
        setup = out / ("runtime-"+str(attempt))
    setup.mkdir()
    args = SimpleNamespace(upstream=envroot/"repos/libero_verified", demo=envroot/"assets/datasets"/plan["demonstration"],
                           bert_dir=envroot/"assets/bert", output=setup, checkpoint=trained/t["checkpoint_filename"],
                           checkpoint_sha256=t["checkpoint_sha256"])
    paths, _ = stage_inputs(args,plan)
    os.chdir(setup)
    sys.path.insert(0,str(args.upstream))
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.benchmark import get_benchmark
    from libero.lifelong.utils import control_seed, get_task_embs
    from OpenGL import GL
    cfg, algo, task, emb, _ = load_native_policy(args, plan, paths)
    bddls, language = task_files(args.upstream,plan,out)
    suite = get_benchmark(cfg.benchmark_name)(0)
    alt = next(suite.get_task(i) for i in range(suite.n_tasks) if "next_to_the_ramekin_and_place" in suite.get_task(i).name)
    embeddings = {"A":emb, "B":get_task_embs(cfg,[alt.language])[0]}
    assert "next to the ramekin" in language.lower()
    assert not torch.allclose(embeddings["A"], embeddings["B"])
    state_file = paths["init_states"]/task.problem_folder/task.init_states_file
    assert git(args.upstream,"hash-object","--no-filters",state_file) == git(args.upstream,"rev-parse",plan["commit"]+":"+state_file.relative_to(args.upstream).as_posix())
    states = torch.load(state_file, weights_only=False, map_location="cpu")
    for index in (0,1,2):
        for goal in ("A","B"):
            key = "init_"+str(index)+"_"+goal
            result = out/(key+".json")
            if result.exists():
                assert read(result)["checkpoint_sha256"] == t["checkpoint_sha256"]
                continue
            work = out/(key+"-attempt-"+str(attempt))
            work.mkdir()
            seed = 100+index
            control_seed(seed)
            env = OffScreenRenderEnv(bddl_file_name=str(bddls[goal]),camera_heights=128,camera_widths=128,camera_depths=True)
            try:
                obs, hashes, banks, errors = prefix(env,np.asarray(states[index]),seed,goal=="A")
                renderer = GL.glGetString(GL.GL_RENDERER).decode()
                assert "llvmpipe" in renderer.lower()
                if goal == "A":
                    geometry_probe(env,obs,banks,algo,embeddings,cfg,index,out)
                else:
                    assert hashes == read(out/("init_"+str(index)+"_A.json"))["prefix"]
                # Both target branches start at the same post-prefix simulator state.
                assert hashes[-1]["state"] == fingerprint(env.get_sim_state())
                row = closed(env,obs,algo,cfg,embeddings[goal],goal,seed,work/"steps.jsonl")
                row.update(init=index,goal=goal,seed=seed,prefix=hashes,checkpoint_sha256=t["checkpoint_sha256"],
                           opengl_renderer=renderer,trace=(work/"steps.jsonl").relative_to(out).as_posix(),
                           backprojection_max_abs_px=errors,language=task.language if goal=="A" else alt.language,
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                save(result,row)
                print(key, row["steps"], row["success"], flush=True)
            finally:
                env.close()
    rows=[read(out/("init_"+str(i)+"_"+g+".json")) for i in (0,1,2) for g in ("A","B")]
    wins={g:[r["init"] for r in rows if r["goal"]==g and r["success"]] for g in ("A","B")}
    proceed=min(map(len,wins.values()))>=2 and bool(set(wins["A"])&set(wins["B"]))
    save(out/"summary.json",{"checkpoint_sha256":t["checkpoint_sha256"],"physical_gpu":4,"goals":wins,
         "n_prefixes":3,"trials":len(rows),"closed_loop_representation_gate_passed":proceed,
         "probe_rows":sum(len(read(out/("probe_"+str(i)+".json"))) for i in (0,1,2))})


if __name__=="__main__":
    main()
