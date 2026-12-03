"""One-task smoke evaluation using the native LIBERO policy, observations and fixed reset states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, record):
    staging = path.with_name(path.name + ".part")
    staging.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *map(str, args)], text=True).strip()


def stage_inputs(args, plan):
    from check_demo import file_hash, inspect

    if git(args.upstream, "rev-parse", "HEAD") != plan["commit"]:
        raise ValueError("upstream LIBERO revision differs from the registration")
    if git(args.upstream, "status", "--porcelain", "--untracked-files=no", "--", "libero"):
        raise ValueError("tracked LIBERO source has uncommitted changes")
    if not args.demo.as_posix().endswith("/" + plan["demonstration"]):
        raise ValueError("expected the registered LIBERO-Spatial path below the datasets directory")
    demo_meta = inspect(args.demo)
    roots = args.upstream / "libero" / "libero"
    paths = {"benchmark_root": roots, "bddl_files": roots / "bddl_files", "init_states": roots / "init_files",
             "datasets": args.demo.parent.parent, "assets": roots / "assets"}
    if any(not p.is_dir() for p in paths.values()):
        raise ValueError("upstream task, asset or dataset directory missing")
    cfg_dir = args.output / "libero_config"
    cfg_dir.mkdir()
    save(cfg_dir / "config.yaml", {k: str(v) for k, v in paths.items()})  # JSON is a YAML subset.
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(args.output / "hf_cache")
    os.environ["TORCH_HOME"] = str(args.output / "torch_cache")
    registered = json_file(HERE / "readiness_update.json")["language_encoder_index"]
    text_model = args.output / "bert-base-cased"
    text_model.mkdir()
    for entry in registered["files"]:
        source = args.bert_dir / entry["file"]
        if source.stat().st_size != entry["bytes"]:
            raise ValueError("language-encoder file has the wrong size: " + entry["file"])
        if entry.get("sha256"):
            correct = file_hash(source) == entry["sha256"]
        else:
            correct = git(args.upstream, "hash-object", "--no-filters", source) == entry["git_blob"]
        if not correct:
            raise ValueError("language-encoder file digest differs: " + entry["file"])
        (text_model / entry["file"]).symlink_to(source)
    return paths, demo_meta


def load_native_policy(args, plan, paths):
    import torch
    from easydict import EasyDict
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from libero.libero.benchmark import get_benchmark
    from libero.lifelong.algos import get_algo_class
    from libero.lifelong.datasets import get_dataset
    from libero.lifelong.utils import control_seed, get_task_embs
    from check_demo import file_hash

    with initialize_config_dir(version_base=None, config_dir=str(args.upstream / "libero" / "configs")):
        composed = compose(config_name="config", overrides=["benchmark_name=LIBERO_SPATIAL",
                           "lifelong=multitask", "policy=bc_transformer_policy", "seed=100"])
    cfg = EasyDict(OmegaConf.to_container(composed, resolve=True))
    weights = None
    saved_config = None
    if args.checkpoint:
        if file_hash(args.checkpoint) != args.checkpoint_sha256.lower():
            raise ValueError("policy checkpoint SHA-256 mismatch")
        with torch.serialization.safe_globals([EasyDict]):
            payload = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        saved_config = EasyDict(payload["cfg"])
        weights = payload["state_dict"]
        if not weights:
            raise ValueError("empty native state_dict")
    for config in (cfg, saved_config) if saved_config is not None else (cfg,):
        if (config.policy.policy_type != "BCTransformerPolicy" or config.lifelong.algo.lower() != "multitask"
                or config.seed != plan["seed"] or config.benchmark_name.lower() != plan["suite"]
                or getattr(config.data, "task_order_index", 0) != plan["task_order_index"]
                or config.task_embedding_format != "bert" or config.data.seq_len != 10
                or (config.data.img_h, config.data.img_w) != (128, 128)):
            raise ValueError("policy configuration differs from the registration")
    if saved_config is not None and (saved_config.data.obs.modality != cfg.data.obs.modality
                                    or saved_config.policy.policy_head.network != cfg.policy.policy_head.network):
        raise ValueError("checkpoint sensor modalities or policy head differ")
    cfg.folder, cfg.bddl_folder, cfg.init_states_folder = (str(paths[k]) for k in ("datasets", "bddl_files", "init_states"))
    cfg.device, cfg.experiment_dir = "cuda:0", str(args.output)
    control_seed(cfg.seed)
    benchmark = get_benchmark(cfg.benchmark_name)(plan["task_order_index"])
    task_id = plan["task_id"]
    task = benchmark.get_task(task_id)
    if task.name != plan["task_name"] or benchmark.get_task_demonstration(task_id) != plan["demonstration"]:
        raise ValueError("native benchmark task order differs")
    dataset, shape = get_dataset(str(args.demo), cfg.data.obs.modality, initialize_obs_utils=True, seq_len=cfg.data.seq_len)
    if shape["ac_dim"] != plan["policy_raw_input"]["action_dim"]:
        raise ValueError("native dataset action dimension differs")
    if saved_config is not None and {k: tuple(v) for k, v in saved_config.shape_meta["all_shapes"].items()} != {
            k: tuple(v) for k, v in shape["all_shapes"].items()}:
        raise ValueError("checkpoint observation shapes differ from the demonstration")
    cfg.shape_meta = shape
    task_embeddings = get_task_embs(cfg, [benchmark.get_task(i).language for i in range(benchmark.n_tasks)])
    benchmark.set_task_embs(task_embeddings)
    algo = get_algo_class(cfg.lifelong.algo)(benchmark.n_tasks, cfg).to(cfg.device)
    if weights is not None:
        algo.policy.load_state_dict(weights, strict=True)
    algo.eval()
    algo.reset()
    return cfg, algo, task, benchmark.get_task_emb(task_id), dataset


def policy_action(algo, obs, embedding, cfg):
    import numpy as np
    import torch
    from libero.lifelong.metric import raw_obs_to_tensor_obs

    data = raw_obs_to_tensor_obs([obs], embedding, cfg)
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.inference_mode():
        action = np.asarray(algo.policy.get_action(data))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t
    if action.shape != (1, 7) or not np.isfinite(action).all():
        raise ValueError("native action is not a finite [1, 7] array")
    return action[0], seconds


def rollout(env, state, seed, horizon, decide, log_step, on_initial):
    import numpy as np

    env.reset()
    env.seed(seed)
    obs = env.set_init_state(state)
    on_initial(obs)
    # Standalone evaluate.py uses the reset observation for its first action after five settling steps.
    for _ in range(5):
        env.step(np.zeros(7))
    trace = hashlib.sha256()
    last_obs = obs
    for step in range(1, horizon + 1):
        action, seconds = decide(last_obs)
        last_obs, _, done, _ = env.step(action)
        trace.update(np.asarray(action, dtype="<f4").tobytes())
        log_step({"step": step, "action": action.tolist(), "forward_seconds": seconds, "native_done": bool(done)})
        if done:
            break
    return {"steps": step, "native_done": bool(done), "termination": "native_success" if done else "horizon",
            "action_sha256_f32le": trace.hexdigest()}


def camera_evidence(env, observation, out):
    import numpy as np
    from PIL import Image
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
    from OpenGL import GL

    renderer = GL.glGetString(GL.GL_RENDERER)
    renderer_name = renderer.decode(errors="replace") if renderer else None
    if not renderer_name:
        raise RuntimeError("cannot identify the current OpenGL renderer")
    if os.environ["MUJOCO_GL"] == "osmesa" and not any(x in renderer_name.lower() for x in ("llvmpipe", "softpipe", "software")):
        raise RuntimeError("unexpected OSMesa GL renderer")
    record = {"opengl_renderer": renderer_name, "views": {}}
    for name in ("agentview", "robot0_eye_in_hand"):
        pixels = np.asarray(observation[name + "_image"])
        if pixels.shape != (128, 128, 3) or pixels.dtype != np.uint8:
            raise ValueError("unexpected simulator camera image")
        intrinsics = get_camera_intrinsic_matrix(env.sim, name, 128, 128)
        pose = get_camera_extrinsic_matrix(env.sim, name)
        if (not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0
                or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1])):
            raise ValueError("invalid native calibration")
        Image.fromarray(pixels).save(out / (name + ".png"))
        record["views"][name] = {"K": intrinsics.tolist(), "world_from_camera": pose.tolist(),
                                 "raw_rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
    save(out / "cameras.json", record)


def execute(args, summary):
    from device_probe import configure
    import h5py
    import numpy as np

    plan = json_file(HERE / "smoke_config.json")
    routes = configure(args.renderer, require_ready=False)
    summary.update(device=routes, source_commit=plan["commit"], seed=plan["seed"],
                   checkpoint_sha256=args.checkpoint_sha256, weight_kind="provided_native_checkpoint" if args.checkpoint else "seeded_initialization",
                   protocol="sequential fixed-state subset", episodes=[])
    if not routes["cuda_uuid_matches"] or (not args.forward_only and not routes["ready_for_context_test"]):
        raise RuntimeError("device preflight failed for the requested operation")
    paths, summary["demo"] = stage_inputs(args, plan)
    os.chdir(args.output)
    sys.path.insert(0, str(args.upstream))
    import torch
    from libero.libero.envs import OffScreenRenderEnv
    from libero.lifelong.utils import control_seed

    torch.cuda.reset_peak_memory_stats()
    cfg, algo, task, embedding, dataset = load_native_policy(args, plan, paths)
    summary.update(torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                   dataset_sequences=len(dataset), control_inputs=list(cfg.shape_meta["all_shapes"]))
    with h5py.File(args.demo, "r") as handle:
        obs_group = handle["data/demo_0/obs"]
        raw = {cfg.data.obs_key_mapping[k]: obs_group[k][0] for k in cfg.shape_meta["all_shapes"]}
    action, seconds = policy_action(algo, raw, embedding, cfg)
    summary["first_forward"] = {"shape": [1, len(action)], "action": action.tolist(), "seconds": seconds,
                                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
    save(args.output / "run.json", summary)
    if args.forward_only:
        return
    init_path = paths["init_states"] / task.problem_folder / task.init_states_file
    rel = init_path.relative_to(args.upstream).as_posix()
    if git(args.upstream, "hash-object", "--no-filters", init_path) != git(args.upstream, "rev-parse", plan["commit"] + ":" + rel):
        raise ValueError("upstream initial-state file differs from pinned Git blob")
    # The legacy serialized NumPy states are read only from the verified upstream Git blob.
    states = torch.load(init_path, map_location="cpu", weights_only=False)
    summary["state_count"] = len(states)
    horizon = int(cfg.eval.max_steps)
    if horizon < 1:
        raise ValueError("invalid checkpoint horizon")
    for index in args.init_states:
        episode = args.output / ("init_" + str(index))
        episode.mkdir()
        control_seed(cfg.seed + index)
        algo.reset()
        started = time.perf_counter()
        env = OffScreenRenderEnv(bddl_file_name=str(paths["bddl_files"] / task.problem_folder / task.bddl_file),
                                 camera_heights=cfg.data.img_h, camera_widths=cfg.data.img_w)
        try:
            with (episode / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as trace:
                row = rollout(env, np.asarray(states[index]), cfg.seed + index, horizon,
                              lambda obs: policy_action(algo, obs, embedding, cfg),
                              lambda rec: print(json.dumps(rec, allow_nan=False), file=trace),
                              lambda obs: camera_evidence(env, obs, episode))
        finally:
            env.close()
        row.update(init_state=index, seed=cfg.seed + index, wall_seconds=time.perf_counter() - started,
                   peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
        summary["episodes"].append(row)
        save(args.output / "run.json", summary)
    if args.checkpoint:
        summary["subset_success_fraction"] = sum(row["native_done"] for row in summary["episodes"]) / len(summary["episodes"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "demo", "bert-dir", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--renderer", choices=("egl", "osmesa"), required=True)
    p.add_argument("--init-states", type=int, nargs="+", default=[0])
    p.add_argument("--forward-only", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    args = p.parse_args()
    if bool(args.checkpoint) != bool(args.checkpoint_sha256):
        p.error("a checkpoint requires its expected SHA-256")
    if args.init_states not in ([0], [0, 1, 2]):
        p.error("registered subsets are 0 or 0 1 2")
    for name in ("upstream", "demo", "bert_dir", "output", "checkpoint"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"state": "running", "subset_success_fraction": None}
    try:
        execute(args, summary)
        summary["state"] = "complete"
    except Exception as exc:
        summary.update(state="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        save(args.output / "run.json", summary)


if __name__ == "__main__":
    main()
