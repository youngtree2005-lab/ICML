"""Train the native LIBERO Multitask policy for 50 epochs on task 0 and evaluate its final weights."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_text())


def arguments(envroot, directory, plan, checkpoint=None, digest=None):
    return SimpleNamespace(upstream=envroot / "repos/libero_verified", output=directory, renderer="osmesa",
                           bert_dir=envroot / "assets/bert", demo=envroot / "assets/datasets" / plan["demonstration"],
                           checkpoint=checkpoint, checkpoint_sha256=digest, forward_only=False)


def train(envroot, out):
    from check_demo import file_hash
    from run_subset import load_native_policy, save, stage_inputs
    from gate2_bc import weights_digest
    import torch
    plan = read(envroot / "records/baselines/libero_bc/smoke_config.json")
    args = arguments(envroot, out, plan)
    paths, demo = stage_inputs(args, plan)
    os.chdir(out)
    sys.path.insert(0, str(args.upstream))
    from libero.libero.benchmark import get_benchmark
    from libero.lifelong.datasets import SequenceVLDataset
    cfg, algo, task, emb, dataset = load_native_policy(args, plan, paths)
    assert cfg.seed == 100 and cfg.train.n_epochs == 50 and cfg.train.batch_size == 32
    assert cfg.lifelong.algo.lower() == "multitask" and cfg.lifelong.eval_in_train is False and not cfg.pretrain
    assert len(dataset) == 5068 and int(dataset.n_demos) == 50 and emb.device.type == "cpu"
    initial = weights_digest(algo.policy)
    assert initial == "4acdd04716df48a3b535e7f21b2280168a30861e022956001e7d0bc1be354e3e"
    cfg_record = {"source_commit": plan["commit"], "seed": cfg.seed, "benchmark": cfg.benchmark_name,
                  "task_id": plan["task_id"], "task_order_index": plan["task_order_index"], "task": task.name,
                  "demos": demo["demos_in_file"], "dataset_sequences": len(dataset), "demo_sha256": demo["file_sha256"],
                  "policy": cfg.policy, "train": cfg.train, "lifelong": cfg.lifelong, "eval": cfg.eval,
                  "observation_shapes": cfg.shape_meta["all_shapes"], "sequence_length": cfg.data.seq_len,
                  "action_dim": cfg.shape_meta["ac_dim"], "physical_gpu": 5, "torch": str(torch.__version__),
                  "cuda_runtime": torch.version.cuda, "initial_weights_sha256": initial,
                  "checkpoint_selection": "preselected final epoch 50", "training_tasks": [0]}
    save(out / "configuration.json", cfg_record)
    batch_count = math.ceil(len(dataset) / cfg.train.batch_size)
    assert batch_count == 159
    updates = 0
    processed = 0
    zero_losses = []
    epochs = []
    epoch_losses = []
    epoch_sizes = []
    original_start, original_update, original_zero = algo.start_task, algo.observe, algo.eval_observe
    epoch_start = time.perf_counter()

    def did_step(_optimizer, _args, _kwargs):
        nonlocal updates
        updates += 1

    def start_task(index):
        original_start(index)
        assert index == -1 and isinstance(algo.optimizer, torch.optim.AdamW)
        algo.optimizer.register_step_post_hook(did_step)

    def zero(data):
        value = original_zero(data)
        assert math.isfinite(value) and updates == 0
        zero_losses.append(value)
        return value

    with (out / "updates.jsonl").open("x", buffering=1) as steps, (out / "epochs.jsonl").open("x", buffering=1) as epochlog:
        def update(data):
            nonlocal epoch_start, processed
            start = time.perf_counter()
            if not epoch_losses:
                epoch_start = start
            before = updates
            lr = algo.optimizer.param_groups[0]["lr"]
            value = original_update(data)
            torch.cuda.synchronize()
            end = time.perf_counter()
            size = int(data["actions"].shape[0])
            assert math.isfinite(value) and updates == before + 1
            assert list(data["actions"].shape[1:]) == [10,7]
            epoch = (updates - 1) // batch_count + 1
            step_in_epoch = (updates - 1) % batch_count + 1
            assert size == (12 if step_in_epoch == batch_count else 32)
            processed += size
            epoch_losses.append(value)
            epoch_sizes.append(size)
            row = {"epoch": epoch, "batch_in_epoch": step_in_epoch, "update": updates, "examples": size, "lr": lr,
                   "loss": value, "observe_seconds": end - start}
            print(json.dumps(row, allow_nan=False), file=steps)
            if step_in_epoch == batch_count:
                assert sum(epoch_sizes) == len(dataset)
                record = {"epoch": epoch, "updates": batch_count, "cumulative_updates": updates, "examples":sum(epoch_sizes),
                          "native_mean_batch_loss":statistics.mean(epoch_losses), "lr":lr,
                          "sample_weighted_mean_loss":sum(x*n for x,n in zip(epoch_losses,epoch_sizes))/sum(epoch_sizes),
                          "first_batch_ready_to_last_update_seconds":end-epoch_start,
                          "peak_allocated_mib_to_date":torch.cuda.max_memory_allocated()/2**20}
                epochs.append(record)
                print(json.dumps(record, allow_nan=False), file=epochlog)
                epoch_losses.clear()
                epoch_sizes.clear()
            return value

        # The native loop owns the sampler, epoch-zero evaluation, updates, scheduler and checkpoint writes.
        algo.start_task, algo.observe, algo.eval_observe = start_task, update, zero
        algo.train()
        benchmark = get_benchmark(cfg.benchmark_name)(plan["task_order_index"])
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        algo.learn_all_tasks([SequenceVLDataset(dataset, emb)], benchmark, {})
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    assert len(zero_losses) == batch_count and len(epochs) == 50
    assert updates == batch_count * 50 and processed == len(dataset) * 50
    after = weights_digest(algo.policy)
    adam = [int(v["step"].item()) for v in algo.optimizer.state.values() if "step" in v]
    assert min(adam) == max(adam) == updates and after != initial
    final = out / "multitask_model_ep50.pth"
    assert final.is_file()
    save(out / "training.json", {"state":"complete", "source_commit":plan["commit"], "physical_gpu":5, "seed":cfg.seed,
         "task":task.name, "task_id":0, "training_tasks":1, "demos":demo["demos_in_file"], "dataset_sequences":len(dataset),
         "demo_sha256":demo["file_sha256"], "epochs":len(epochs), "updates":updates, "examples_processed":processed,
         "optimizer_step_hook_count":updates, "adam_parameter_min_step":min(adam), "adam_parameter_max_step":max(adam),
         "epoch_zero_forward_batches":len(zero_losses), "epoch_zero_mean_batch_loss":statistics.mean(zero_losses),
         "first_epoch_mean_batch_loss":epochs[0]["native_mean_batch_loss"], "final_epoch_mean_batch_loss":epochs[-1]["native_mean_batch_loss"],
         "native_loop_wall_seconds":elapsed, "peak_torch_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
         "peak_torch_reserved_mib":torch.cuda.max_memory_reserved()/2**20, "initial_weights_sha256":initial,
         "final_trainable_weights_sha256":after, "selected_epoch":50, "checkpoint_filename":final.name,
         "checkpoint_bytes":final.stat().st_size, "checkpoint_sha256":file_hash(final)})
    print("Verified 50 native epochs,",updates,"optimizer steps,",processed,"examples",flush=True)


def evaluate(envroot, attempt, out, trained):
    from check_demo import file_hash
    from run_subset import execute, save
    summary = read(trained / "training.json")
    checkpoint = trained / summary["checkpoint_filename"]
    assert summary["epochs"] == 50 and file_hash(checkpoint) == summary["checkpoint_sha256"]
    plan = read(envroot / "records/baselines/libero_bc/smoke_config.json")
    args = arguments(envroot, out, plan, checkpoint, summary["checkpoint_sha256"])
    # A retried evaluation can retain completely recorded native episodes for these same frozen weights.
    previous = {}
    for meta in sorted(attempt.parent.glob("attempt-*/evaluation/run.json")):
        d = read(meta)
        if d.get("checkpoint_sha256") != args.checkpoint_sha256:
            continue
        for ep in d.get("episodes", []):
            idx = ep["init_state"]
            trace = meta.parent / ("init_" + str(idx)) / "steps.jsonl"
            if idx in range(20) and ep["steps"] > 0 and trace.is_file() and len(trace.read_text().splitlines()) == ep["steps"]:
                previous[idx] = (ep, str(meta.parent.relative_to(attempt.parent)))
    args.init_states = [idx for idx in range(20) if idx not in previous]
    if args.init_states:
        progress = {"state":"running","subset_success_fraction":None}
        try:
            execute(args, progress)
            progress["state"] = "complete"
        except Exception as exc:
            progress.update(state="failed", error=type(exc).__name__+": "+str(exc))
            raise
        finally:
            save(out / "run.json", progress)
        for ep in progress["episodes"]:
            previous[ep["init_state"]] = (ep, str(out.relative_to(attempt.parent)))
    assert sorted(previous) == list(range(20))
    results = [{**ep, "evidence_directory":loc} for ep,loc in (previous[i] for i in range(20))]
    wins = sum(bool(ep["native_done"]) for ep in results)
    n = len(results)
    z = 1.959963984540054
    p = wins/n
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    save(out / "evaluation.json", {"state":"complete", "physical_gpu":5, "source_commit":plan["commit"],
         "seed":100, "checkpoint_sha256":summary["checkpoint_sha256"], "selected_epoch":50,
         "task_id":0, "task":summary["task"], "init_indices":list(range(20)), "episodes":results,
         "successes":wins, "trials":n, "success_rate":p, "wilson_95_descriptive":[max(0,center-half),min(1,center+half)],
         "total_steps":sum(ep["steps"] for ep in results), "episode_wall_seconds_mean":statistics.mean(ep["wall_seconds"] for ep in results),
         "protocol":"Native LIBERO dynamics and policy, sequential OSMesa, fixed states 0–19, five settling actions, max 600 steps."})
    print("Verified native evaluation",wins,"successes /",n,"fixed initial states",flush=True)


def main():
    envroot, attempt = (Path(p).resolve() for p in sys.argv[1:3])
    sys.path.insert(0, str(envroot / "records/baselines/libero_bc"))
    actual = subprocess.check_output(["nvidia-smi","-i","5","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == actual
    if len(sys.argv) == 3:
        completed = sorted(attempt.parent.glob("attempt-*/training/training.json"))
        if completed:
            trained = completed[-1].parent
        else:
            trained = attempt / "training"
            trained.mkdir()
            subprocess.run([sys.executable,"-u","-B",__file__,str(envroot),str(attempt),"train",str(trained)],check=True)
        out = attempt / "evaluation"
        out.mkdir()
        subprocess.run([sys.executable,"-u","-B",__file__,str(envroot),str(attempt),"eval",str(trained)],check=True)
        (attempt / "complete.json").write_text(json.dumps({"training":str(trained.relative_to(attempt.parent)),
              "evaluation":str(out.relative_to(attempt.parent))},indent=2)+"\n")
        return
    import torch
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12,0)
    trained = Path(sys.argv[4])
    if sys.argv[3] == "train":
        train(envroot, trained)
    else:
        evaluate(envroot, attempt, attempt / "evaluation", trained)


if __name__ == "__main__":
    main()
