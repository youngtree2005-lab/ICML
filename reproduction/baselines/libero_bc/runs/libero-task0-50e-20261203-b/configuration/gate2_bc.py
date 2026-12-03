"""Measure 100 native LIBERO optimizer updates on one registered demonstration file."""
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

import torch
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler


def weights_digest(module):
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        if p.requires_grad:
            h.update(name.encode() + b"\0")
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    envroot, out = map(Path, sys.argv[1:])
    helpers = envroot / "records/baselines/libero_bc"
    sys.path.insert(0, str(helpers))
    from run_subset import json_file, load_native_policy, save, stage_inputs
    from check_demo import file_hash
    # Count successful native updates already attempted before allowing a retry.
    for prior in out.parent.glob("attempt-*/updates.jsonl"):
        if prior.parent != out and prior.stat().st_size:
            raise RuntimeError("partial optimizer run exists; review its checkpoint and remaining update budget")
    uuid = subprocess.check_output(["nvidia-smi", "-i", "5", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == uuid and torch.cuda.device_count() == 1
    plan = json_file(helpers / "smoke_config.json")
    args = SimpleNamespace(upstream=envroot / "repos/libero_verified", output=out, checkpoint=None,
                           checkpoint_sha256=None, bert_dir=envroot / "assets/bert",
                           demo=envroot / "assets/datasets" / plan["demonstration"])
    paths, demo = stage_inputs(args, plan)
    os.chdir(out)
    sys.path.insert(0, str(args.upstream))
    from libero.lifelong.datasets import SequenceVLDataset
    from libero.lifelong.utils import torch_save_model
    cfg, algo, task, embedding, dataset = load_native_policy(args, plan, paths)
    assert cfg.seed == 100 and cfg.train.batch_size == 32 and cfg.train.num_workers == 4
    assert len(dataset) == 5068 and args.checkpoint is None and embedding.device.type == "cpu"
    training = ConcatDataset([SequenceVLDataset(dataset, embedding)])
    loader = DataLoader(training, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers,
                        sampler=RandomSampler(training), persistent_workers=True)
    assert len(loader) == 159
    algo.start_task(-1)
    assert isinstance(algo.optimizer, torch.optim.AdamW)
    assert algo.optimizer.param_groups[0]["lr"] == 0.0001
    algo.train()
    cfg_record = {"seed": cfg.seed, "task_id": plan["task_id"], "task": task.name, "train": cfg.train,
                  "lifelong": cfg.lifelong, "policy": cfg.policy, "control_inputs": cfg.shape_meta["all_shapes"],
                  "action_dimension": cfg.shape_meta["ac_dim"], "sequence_length": cfg.data.seq_len,
                  "training_dataset": "ConcatDataset([SequenceVLDataset(task0, task0_embedding)])",
                  "sampler": "torch.utils.data.RandomSampler without replacement", "drop_last": False,
                  "persistent_workers": True, "physical_gpu": 5, "torch": str(torch.__version__),
                  "cuda_runtime": torch.version.cuda, "action_weights_at_start": "seeded_initialization",
                  "benchmark": cfg.benchmark_name, "task_order_index": plan["task_order_index"],
                  "input_hdf5_sha256": demo["file_sha256"], "source_commit": plan["commit"],
                  "epoch_zero_evaluation": "omitted for cost calibration", "full_training_epochs": 0,
                  "learning_rate_schedule": "initial learning rate; no epoch boundary within 100 updates"}
    save(out / "configuration.json", cfg_record)
    before = weights_digest(algo.policy)
    updates = 0

    def stepped(_optimizer, _args, _kwargs):
        nonlocal updates
        updates += 1

    hook = algo.optimizer.register_step_post_hook(stepped)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    training_start = time.perf_counter()
    previous = training_start
    iterator = iter(loader)
    with (out / "updates.jsonl").open("x", buffering=1) as log:
        for step in range(1, 101):
            batch = next(iterator)
            ready = time.perf_counter()
            assert list(batch["actions"].shape) == [32, 10, 7]
            loss = algo.observe(batch)
            torch.cuda.synchronize()
            ended = time.perf_counter()
            assert updates == step and math.isfinite(loss)
            row = {"update": step, "batch_examples": int(batch["actions"].shape[0]), "loss": float(loss),
                   "data_wait_seconds": ready - previous, "observe_seconds": ended - ready,
                   "end_to_end_seconds": ended - previous, "lr": algo.optimizer.param_groups[0]["lr"],
                   "cumulative_torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=log)
            if step == 1 or step % 10 == 0:
                print("optimizer updates", updates, "loss", loss, flush=True)
            previous = ended
    train_seconds = ended - training_start
    hook.remove()
    after = weights_digest(algo.policy)
    adam_steps = [int(v["step"].item()) for v in algo.optimizer.state.values() if "step" in v]
    assert before != after and updates == 100 and adam_steps and max(adam_steps) == 100
    model = out / "calibration-100.pth"
    torch_save_model(algo.policy, str(model), cfg=cfg)
    # Native serialization contains cfg and model weights; keep it in the private run directory.
    med = lambda key: statistics.median(row[key] for row in rows)
    summary = {"source_commit": plan["commit"], "physical_gpu": 5, "seed": cfg.seed, "task_id": plan["task_id"],
               "task": task.name, "demo_sha256": demo["file_sha256"], "demos": demo["demos_in_file"],
               "sequences_available": len(dataset), "batches_in_complete_epoch": len(loader),
               "updates_completed": updates, "examples_processed": sum(row["batch_examples"] for row in rows),
               "optimizer": type(algo.optimizer).__name__, "optimizer_step_hook_count": updates,
               "adam_parameter_step_min": min(adam_steps), "adam_parameter_step_max": max(adam_steps),
               "trainable_weights_sha256_before": before, "trainable_weights_sha256_after": after,
               "checkpoint_bytes": model.stat().st_size, "checkpoint_sha256": file_hash(model),
               "optimizer_loop_seconds": train_seconds, "mean_end_to_end_seconds": train_seconds / updates,
               "median_end_to_end_seconds": med("end_to_end_seconds"), "median_observe_seconds": med("observe_seconds"),
               "median_data_wait_seconds": med("data_wait_seconds"), "loss_first": rows[0]["loss"],
               "loss_last": rows[-1]["loss"], "loss_mean": statistics.mean(row["loss"] for row in rows),
               "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
               "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
               "evaluation_episodes": 0, "task_success_rate": None, "completed_epochs": 0,
               "scope": "Single-task optimizer cost calibration. No held-out or closed-loop performance measured."}
    save(out / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
