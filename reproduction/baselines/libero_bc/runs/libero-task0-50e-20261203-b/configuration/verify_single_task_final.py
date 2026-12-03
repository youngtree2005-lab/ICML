"""Recompute the full native run from its checkpoint, per-update logs and episode traces on CPU."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training(env, directory):
    import torch
    from easydict import EasyDict

    os.environ["LIBERO_CONFIG_PATH"] = str(directory / "libero_config")
    sys.path.insert(0, str(env / "repos/libero_verified"))
    from libero.lifelong.algos import get_algo_class
    meta = read(directory / "training.json")
    config = read(directory / "configuration.json")
    updates, epochs = lines(directory / "updates.jsonl"), lines(directory / "epochs.jsonl")
    assert len(updates) == 7950 and len(epochs) == 50 and meta["epoch_zero_forward_batches"] == 159
    assert [u["update"] for u in updates] == list(range(1, 7951))
    assert meta["optimizer_step_hook_count"] == meta["adam_parameter_min_step"] == meta["adam_parameter_max_step"] == 7950
    assert meta["initial_weights_sha256"] == "4acdd04716df48a3b535e7f21b2280168a30861e022956001e7d0bc1be354e3e"
    assert config["training_tasks"] == [0] and config["demos"] == 50
    for i, e in enumerate(epochs):
        batch = updates[i * 159:(i + 1) * 159]
        assert e["epoch"] == i + 1 and all(x["epoch"] == i + 1 for x in batch)
        assert [x["batch_in_epoch"] for x in batch] == list(range(1, 160))
        assert [x["examples"] for x in batch] == [32] * 158 + [12]
        assert e["examples"] == sum(x["examples"] for x in batch) == 5068
        assert e["cumulative_updates"] == (i + 1) * 159
        assert all(math.isfinite(x["loss"]) and x["observe_seconds"] > 0 for x in batch)
        assert math.isclose(e["native_mean_batch_loss"], statistics.mean(x["loss"] for x in batch), abs_tol=1e-10)
        weighted = sum(x["loss"] * x["examples"] for x in batch) / e["examples"]
        assert math.isclose(e["sample_weighted_mean_loss"], weighted, abs_tol=1e-10)
        assert len({x["lr"] for x in batch}) == 1 and batch[0]["lr"] == e["lr"]
        cosine_lr = 1e-5 + (1e-4 - 1e-5) * (1 + math.cos(math.pi * i / 50)) / 2
        assert math.isclose(e["lr"], cosine_lr, rel_tol=1e-12, abs_tol=1e-14)
    assert sum(e["examples"] for e in epochs) == meta["examples_processed"] == 253400
    checkpoint = directory / meta["checkpoint_filename"]
    assert digest(checkpoint) == meta["checkpoint_sha256"]
    with torch.serialization.safe_globals([EasyDict]):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = payload["cfg"]
    assert cfg.seed == 100 and cfg.policy.policy_type == "BCTransformerPolicy" and cfg.train.n_epochs == 50
    cfg.device = "cpu"
    algo = get_algo_class(cfg.lifelong.algo)(n_tasks=10, cfg=cfg)
    algo.policy.load_state_dict(payload["state_dict"], strict=True)
    h, n = hashlib.sha256(), 0
    for name, p in algo.policy.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p).all()
            h.update(name.encode() + b"\0")
            h.update(p.detach().contiguous().numpy().tobytes())
            n += p.numel()
    assert n == 5383307 and h.hexdigest() == meta["final_trainable_weights_sha256"] != meta["initial_weights_sha256"]
    return {"epochs": 50, "updates": len(updates), "sequence_examples": 253400, "checkpoint_sha256": digest(checkpoint),
            "finite_trainable_parameters": n, "strict_cpu_load": True, "trainable_weights_sha256": h.hexdigest(),
            "mean_losses_recomputed": 50, "first_lr": epochs[0]["lr"], "last_lr": epochs[-1]["lr"]}


def evaluation(base, directory, trained):
    import numpy as np
    from PIL import Image

    meta = read(directory / "evaluation.json")
    assert meta["state"] == "complete" and meta["checkpoint_sha256"] == trained["checkpoint_sha256"]
    assert meta["init_indices"] == list(range(20)) == [ep["init_state"] for ep in meta["episodes"]]
    wins, steps, latencies = [], 0, []
    for ep in meta["episodes"]:
        i = ep["init_state"]
        root = (base / ep["evidence_directory"]).resolve()
        assert root.is_relative_to(base.resolve()) and ep["seed"] == 100 + i
        native = read(root / "run.json")
        assert native["state_count"] == 50 and native["checkpoint_sha256"] == trained["checkpoint_sha256"]
        assert native["device"]["cuda_uuid_matches"] and len(native["control_inputs"]) == 4
        path = root / ("init_" + str(i))
        rows = lines(path / "steps.jsonl")
        assert 0 < len(rows) == ep["steps"] <= 600
        assert len(rows) == 600 or ep["native_done"]
        assert rows[-1]["native_done"] == ep["native_done"] and not any(x["native_done"] for x in rows[:-1])
        assert ep["termination"] == ("native_success" if rows[-1]["native_done"] else "horizon")
        actions = hashlib.sha256()
        for s, row in enumerate(rows, 1):
            assert row["step"] == s and len(row["action"]) == 7
            assert all(math.isfinite(v) for v in row["action"]) and row["forward_seconds"] > 0
            actions.update(struct.pack("<7f", *row["action"]))
            latencies.append(row["forward_seconds"])
        assert actions.hexdigest() == ep["action_sha256_f32le"]
        cam = read(path / "cameras.json")
        assert len(cam["views"]) == 2 and "llvmpipe" in cam["opengl_renderer"].lower()
        for name, view in cam["views"].items():
            px = np.array(Image.open(path / (name + ".png")))
            assert px.shape == (128, 128, 3) and hashlib.sha256(px.tobytes()).hexdigest() == view["raw_rgb_sha256"]
            extr = np.asarray(view["world_from_camera"])
            assert np.allclose(extr[:3,:3].T @ extr[:3,:3], np.eye(3), atol=1e-5)
        wins.append(bool(rows[-1]["native_done"]))
        steps += len(rows)
    assert steps == meta["total_steps"] and sum(wins) == meta["successes"] and sum(wins)/len(wins) == meta["success_rate"]
    from statistics import NormalDist
    z = NormalDist().inv_cdf(.975)
    n, p = len(wins), sum(wins)/len(wins)
    bounds = [(p + z*z/(2*n) + sign*z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)))/(1+z*z/n) for sign in (-1, 1)]
    assert np.allclose(bounds, meta["wilson_95_descriptive"], atol=1e-12)
    return {"successes": sum(wins), "fixed_states": len(wins), "steps": steps, "action_digests_verified": 20,
            "camera_pixel_digests_verified": 40, "median_forward_ms": statistics.median(latencies)*1000,
            "p95_forward_ms": float(np.percentile(latencies,95))*1000, "descriptive_wilson_95": bounds}


def main():
    env, base, attempt = (Path(s).resolve() for s in sys.argv[1:])
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    info = read(attempt / "complete.json")
    tr = training(env, base / info["training"])
    ev = evaluation(base, base / info["evaluation"], tr)
    subprocess.run(["git", "-C", str(env / "repos/libero_verified"), "diff", "--quiet", "HEAD", "--"], check=True)
    result = {"training": tr, "evaluation": ev, "upstream_tracked_clean": True}
    (attempt / "cpu_verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
