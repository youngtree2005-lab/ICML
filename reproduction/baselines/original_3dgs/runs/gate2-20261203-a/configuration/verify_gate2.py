"""Verify full-resolution pixels or the bounded optimizer run using CPU only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


def read(path):
    return json.loads(path.read_text())


def geometry(out):
    from verify_pixels import pixels, scores
    data = read(out / "camera_scores.json")
    recorded = read(out / "model/per_view.json")["ours_30000"]
    totals = read(out / "model/results.json")["ours_30000"]
    assert len(data) == len({r["camera"] for r in data}) == len({r["output"] for r in data}) == 38
    calculated = []
    for r in data:
        output = r["output"]
        images = out / "model/test/ours_30000"
        pred = pixels(images / "renders" / output, r["render_sha256"])
        target = pixels(images / "gt" / output, r["gt_sha256"])
        assert pred.shape == target.shape == (545, 980, 3)
        psnr, ssim = scores(pred, target)
        assert all(recorded[k][output] == r[k] for k in totals)
        calculated.append({"camera": r["camera"], "psnr_float64": psnr, "ssim_float64": ssim,
                           "absolute_psnr_delta_db": abs(psnr - r["PSNR"]), "absolute_ssim_delta": abs(ssim - r["SSIM"])})
    p = max(x["absolute_psnr_delta_db"] for x in calculated)
    s = max(x["absolute_ssim_delta"] for x in calculated)
    assert p < 1e-4 and s < 5e-4
    for k in totals:
        assert abs(totals[k] - statistics.mean(x[k] for x in data)) < 2e-5
    return {"pairs": len(calculated), "resolution": [980, 545], "max_abs_psnr_delta_db": p, "max_abs_ssim_delta": s,
            "tolerance_psnr_db": 1e-4, "tolerance_ssim": 5e-4, "per_pair": calculated,
            "metrics_means_checked": list(totals), "lpips_validation": "Official per-view VGG outputs and their arithmetic mean."}


def policy(out, envroot):
    import torch
    from easydict import EasyDict
    os.environ["LIBERO_CONFIG_PATH"] = str(out / "libero_config")
    sys.path.insert(0, str(envroot / "repos/libero_verified"))
    from libero.lifelong.algos import get_algo_class
    summary = read(out / "summary.json")
    rows = [json.loads(s) for s in (out / "updates.jsonl").read_text().splitlines()]
    assert [q["update"] for q in rows] == list(range(1, 101))
    assert all(q["lr"] == 1e-4 and q["batch_examples"] == 32 and
               all(math.isfinite(q[k]) for k in ("loss", "data_wait_seconds", "observe_seconds", "end_to_end_seconds"))
               for q in rows)
    assert summary["optimizer_step_hook_count"] == summary["adam_parameter_step_min"] == summary["adam_parameter_step_max"] == 100
    assert sum(q["batch_examples"] for q in rows) == summary["examples_processed"] == 3200
    assert math.isclose(sum(q["end_to_end_seconds"] for q in rows), summary["optimizer_loop_seconds"], abs_tol=1e-6)
    assert math.isclose(statistics.median(q["observe_seconds"] for q in rows), summary["median_observe_seconds"])
    assert summary["task_success_rate"] is None and summary["evaluation_episodes"] == 0
    file = out / "calibration-100.pth"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == summary["checkpoint_sha256"]
    with torch.serialization.safe_globals([EasyDict]):
        payload = torch.load(file, map_location="cpu", weights_only=True)
    cfg = payload["cfg"]
    assert cfg.seed == 100 and cfg.policy.policy_type == "BCTransformerPolicy"
    cfg.device = "cpu"
    algo = get_algo_class(cfg.lifelong.algo)(n_tasks=10, cfg=cfg)
    algo.policy.load_state_dict(payload["state_dict"], strict=True)
    h = hashlib.sha256()
    n = 0
    for name, param in algo.policy.named_parameters():
        if param.requires_grad:
            assert torch.isfinite(param).all()
            h.update(name.encode() + b"\0")
            h.update(param.detach().contiguous().numpy().tobytes())
            n += param.numel()
    assert h.hexdigest() == summary["trainable_weights_sha256_after"] != summary["trainable_weights_sha256_before"]
    return {"steps_in_log": len(rows), "examples": 3200, "optimizer_step_counts_verified": True,
            "native_cpu_strict_checkpoint_load": True, "finite_trainable_parameters": n,
            "checkpoint_sha256": summary["checkpoint_sha256"], "trainable_weights_sha256": h.hexdigest(),
            "median_update_wall_seconds": statistics.median(q["end_to_end_seconds"] for q in rows),
            "post_training_success_rate": None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", choices=["original_3dgs", "libero_bc"])
    ap.add_argument("output", type=Path)
    ap.add_argument("environment", type=Path)
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    result = geometry(args.output) if args.baseline == "original_3dgs" else policy(args.output, args.environment)
    repo = "original_3dgs" if args.baseline == "original_3dgs" else "libero_verified"
    subprocess.run(["git", "-C", str(args.environment / "repos" / repo), "diff", "--quiet", "HEAD", "--"], check=True)
    result.update(baseline=args.baseline, device="CPU", tracked_upstream_source_clean=True)
    (args.output / "cpu_verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k,v in result.items() if k != "per_pair"}))


if __name__ == "__main__":
    main()
