"""Run the pinned Graphdeco render.py and metrics.py on all 38 registered Train test views."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def native(repo, script, arguments):
    original = sys.argv, sys.stdout
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        sys.argv = [str(repo / script), *arguments]
        runpy.run_path(str(repo / script), run_name="__main__")
        torch.cuda.synchronize()
    finally:
        sys.argv, sys.stdout = original
    return {"script": script, "seconds": time.perf_counter() - start,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}


def main():
    envroot, out = map(Path, sys.argv[1:])
    repo = envroot / "repos/original_3dgs"
    sys.path.insert(0, str(repo))
    from scene.colmap_loader import read_extrinsics_binary
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert commit == "54c035f7834b564019656c3e3fcc3646292f727d"
    actual = subprocess.check_output(["nvidia-smi", "-i", "4", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == actual and torch.cuda.device_count() == 1
    inputs = envroot / "assets/train-gate1"
    scene, weights, model = inputs / "tandt/train", inputs / "train", out / "model"
    assert digest(weights / "cfg_args") == "de85dea658139c0e2a887504292baa9426ad9c5834bbba530dfa2e41d5496d7f"
    ply = weights / "point_cloud/iteration_30000/point_cloud.ply"
    locked = json.loads((inputs / "asset_hashes.json").read_text())["model"]["files"]
    assert digest(ply) == next(f["sha256"] for f in locked if f["member"].endswith("/point_cloud.ply"))
    cameras = sorted(c.name for c in read_extrinsics_binary(str(scene / "sparse/0/images.bin")).values())
    names = cameras[::8]
    split_hash = hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
    assert len(cameras) == 301 and len(names) == 38
    assert split_hash == "be480fd9290c58fda36756b708f87b9c611e02f40b1706aae3356fc73524f48c"
    model.mkdir()
    (model / "point_cloud").symlink_to(weights / "point_cloud", target_is_directory=True)
    # The 2023 cfg predates these default-valued fields in the pinned renderer.
    (model / "cfg_args").write_text("Namespace(eval=True, images='images', model_path='', resolution=1, "
            "sh_degree=3, source_path='', white_background=False, depths='', train_test_exp=False, data_device='cpu')")
    args = ["-s", str(scene), "-m", str(model), "--iteration", "30000", "--skip_train", "--eval",
            "-r", "1", "--data_device", "cpu"]
    stages = [native(repo, "render.py", args), native(repo, "metrics.py", ["-m", str(model)])]
    aggregate = json.loads((model / "results.json").read_text())["ours_30000"]
    scores = json.loads((model / "per_view.json").read_text())["ours_30000"]
    output = model / "test/ours_30000"
    wanted = {f"{i:05d}.png" for i in range(len(names))}
    assert set(scores) == set(aggregate) == {"PSNR", "SSIM", "LPIPS"}
    assert all(set(values) == wanted for values in scores.values())
    for subdir in ("gt", "renders"):
        assert {p.name for p in (output / subdir).glob("*.png")} == wanted
    rows = []
    for i, name in enumerate(names):
        filename = f"{i:05d}.png"
        gt, rendered = output / "gt" / filename, output / "renders" / filename
        with Image.open(scene / "images" / name) as original, Image.open(gt) as target, Image.open(rendered) as pred:
            assert original.size == target.size == pred.size == (980, 545)
            assert np.array_equal(np.asarray(original.convert("RGB")), np.asarray(target.convert("RGB"))), name
        values = {k: float(v[filename]) for k, v in scores.items()}
        assert all(math.isfinite(v) for v in values.values())
        rows.append({"camera": name, "output": filename, "width": 980, "height": 545,
                     "gt_sha256": digest(gt), "render_sha256": digest(rendered), **values})
    stats = {}
    for k in scores:
        values = [row[k] for row in rows]
        mean = statistics.mean(values)
        assert math.isclose(mean, aggregate[k], abs_tol=2e-5)
        stats[k] = {"official_mean": aggregate[k], "mean_from_views": mean, "view_sd": statistics.stdev(values),
                    "descriptive_view_se": statistics.stdev(values) / math.sqrt(len(values)),
                    "min": min(values), "max": max(values)}
    summary = {"source_commit": commit, "physical_gpu": 4, "resolution": [980,545], "iteration": 30000,
               "scene": "Tanks and Temples / Train", "test_views": len(rows), "registered_views": len(cameras),
               "split_sha256": split_hash, "metrics": stats, "stages": stages, "local_training_steps": 0,
               "gt_matches_original_jpeg": True, "torch": str(torch.__version__),
               "scope": "Census of the 38 held-out cameras of one scene. Across-view spread is descriptive."}
    (out / "camera_scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
