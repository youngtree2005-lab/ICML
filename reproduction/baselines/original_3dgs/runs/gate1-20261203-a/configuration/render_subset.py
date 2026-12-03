"""Render a fixed held-out subset against the pinned Graphdeco scene and PLY."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

UPSTREAM = "54c035f7834b564019656c3e3fcc3646292f727d"


def check_device():
    device_uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "4", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not device_uuid.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != device_uuid:
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to the UUID of physical GPU 4")
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("the native renderer must see exactly one device")


def verify_extrinsics(w2c, stored_transposed, camera_center):
    import numpy as np
    if w2c.shape != (4, 4) or stored_transposed.shape != (4, 4) or camera_center.shape != (3,):
        raise ValueError("invalid camera matrix or center shape")
    if not np.allclose(stored_transposed.T, w2c, atol=1e-5, rtol=1e-5):
        raise ValueError("camera world-to-view matrix mismatch")
    center = np.linalg.inv(w2c)[:3, 3]
    if not np.allclose(center, camera_center, atol=1e-4, rtol=1e-5):
        raise ValueError("camera center inconsistent with inverse extrinsic")
    return center


def camera_diagnostics(camera):
    from utils.graphics_utils import fov2focal, getWorld2View2
    w2c = getWorld2View2(camera.R, camera.T, camera.trans, camera.scale)
    center = verify_extrinsics(w2c, camera.world_view_transform.cpu().numpy(),
                               camera.camera_center.cpu().numpy())
    fx = fov2focal(camera.FoVx, camera.image_width)
    fy = fov2focal(camera.FoVy, camera.image_height)
    if min(fx, fy) <= 0 or not all(math.isfinite(x) for x in (fx, fy)):
        raise ValueError("invalid focal length")
    return {"fx": fx, "fy": fy, "camera_center": center.tolist(),
            "world_to_camera": w2c.tolist()}


def main():
    check_device()
    import torch
    import torchvision
    from PIL import Image
    from arguments import ModelParams, PipelineParams
    from gaussian_renderer import GaussianModel, render
    from scene import Scene
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    import arguments
    try:
        from diff_gaussian_rasterization import SparseGaussianAdam
        separate_sh = True
    except ImportError:
        separate_sh = False

    source_dir = Path(arguments.__file__).resolve().parent.parent
    commit = subprocess.check_output(["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM:
        raise ValueError("unexpected upstream commit")
    parser = argparse.ArgumentParser(description=__doc__)
    model_args = ModelParams(parser)
    pipeline_args = PipelineParams(parser)
    parser.add_argument("--count", type=int, choices=(1, 3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.eval or args.resolution != 2 or args.train_test_exp or args.white_background:
        parser.error("the registered Train subset requires --eval -r 2 and the default black background")
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = model_args.extract(args)
    pipeline = pipeline_args.extract(args)
    torch.manual_seed(100)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=30000, shuffle=False)
        cameras = scene.getTestCameras()
        if len(cameras) < args.count:
            raise ValueError("insufficient held-out cameras")
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        fields = {name: getattr(gaussians, name) for name in
                  ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")}
        summary = {"source_commit": commit, "metric_input": "paired saved 8-bit RGB PNG",
                   "split": "upstream test", "resolution_factor": 2, "physical_gpu": 4,
                   "total_test_views": len(cameras), "gaussians": len(gaussians.get_xyz),
                   "parameter_shapes": {k: list(v.shape) for k, v in fields.items()},
                   "gaussian_parameter_bytes": sum(v.numel() * v.element_size() for v in fields.values()),
                   "active_sh_degree": gaussians.active_sh_degree, "separate_sh": separate_sh,
                   "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda, "views": []}
        for camera in cameras[:args.count]:
            diagnostic = camera_diagnostics(camera)
            torch.cuda.synchronize()
            forward_start = time.perf_counter()
            prediction = render(camera, gaussians, pipeline, background, separate_sh=separate_sh)["render"]
            torch.cuda.synchronize()
            forward_s = time.perf_counter() - forward_start
            truth = camera.original_image[:3]
            if prediction.shape != truth.shape or prediction.ndim != 3 or prediction.shape[0] != 3:
                raise ValueError("invalid matched RGB shape")
            if not torch.isfinite(prediction).all() or not torch.isfinite(truth).all():
                raise ValueError("nonfinite RGB data")
            pngs = {}
            hashes = {}
            for kind, pixels in (("render", prediction), ("gt", truth)):
                path = args.output / (str(len(summary["views"])) + "_" + kind + ".png")
                torchvision.utils.save_image(pixels, path)
                hashes[kind] = hashlib.sha256(path.read_bytes()).hexdigest()
                with Image.open(path) as image:
                    pngs[kind] = torchvision.transforms.functional.to_tensor(image.convert("RGB")).unsqueeze(0).cuda()
            mse = float((pngs["render"] - pngs["gt"]).square().mean())
            score = float(psnr(pngs["render"], pngs["gt"]).mean()) if mse > 0 else None
            summary["views"].append({"id": camera.image_name, "shape_chw": list(prediction.shape),
                                     "forward_seconds": forward_s, "psnr_db": score,
                                     "render_rgb_range": [float(prediction.min()), float(prediction.max())],
                                     "gt_rgb_range": [float(truth.min()), float(truth.max())],
                                     "zero_mse": mse == 0, "ssim": float(ssim(pngs["render"], pngs["gt"])),
                                     "sha256_png": hashes, **diagnostic})
            summary["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            summary["wall_seconds"] = time.perf_counter() - started
            (args.output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
