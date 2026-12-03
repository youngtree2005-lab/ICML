"""Score only the already rendered, hash-verified registered views with Graphdeco's VGG LPIPS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from render_subset import check_device, UPSTREAM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_device()
    import torch
    import torchvision
    from PIL import Image
    from lpipsPyTorch.modules.lpips import LPIPS
    import lpipsPyTorch

    upstream = Path(lpipsPyTorch.__file__).resolve().parents[1]
    version = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if version != UPSTREAM:
        raise ValueError("unexpected version of upstream VGG LPIPS implementation")
    weights = json.loads(args.weights.read_text())
    hub = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints"
    for name, entry in (("vgg.pth", weights["lpips_calibration"]), ("vgg16-397923af.pth", weights["vgg16"])):
        if (hub / name).stat().st_size != entry["bytes"]:
            raise ValueError("required metric weight missing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    with torch.inference_mode():
        criterion = LPIPS("vgg", "0.1").cuda().eval()
        record = {"physical_gpu": 4, "implementation_commit": version, "weights": weights, "views": []}
        for folder in args.runs:
            measured = json.loads((folder / "metrics.json").read_text())
            if measured["source_commit"] != version or len(measured["views"]) not in (1, 3):
                raise ValueError("unregistered view batch")
            for i, view in enumerate(measured["views"]):
                tensors = []
                for key in ("render", "gt"):
                    path = folder / (str(i) + "_" + key + ".png")
                    if hashlib.sha256(path.read_bytes()).hexdigest() != view["sha256_png"][key]:
                        raise ValueError("PNG changed after native render")
                    with Image.open(path) as im:
                        tensors.append(torchvision.transforms.functional.to_tensor(im.convert("RGB")).unsqueeze(0).cuda())
                value = criterion(*tensors)
                if value.numel() != 1 or not torch.isfinite(value).all():
                    raise ValueError("nonfinite LPIPS")
                record["views"].append({"run": folder.name, "id": view["id"], "lpips_vgg": float(value)})
    record["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    record["wall_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
