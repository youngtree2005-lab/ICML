#!/usr/bin/env bash
set -euo pipefail
root=$1
kind=$2
case "$kind" in
  gs) card=4; env_name=gs_base; mode=one; label=accept-one ;;
  bc) card=5; env_name=libero_bc; mode=forward; label=accept-forward ;;
  *) exit 2 ;;
esac
label=${3:-$label}
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)"
export PYTHONDONTWRITEBYTECODE=1
if [[ "$kind" == bc ]]; then
  export LD_LIBRARY_PATH="$root/envs/libero_bc/private-mesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
fi
mapfile -t pids < <(nvidia-smi -i "$card" --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits |
  awk -F', *' -v uuid="$CUDA_VISIBLE_DEVICES" '$1 == uuid && $2 ~ /^[0-9]+$/ {print $2}')
if (( ${#pids[@]} > 0 )); then
  occupiers=$(gpu-occupier status)
  for pid in "${pids[@]}"; do
    if grep -Eq "(^|[^0-9])$pid([^0-9]|$)" <<< "$occupiers"; then gpu-occupier stop "$pid"; fi
  done
fi
timeout 90s "$root/envs/$env_name/bin/python" -B - "$kind" "$card" "$root/logs/${kind}_runtime.json" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import torchvision

kind, card, dest = sys.argv[1:]
nvidia = ["nvidia-smi", "-i", card, "--format=csv,noheader"]
uuid = subprocess.check_output(nvidia + ["--query-gpu=uuid"], text=True).strip()
assert uuid == os.environ["CUDA_VISIBLE_DEVICES"] and torch.cuda.device_count() == 1
arch = torch.cuda.get_device_capability(0)
value = (torch.arange(8, device="cuda:0") + 1).sum().item()
assert arch == (12, 0) and value == 36
if kind == "gs":
    import diff_gaussian_rasterization, simple_knn._C, fused_ssim
    imported = ["diff_gaussian_rasterization", "simple_knn._C", "fused_ssim"]
else:
    import h5py, mujoco, transformers
    imported = ["h5py", "mujoco", "transformers"]
runtime = {"physical_gpu": int(card), "cuda_uuid_matches": True, "visible_devices": 1,
           "name": torch.cuda.get_device_name(0), "capability": list(arch),
           "driver": subprocess.check_output(nvidia + ["--query-gpu=driver_version"], text=True).strip(),
           "python": sys.version.split()[0], "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
           "cuda_runtime": torch.version.cuda, "integer_sum": value, "imports": imported}
Path(dest).write_text(json.dumps(runtime, indent=2) + "\n")
print(json.dumps(runtime), flush=True)
PY
exec bash "$root/tools/native_smoke.sh" "$root" "$kind" "$mode" "$label"
