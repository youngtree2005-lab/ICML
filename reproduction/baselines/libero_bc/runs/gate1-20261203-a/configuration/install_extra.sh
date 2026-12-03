#!/usr/bin/env bash
set -euo pipefail
R="$1"
kind="$2"
if test "$kind" = bc; then
  env_name=libero_bc
  extra=(-r "$R/repos/libero_verified/requirements.txt" mujoco==2.3.7 h5py==3.8.0 scipy==1.10.1 numba==0.56.4 llvmlite==0.39.1 huggingface-hub==0.17.3 PyOpenGL==3.1.7 protobuf==3.20.3)
else
  env_name=gs_base
  extra=(numpy==1.23.5 plyfile==1.0.3 tqdm==4.67.1 opencv-python-headless==4.10.0.84 joblib==1.4.2)
fi
python="$R/envs/$env_name/bin/python"
export CUDA_VISIBLE_DEVICES="" PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$R/cache/tmp" PIP_CACHE_DIR="$R/cache/install-$kind"
links=(--find-links "$R/cache/$kind-wheels" --find-links "$R/cache/torch-wheels")
"$python" -m pip install "${links[@]}" setuptools==68.2.2 wheel==0.45.1
"$python" -m pip install "${links[@]}" --no-build-isolation 'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128' 'pillow==9.5.0' "${extra[@]}"
"$python" -m pip check
"$python" -m pip list --format=freeze > "$R/logs/${kind}_packages.txt"
