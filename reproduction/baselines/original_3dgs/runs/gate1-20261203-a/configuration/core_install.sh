#!/usr/bin/env bash
set -euo pipefail
R="$1"
export PIP_DISABLE_PIP_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES="" PIP_NO_INDEX=1
for env in gs_base libero_bc; do
 "$R/envs/$env/bin/python" -m pip install --no-index --no-cache-dir --find-links "$R/cache/torch-wheels" 'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128' 'numpy==1.23.5' 'pillow==9.5.0'
done
