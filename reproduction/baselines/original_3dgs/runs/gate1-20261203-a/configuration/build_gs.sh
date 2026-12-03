#!/usr/bin/env bash
set -euo pipefail
R="$1"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
export CUDA_HOME="$R/tools/cuda-12.8" TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4
export PATH="$CUDA_HOME/bin:$R/envs/gs_base/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1 PIP_NO_INPUT=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$R/cache/tmp"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/include"
site="$R/envs/gs_base/lib/python3.10/site-packages"
for p in "$site"/nvidia/*/include; do test ! -d "$p" || CPLUS_INCLUDE_PATH="$CPLUS_INCLUDE_PATH:$p"; done
export CPATH="$CPLUS_INCLUDE_PATH"
export LIBRARY_PATH="$CUDA_HOME/lib"
mkdir -p "$R/build/gs" "$R/cache/gs-native"
for name in diff-gaussian-rasterization simple-knn fused-ssim; do
  copy="$R/build/gs/$name"
  if ! test -d "$copy"; then cp -a "$R/repos/original_3dgs/submodules/$name" "$copy"; fi
  "$R/envs/gs_base/bin/python" -m pip wheel --no-index --no-build-isolation --no-deps -v -w "$R/cache/gs-native" "$copy"
done
"$R/envs/gs_base/bin/python" -m pip install --no-deps "$R"/cache/gs-native/*.whl
"$R/envs/gs_base/bin/python" -c 'import torch, diff_gaussian_rasterization, simple_knn._C, fused_ssim; print("Three pinned native extensions imported", torch.cuda.get_device_capability())'
"$R/envs/gs_base/bin/python" -m pip list --format=freeze > "$R/logs/gs_packages.txt"
sha256sum "$R"/cache/gs-native/*.whl
