#!/usr/bin/env bash
set -euo pipefail
R="$1"
kind="$2"
phase="$3"
label="$4"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 LP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
if test "$kind" = gs; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
  export PYTHONPATH="$R/repos/original_3dgs" CUDA_HOME="$R/tools/cuda-12.8"
  scene="$R/assets/train-gate1"
  if ! test -f "$scene/asset_hashes.json"; then scene="$R/assets/train-30k"; fi
  test -f "$scene/asset_hashes.json"
  if test "$phase" = one; then count=1; else count=3; fi
  exec timeout 10m "$R/envs/gs_base/bin/python" -u -B "$R/records/baselines/original_3dgs/render_subset.py" -s "$scene/tandt/train" -m "$scene/train" --eval -r 2 --data_device cpu --count "$count" --output "$R/runs/original_3dgs/$label"
fi
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)"
export LD_LIBRARY_PATH="$R/envs/libero_bc/private-mesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
unset MUJOCO_EGL_DEVICE_ID
src="$R/repos/libero_verified"
demo="$R/assets/datasets/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
args=(--upstream "$src" --demo "$demo" --bert-dir "$R/assets/bert" --renderer osmesa)
case "$phase" in
  forward) args+=(--forward-only); quota=5m ;;
  one) args+=(--init-states 0); quota=16m ;;
  three) args+=(--init-states 0 1 2); quota=42m ;;
  *) exit 2 ;;
esac
exec timeout "$quota" "$R/envs/libero_bc/bin/python" -u -B "$R/records/baselines/libero_bc/run_subset.py" "${args[@]}" --output "$R/runs/libero_bc/$label"
