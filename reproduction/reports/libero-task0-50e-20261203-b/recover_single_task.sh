#!/usr/bin/env bash
# Run every recovery stage from node-local dependencies into the persistent study directory.
set -euo pipefail
stage=$1
envroot=$2
run=$3
private_root=$4
first=$5
id=$(basename "$run")
export XDG_CONFIG_HOME="$envroot/cache/git-xdg"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
export LD_LIBRARY_PATH="$envroot/envs/libero_bc/private-mesa/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
python="$envroot/envs/libero_bc/bin/python"
base="$run/baselines/libero_bc"

wait_for_job() {
  local name=$1
  for ((tick=0;tick<2160;tick++)); do
    if [[ -s "$run/jobs/$name.exit" ]]; then
      [[ $(cat "$run/jobs/$name.exit") == 0 ]] || { echo "$name failed"; return 1; }
      return 0
    fi
    sleep 5
  done
  echo "Wait expired for $name"
  return 1
}

case "$stage" in
  full)
    wait_for_job install-verified
    # Verify the real-data forward on this instance before starting the first update.
    "$python" - "$envroot" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
d=json.loads((p/'runs/libero_bc/accept-after-instance-change/run.json').read_text())
assert d['state']=='complete' and d['first_forward']['shape']==[1,7] and d['dataset_sequences']==5068
assert d['device']['physical_gpu']==5 and d['device']['cuda_uuid_matches']
PY
    exec python3 -u -B "$run/tools/full50_supervisor.py" libero_bc "$run" "$envroot" --experiment single-task-50
    ;;
  geometry-smoke)
    wait_for_job install-verified
    export CUDA_VISIBLE_DEVICES=""
    mkdir -p "$run/probe-smoke"
    exec "$python" -u -B "$run/tools/smoke_spatial_pilot.py" "$envroot" "$run" >"$run/probe-smoke/check.log" 2>&1
    ;;
  phase-e)
    wait_for_job geometry-smoke
    for ((tick=0;tick<1440;tick++)); do
      if [[ -s "$base/attempt-1/training/training.json" ]]; then
        exec python3 -u -B "$run/tools/run_spatial_pilot.py" "$envroot" "$run"
      fi
      if [[ -e "$run/jobs/full.exit" ]]; then echo "native run terminated without a verified checkpoint"; exit 1; fi
      sleep 5
    done
    exit 1
    ;;
  verify-native)
    wait_for_job full
    export CUDA_VISIBLE_DEVICES=""
    exec "$python" -u -B "$run/tools/verify_single_task_final.py" "$envroot" "$base" "$base/attempt-1"
    ;;
  verify-paired)
    wait_for_job phase-e
    export CUDA_VISIBLE_DEVICES=""
    exec "$python" -u -B "$run/tools/verify_spatial_pilot.py" "$envroot" "$run" "$private_root/private/geometry"
    ;;
  assemble)
    wait_for_job verify-native
    wait_for_job verify-paired
    export CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR="$envroot/cache/recovery-plotting"
    p="$run/publication"
    report="$p/reproduction/reports/$id"
    "$python" -u -B "$run/tools/compare_recovered_run.py" "$run" "$first" "$private_root"
    cp "$envroot/logs/bc_runtime.json" "$report/recovery_runtime.json"
    cp "$envroot/logs/bc_packages.txt" "$report/recovery_package_lock.txt"
    cp "$run/tools/recover_single_task.sh" "$report/"
    "$python" -u -B "$run/tools/archive_single_task_recovery.py" "$run" "$envroot" "$private_root"
    python3 -B "$report/verify_publication.py" "$p" "$id"
    ;;
  *) exit 2 ;;
esac
