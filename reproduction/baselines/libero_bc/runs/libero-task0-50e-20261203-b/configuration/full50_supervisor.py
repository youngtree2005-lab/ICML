"""Run a registered baseline job with an isolated GPU and cumulative resource limits."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def smi(card, query, field="gpu"):
    return subprocess.check_output(["nvidia-smi", "-i", str(card), "--query-" + field + "=" + query,
                                    "--format=csv,noheader,nounits"], text=True, timeout=8).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", choices=["original_3dgs", "libero_bc"])
    ap.add_argument("root", type=Path)
    ap.add_argument("environment_root", type=Path)
    ap.add_argument("--experiment", choices=("gate2", "single-task-50"), default="gate2")
    args = ap.parse_args()
    full_policy = args.experiment == "single-task-50"
    if full_policy and args.baseline != "libero_bc":
        ap.error("the single-task training run uses LIBERO BC on physical GPU 5")
    seconds_cap, disk_cap = (5400, 2 * 2**30) if full_policy else (1800, 4 * 2**30)
    card = 4 if args.baseline == "original_3dgs" else 5
    root, envroot = args.root.resolve(), args.environment_root.resolve()
    base = root / "baselines" / args.baseline
    base.mkdir(parents=True, exist_ok=True)
    lock = (base / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = sorted(base.glob("attempt-*"))
    used = 0.0
    for attempt in prior:
        old = json.loads((attempt / "usage.json").read_text())
        if old["exit"] == 0:
            raise ValueError("previous attempt already completed")
        used += old["elapsed_seconds"]
    remaining = seconds_cap - used
    if remaining < 10:
        raise ValueError("GPU time budget exhausted")
    out = base / ("attempt-" + str(len(prior) + 1))
    out.mkdir()
    for name in ("tmp", "cache"):
        (out / name).mkdir()
    uuid = smi(card, "uuid")
    pids = [line.split(", ")[1] for line in smi(card, "gpu_uuid,pid", "compute-apps").splitlines()
            if line.startswith(uuid + ", ") and line.split(", ")[1].isdigit()]
    if pids:
        managed = subprocess.check_output(["gpu-occupier", "status"], text=True)
        for pid in pids:
            if re.search(r"(?<![0-9])" + pid + r"(?![0-9])", managed):
                subprocess.run(["gpu-occupier", "stop", pid], check=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TMPDIR": str(out / "tmp"),
           "CUDA_CACHE_PATH": str(out / "cache/cuda"), "XDG_CACHE_HOME": str(out / "cache")}
    short_dir = None
    worker_tmp = None
    if card == 4:
        python = envroot / "envs/gs_base/bin/python"
        script = "gate2_render.py"
        env["TORCH_HOME"] = str(envroot / "cache/metric-torch")
    else:
        python = envroot / "envs/libero_bc/bin/python"
        script = "single_task_bc.py" if full_policy else "gate2_bc.py"
        # Multiprocessing appends its listener name to TMPDIR. Linux permits only
        # 108 bytes for the complete Unix socket path.
        if full_policy:
            # Distributed storage holds the run; Unix-domain sockets need node-local storage.
            worker_tmp = tempfile.TemporaryDirectory(prefix="ibc-", dir="/tmp")
            env["TMPDIR"] = worker_tmp.name
        else:
            short_dir = Path(tempfile.mkdtemp(prefix="ig2-", dir="/tmp"))
            short_tmp = short_dir / "t"
            short_tmp.symlink_to(out / "tmp", target_is_directory=True)
            env["TMPDIR"] = str(short_tmp)
        env.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LIBGL_ALWAYS_SOFTWARE="1",
                   LD_LIBRARY_PATH=str(envroot / "envs/libero_bc/private-mesa/usr/lib/x86_64-linux-gnu")
                   + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""))
    command = [str(python), "-u", "-B", str(root / "tools" / script), str(envroot), str(out)]
    start = time.monotonic()
    start_utc = now()
    sampled_peak = 0
    disk_peak = 0
    available_at_start = smi(card, "memory.free")
    reason = "process exited"
    with (out / "stdout.log").open("x") as log, (out / "samples.jsonl").open("x", buffering=1) as samples:
        child = subprocess.Popen(command, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                current = time.monotonic() - start
                disk = int(subprocess.check_output(["du", "-sB1", str(base)]).split()[0])
                mem, util = map(int, smi(card, "memory.used,utilization.gpu").split(", "))
                sampled_peak, disk_peak = max(sampled_peak, mem), max(disk_peak, disk)
                samples.write(json.dumps({"seconds": current, "device_used_mib": mem, "utilization_pct": util,
                                          "directory_bytes": disk}) + "\n")
                if child.poll() is not None:
                    break
                if current >= remaining - 5 or disk >= disk_cap:
                    reason = "time cap" if current >= remaining - 5 else "disk cap"
                    break
                time.sleep(1)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            elapsed = time.monotonic() - start
            result = {"physical_gpu": card, "visible_device_count_requested": 1, "utc_start": start_utc,
                      "utc_end": now(), "elapsed_seconds": elapsed, "cumulative_seconds": used + elapsed,
                      "exit": child.returncode, "reason": reason, "seconds_cap": seconds_cap,
                      "disk_cap_bytes": disk_cap, "disk_sampled_peak_bytes": disk_peak,
                      "device_sampled_peak_used_mib": sampled_peak, "free_mib_before": int(available_at_start)}
            (out / "usage.json").write_text(json.dumps(result, indent=2) + "\n")
            if short_dir is not None:
                (short_dir / "t").unlink()
                short_dir.rmdir()
            if worker_tmp is not None:
                worker_tmp.cleanup()
    print(json.dumps(result), flush=True)
    return child.returncode or (1 if reason != "process exited" else 0)


if __name__ == "__main__":
    sys.exit(main())
