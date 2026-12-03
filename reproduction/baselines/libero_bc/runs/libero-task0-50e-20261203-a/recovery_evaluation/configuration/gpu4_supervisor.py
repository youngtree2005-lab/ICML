"""Run the registered GPU 4 pilot once final weights are ready, with measured time and disk caps."""
import json
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def main():
    envroot, run = (Path(arg).resolve() for arg in sys.argv[1:3])
    original = Path(sys.argv[3]).resolve() if len(sys.argv) == 4 else None
    card_lock = (run / "jobs/gpu4-serial.lock").open("a")
    fcntl.flock(card_lock, fcntl.LOCK_EX)
    out = run / ("original-checkpoint-replay" if original else "spatial-pilot")
    out.mkdir(exist_ok=True)
    prior = sorted(out.glob("usage-*.json"))
    used = sum(json.loads(p.read_text())["wall_seconds"] for p in prior)
    num = len(prior) + 1
    trained = run / "baselines/libero_bc/attempt-1/training"
    if not original and not (trained / "training.json").is_file():
        raise RuntimeError("Verified epoch-50 checkpoint is not ready")
    if original:
        attempt_dir = out / ("session-" + str(num))
        attempt_dir.mkdir()
        script_args = ["replay_persisted_checkpoint.py", str(envroot), str(original), str(attempt_dir)]
        seconds_cap, disk_cap = 1800, 512 * 2**20
    else:
        script_args = ["spatial_pilot.py", str(envroot), str(trained), str(out)]
        seconds_cap, disk_cap = 5400, 2**30
    def probe(field, group="gpu"):
        return subprocess.check_output(["nvidia-smi","-i","4","--query-"+group+"="+field,"--format=csv,noheader,nounits"],text=True).strip()
    uuid = probe("uuid")
    for line in probe("gpu_uuid,pid","compute-apps").splitlines():
        if line.startswith(uuid+","):
            pid = line.split(",")[1].strip()
            if pid.isdigit() and re.search(r"(?<![0-9])"+pid+r"(?![0-9])",subprocess.check_output(["gpu-occupier","status"],text=True)):
                subprocess.run(["gpu-occupier","stop",pid],check=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",
               LP_NUM_THREADS="3",PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               MUJOCO_GL="osmesa",PYOPENGL_PLATFORM="osmesa",LIBGL_ALWAYS_SOFTWARE="1",GALLIUM_DRIVER="llvmpipe",
               LD_LIBRARY_PATH=str(envroot/"envs/libero_bc/private-mesa/usr/lib/x86_64-linux-gnu")+":"+os.environ.get("LD_LIBRARY_PATH",""))
    start = time.monotonic()
    disk = 0
    peak = 0
    reason = "process exit"
    with (out/("stdout-"+str(num)+".log")).open("x") as log, (out/("samples-"+str(num)+".jsonl")).open("x",buffering=1) as record:
        proc = subprocess.Popen([str(envroot/"envs/libero_bc/bin/python"),"-u","-B",str(run/"tools"/script_args[0]),
                                 *script_args[1:]],env=env,cwd=out,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
        try:
            while True:
                elapsed = time.monotonic()-start
                used_disk = int(subprocess.check_output(["du","-sB1",str(out)]).split()[0])
                mem, util = map(int,probe("memory.used,utilization.gpu").split(","))
                peak, disk = max(peak,mem), max(disk,used_disk)
                print(json.dumps({"seconds":elapsed,"device_used_mib":mem,"utilization_pct":util,"directory_bytes":used_disk}),file=record)
                if proc.poll() is not None:
                    break
                if used+elapsed >= seconds_cap-5 or used_disk >= disk_cap:
                    reason = "resource cap"
                    break
                time.sleep(2)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
            wall = time.monotonic()-start
            (out/("usage-"+str(num)+".json")).write_text(json.dumps({"physical_gpu":4,"exit":proc.returncode,
                "wall_seconds":wall,"cumulative_seconds":used+wall,"reason":reason,
                "sampled_peak_device_mib":peak,"sampled_peak_directory_bytes":disk},indent=2)+"\n")
    sys.exit(proc.returncode)


if __name__=="__main__":
    main()
