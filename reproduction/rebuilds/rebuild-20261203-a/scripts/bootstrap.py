"""Fetch only checksum-pinned installer/toolkit components under the run's private directory."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

R = Path(sys.argv[1]).resolve()
CACHE = R / "cache" / "bootstrap"
CACHE.mkdir(parents=True, exist_ok=True)

def meta(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"ICML-reproduction"}),timeout=25) as r:
        return json.load(r)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20), b""): h.update(b)
    return h.hexdigest()

def get(url, name, length, sha):
    length = int(length)
    if length < 1 or length > 300_000_000 or len(sha)!=64: raise ValueError("unexpected package metadata")
    dest = CACHE / name
    if dest.exists() and dest.stat().st_size == length and digest(dest) == sha: return dest
    part = CACHE / (name + ".part")
    proc = ["curl","--silent","--show-error","--fail","--location","--proto","=https","--max-filesize",str(length),"--connect-timeout","15","--max-time","900","--retry","2","--retry-delay","2","-C","-","-o",str(part),url]
    subprocess.run(proc,check=True)
    if part.stat().st_size!=length or digest(part)!=sha: raise ValueError("package hash mismatch: " + name)
    part.rename(dest)
    print("verified",name,length,flush=True)
    return dest

def mamba():
    data=meta("https://api.anaconda.org/package/conda-forge/micromamba")
    matches=[f for f in data["files"] if f["version"]=="2.3.3" and f["basename"].startswith("linux-64/") and f["basename"].endswith(".tar.bz2")]
    f=sorted(matches,key=lambda x:x["basename"])[-1]
    item=f["basename"]
    src=get("https://conda.anaconda.org/conda-forge/"+item,Path(item).name,f["size"],f["sha256"])
    subprocess.run(["tar","-xjf",str(src),"-C",str(R/"tools"),"bin/micromamba"],check=True)
    print("micromamba",f["version"],f["sha256"],flush=True)

def cuda():
    url="https://developer.download.nvidia.com/compute/cuda/redist/"
    data=meta(url+"redistrib_12.8.1.json")
    target=R/"tools"/"cuda-12.8"
    target.mkdir(exist_ok=True)
    records=[]
    for key in ["cuda_nvcc","cuda_cudart","cuda_cccl"]:
        entry=data[key]["linux-x86_64"]
        rel=entry["relative_path"]
        src=get(url+rel,Path(rel).name,entry["size"],entry["sha256"])
        subprocess.run(["tar","-xf",str(src),"-C",str(target),"--strip-components=1"],check=True)
        records.append({"component":key,"version":data[key]["version"],"url":url+rel,"size":int(entry["size"]),"sha256":entry["sha256"]})
    (CACHE/"cuda_components.json").write_text(json.dumps(records,indent=2))
    subprocess.run([str(target/"bin"/"nvcc"),"--version"],check=True)

if sys.argv[2]=="mamba": mamba()
elif sys.argv[2]=="cuda": cuda()
else: raise SystemExit("unknown bootstrap step")
