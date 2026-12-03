"""Recover an official tarball using a genuine Git commit/tree pack and compare the full Git tree."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
import tarfile
import urllib.request

root=Path(sys.argv[1]).resolve()
sha="8f1084e3132a39270c3a13ebe37270a43ece2a01"
cache=root/"cache"/"libero-archive.tar.gz"
repo=root/"repos"/"libero_verified"
metadata=root/"cache"/"libero-source-metadata.pack"
url="https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/"+sha
if not cache.exists():
    part=cache.with_suffix(".part")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"ICML-reproduction"}),timeout=90) as r,part.open("wb") as f:
        for block in iter(lambda:r.read(2**20),b""):
            if f.tell()+len(block)>512*2**20: raise ValueError("source archive cap exceeded")
            f.write(block)
    part.rename(cache)
print("downloaded source archive",cache.stat().st_size,flush=True)
repo.mkdir(exist_ok=True)
if not (repo/".git").exists(): subprocess.run(["git","init","-q",str(repo)],check=True)
with metadata.open("rb") as pack:
    subprocess.run(["git","-C",str(repo),"index-pack","--stdin"],stdin=pack,check=True)
(repo/".git"/"shallow").write_text(sha+"\n")
def git(*args):
    return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
expected=git("rev-parse",sha+"^{tree}")
if not (repo/"libero").exists():
    with tarfile.open(cache) as tar:
        for member in tar.getmembers():
            p=PurePosixPath(member.name)
            if p.is_absolute() or ".." in p.parts or (not member.isfile() and not member.isdir() and not member.issym()):
                raise ValueError("unexpected source entry")
            if member.issym() and (PurePosixPath(member.linkname).is_absolute() or ".." in PurePosixPath(member.linkname).parts):
                raise ValueError("unexpected source symlink")
    subprocess.run(["tar","-xzf",str(cache),"--strip-components=1","-C",str(repo)],check=True)
subprocess.run(["git","-C",str(repo),"-c","core.autocrlf=false","add","-f","--","."],check=True)
actual=git("write-tree")
if actual!=expected:
    print(git("diff","--cached","--name-status",sha)[:2000])
    raise ValueError("official archive does not reproduce pinned Git tree")
subprocess.run(["git","-C",str(repo),"checkout","-q","--detach",sha],check=True)
print(json.dumps({"source_commit":sha,"tree":actual,"source_bytes":cache.stat().st_size,"transport":"official codeload archive and independently fetched official Git objects"}),flush=True)
