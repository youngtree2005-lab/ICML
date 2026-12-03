#!/usr/bin/env bash
set -euo pipefail
root=$1
export CUDA_VISIBLE_DEVICES="" MAMBA_ROOT_PREFIX="$root/cache/mamba-pinned"
export PYTHONDONTWRITEBYTECODE=1
python3 - "$root" <<'PY'
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

run = Path(sys.argv[1])
rows = json.loads((run / "logs/python-bootstrap-lock.json").read_text())
dest = run / "cache/python-bootstrap"
dest.mkdir(exist_ok=True)

def acquire(row):
    original = row["url"]
    subpath = urlsplit(original).path
    if not original.startswith("https://conda.anaconda.org/conda-forge/"):
        raise ValueError("invalid conda distribution URL")
    target = dest / subpath.rsplit("/", 1)[1]
    if target.is_file():
        if target.stat().st_size != row["size"] or hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("existing bootstrap artifact differs")
        return target
    for url in ("https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud" + subpath, original):
        try:
            with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=28) as res:
                data = res.read(row["size"] + 1)
            if len(data) != row["size"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("incorrect bootstrap payload")
            target.write_bytes(data)
            return target
        except (ValueError, OSError):
            if url == original:
                raise
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    files = list(pool.map(acquire, rows))
explicit = "@EXPLICIT\n" + "".join(f.as_uri() + "#" + r["md5"] + "\n" for f, r in zip(files, rows))
(dest / "local-explicit.txt").write_text(explicit)
print("verified conda distribution payload", len(files), sum(r["size"] for r in rows), flush=True)
PY
prefix="$root/tools/py310"
if ! test -x "$prefix/bin/python"; then
  "$root/tools/bin/micromamba" create --offline --yes --no-rc -p "$prefix" -f "$root/cache/python-bootstrap/local-explicit.txt"
fi
python3 - "$root" <<'PY'
import json
import sys
from pathlib import Path
run = Path(sys.argv[1])
rows = json.loads((run / "logs/python-bootstrap-lock.json").read_text())
wanted = {(r["package"], r["version"], r["build"]) for r in rows}
actual = [json.loads(p.read_text()) for p in (run / "tools/py310/conda-meta").glob("*.json")]
if wanted != {(r["name"], r["version"], r["build"]) for r in actual}:
    raise ValueError("interpreter distribution lock differs")
PY
for env in gs_base libero_bc; do
  if ! test -x "$root/envs/$env/bin/python"; then "$prefix/bin/python" -m venv --copies "$root/envs/$env"; fi
  "$root/envs/$env/bin/python" -c 'import sys; assert sys.version_info[:3] == (3, 10, 16); print(sys.version, sys.prefix)'
done
