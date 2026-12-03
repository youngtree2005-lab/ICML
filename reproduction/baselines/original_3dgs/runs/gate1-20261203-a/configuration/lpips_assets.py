"""Cache the two public weight files used by the pinned Graphdeco VGG metric."""
import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path
import os
import sys
import urllib.request

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "records/baselines/original_3dgs"))
from fetch_scene_parallel import stage_piece

cache = root / "cache/metric-torch/hub/checkpoints"
cache.mkdir(parents=True, exist_ok=True)
tmp = root / "cache/vgg-ranges"
tmp.mkdir(exist_ok=True)

def api(path):
    req = urllib.request.Request("https://api.github.com/repos/richzhang/PerceptualSimilarity/" + path,
                                 headers={"User-Agent": "ICML-Gate1", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=18) as response:
        return json.load(response)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()

path = "lpips/weights/v0.1/vgg.pth"
commit = api("commits?path=" + path + "&per_page=1")[0]["sha"]
blob = api("contents/" + path + "?ref=" + commit)
calibration = base64.b64decode(blob["content"])
if len(calibration) != 7289 or hashlib.sha1(b"blob 7289\0" + calibration).hexdigest() != blob["sha"]:
    raise ValueError("LPIPS calibration blob mismatch")
(cache / "vgg.pth").write_bytes(calibration)
url = "https://download.pytorch.org/models/vgg16-397923af.pth"
length = 553433881
dest = cache / "vgg16-397923af.pth"
spans = [(i, min(i + 8 * 2**20, length)) for i in range(0, length, 8 * 2**20)]
if not dest.is_file():
    with concurrent.futures.ThreadPoolExecutor(7) as workers:
        jobs = [workers.submit(stage_piece, url, length, first, end, tmp) for first, end in spans]
        for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            job.result()
            if n % 12 == 0: print("VGG verified range lengths", n, "/", len(jobs), flush=True)
    staged = dest.with_suffix(".part")
    with staged.open("wb") as out:
        for first, end in spans:
            out.write((tmp / (str(first)+"-"+str(end))).read_bytes())
    if staged.stat().st_size != length or not sha256(staged).startswith("397923af"):
        raise ValueError("torchvision weight digest prefix or size mismatch")
    os.replace(staged, dest)
if dest.stat().st_size != length or not sha256(dest).startswith("397923af"):
    raise ValueError("invalid cached VGG model")
record = {"vgg16": {"url": url, "bytes": length, "sha256": sha256(dest)},
          "lpips_calibration": {"url": "https://github.com/richzhang/PerceptualSimilarity/blob/" + commit + "/" + path,
                                "bytes": len(calibration), "git_blob": blob["sha"], "sha256": sha256(cache / "vgg.pth")}}
(root / "logs/lpips_weights.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record))
