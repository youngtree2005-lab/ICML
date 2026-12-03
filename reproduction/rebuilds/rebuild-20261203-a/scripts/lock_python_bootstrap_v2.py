"""Recover the original 25 conda-forge builds from the archived installation receipt."""
import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


def lookup(package, version, build):
    url = "https://api.anaconda.org/release/conda-forge/" + quote(package) + "/" + quote(version)
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "ICML-rebuild"}), timeout=28) as res:
                entries = json.load(res)["distributions"]
            break
        except OSError:
            print("registry retry", package, attempt + 1, flush=True)
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    stem = package + "-" + version + "-" + build
    targets = {platform + "/" + stem + ext for platform in ("linux-64", "noarch")
               for ext in (".conda", ".tar.bz2")}
    hits = [i for i in entries if i["basename"] in targets and "main" in i["labels"]]
    if len(hits) != 1:
        raise ValueError("no unique published build for " + stem)
    f = hits[0]
    if not re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) or not re.fullmatch(r"[0-9a-f]{32}", f["md5"]):
        raise ValueError("invalid registry digest for " + stem)
    return {"package": package, "version": version, "build": build, "size": f["size"],
            "sha256": f["sha256"], "md5": f["md5"], "url": "https://conda.anaconda.org/conda-forge/" + f["basename"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archived_log", type=Path)
    ap.add_argument("output_dir", type=Path)
    args = ap.parse_args()
    log = args.archived_log.read_text()
    total, count = map(int, re.search(r"Python bootstrap resolved bytes (\d+) packages (\d+)", log).groups())
    packages = re.findall(r"^\s*\+\s+(\S+)\s+(\S+)\s+(\S+)\s+conda-forge\s+", log, re.M)
    if len(packages) != count:
        raise ValueError("package count differs from archived transaction")
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        records = [f.result() for f in [pool.submit(lookup, *row) for row in packages]]
    if sum(r["size"] for r in records) != total:
        raise ValueError("published distribution sizes differ from archived transaction")
    (args.output_dir / "python-bootstrap-lock.json").write_text(json.dumps(records, indent=2) + "\n")
    (args.output_dir / "python-bootstrap-explicit.txt").write_text(
        "@EXPLICIT\n" + "".join(r["url"] + "#" + r["md5"] + "\n" for r in records))
    print("matched", count, "original conda builds and", total, "bytes")


if __name__ == "__main__":
    main()
