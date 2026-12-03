"""Fetch the registered ZIP members in parallel, then verify them using the original extractor."""
import argparse
from bisect import bisect_right
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile

from fetch_scene import ArchiveRanges, MODEL_FILES, ROOT, unpack

CHUNK = 4 * 1024 * 1024


def plan(kind, url, size):
    reader = ArchiveRanges(url, size, 5 * 1024 * 1024)
    with zipfile.ZipFile(reader) as archive:
        directory = archive.start_dir
        items = sorted(archive.infolist(), key=lambda item: item.header_offset)
        ranges = []
        for i, info in enumerate(items):
            selected = info.filename in MODEL_FILES if kind == "model" else info.filename.startswith("tandt/train/")
            if not selected or info.is_dir():
                continue
            end = items[i + 1].header_offset if i + 1 < len(items) else directory
            if ranges and ranges[-1][1] == info.header_offset:
                ranges[-1] = (ranges[-1][0], end)
            else:
                ranges.append((info.header_offset, end))
        ranges.append((directory, size))
    chunks = [(pos, min(end, pos + CHUNK)) for first, end in ranges for pos in range(first, end, CHUNK)]
    authorized = sum(end-start for start,end in chunks)
    cap = 235_000_000 if kind=="model" else 200_000_000
    if authorized > cap or not chunks:
        raise ValueError("selected archive range exceeds budget")
    return chunks, reader.transferred


def stage_piece(url, size, start, end, cache):
    name = cache / (str(start) + "-" + str(end))
    length = end - start
    if name.exists() and name.stat().st_size == length:
        return name
    part = name.with_suffix(".part")
    for attempt in range(4):
        pos = start + (part.stat().st_size if part.exists() else 0)
        if pos == end: break
        if pos > end: raise ValueError("oversized partial range")
        try:
            req = Request(url, headers={"Range": f"bytes={pos}-{end-1}", "Accept-Encoding":"identity"})
            with urlopen(req, timeout=60) as response:
                expected = f"bytes {pos}-{end-1}/{size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("author endpoint did not return the exact range")
                with part.open("ab") as out:
                    for block in iter(lambda: response.read(256 * 1024), b""):
                        if out.tell() + len(block) > length: raise ValueError("unexpected response length")
                        out.write(block)
            if part.stat().st_size == length: break
        except OSError as error:
            if attempt == 3: raise
            print("retry", start, type(error).__name__,flush=True)
            time.sleep(1)
    if not part.is_file() or part.stat().st_size != length: raise ValueError("short archive range")
    os.replace(part, name)
    return name


class IndexedFile:
    def __init__(self, path, transferred):
        self.file = path.open("rb")
        self.transferred = transferred

    def __getattr__(self, name):
        return getattr(self.file, name)


def acquire(cache_root, destination):
    assets = [
        ("model", ROOT + "pretrained/models.zip", 14660630999),
        ("scene", ROOT + "input/tandt_db.zip", 682628995),
    ]
    if destination.exists():
        raise FileExistsError(destination)
    work = Path(tempfile.mkdtemp(prefix=".train-verified-", dir=destination.parent))
    plans = {}
    futures = {}
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for kind, url, size in assets:
            folder = cache_root / kind
            folder.mkdir(parents=True, exist_ok=True)
            spans, index_bytes = plan(kind, url, size)
            plans[kind] = (folder, size, spans, index_bytes)
            print(kind, "selected ranges", len(spans), "bytes", sum(b-a for a,b in spans), flush=True)
            for start,end in spans:
                futures[pool.submit(stage_piece, url, size, start, end, folder)] = (kind,start)
        for n, result in enumerate(concurrent.futures.as_completed(futures),1):
            result.result()
            if n % 10 == 0: print("verified range lengths", n,"/",len(futures),flush=True)
    manifest={}
    for kind,(folder,size,spans,index_bytes) in plans.items():
        sparse=folder/"selected.sparse"
        with sparse.open("wb") as out:
            out.truncate(size)
            for start,end in spans:
                out.seek(start)
                out.write((folder/(str(start)+"-"+str(end))).read_bytes())
        source=IndexedFile(sparse,index_bytes+sum(b-a for a,b in spans))
        try: manifest[kind]=unpack(kind,source,work)
        finally: source.file.close()
        sparse.unlink()
    (work/"asset_hashes.json").write_text(json.dumps(manifest,indent=2)+"\n")
    os.rename(work,destination)
    print("complete", {k:len(v["files"]) for k,v in manifest.items()},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("destination", type=Path)
    args=ap.parse_args()
    acquire(args.cache.resolve(),args.destination.resolve())
