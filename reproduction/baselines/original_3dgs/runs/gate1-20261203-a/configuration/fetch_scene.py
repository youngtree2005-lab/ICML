"""Fetch only the official Train input and 30K model by validated HTTP ranges."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.request import Request, urlopen
import zipfile

ROOT = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/"
MODEL = "train/point_cloud/iteration_30000/point_cloud.ply"
MODEL_FILES = {MODEL, "train/cfg_args", "train/cameras.json"}
BLOCK = 2 * 1024 * 1024


class ArchiveRanges(io.RawIOBase):
    def __init__(self, url, size, limit):
        self.url = url
        self.size = size
        self.limit = limit
        self.pos = 0
        self.start = 0
        self.cache = b""
        self.transferred = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        base = (0, self.pos, self.size)[whence]
        if base + offset < 0:
            raise OSError("negative seek")
        self.pos = base + offset
        return self.pos

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        if size <= 0:
            return b""
        if size > 8 * 1024 * 1024:
            raise ValueError("unexpectedly large read")
        if not (self.start <= self.pos and self.pos + size <= self.start + len(self.cache)):
            count = min(self.size - self.pos, max(BLOCK, size))
            if self.transferred + count > self.limit:
                raise ValueError("archive transfer cap reached")
            end = self.pos + count - 1
            req = Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", "Accept-Encoding": "identity"})
            with urlopen(req, timeout=60) as response:
                expected = f"bytes {self.pos}-{end}/{self.size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("server did not return exact range")
                self.cache = response.read(count + 1)
            if len(self.cache) != count:
                raise ValueError("truncated range")
            self.transferred += count
            self.start = self.pos
        offset = self.pos - self.start
        self.pos += size
        return self.cache[offset:offset + size]


def unpack(kind, archive, directory):
    manifest = []
    with zipfile.ZipFile(archive) as members:
        entries = [item for item in members.infolist() if not item.is_dir()]
        if kind == "model":
            entries = [item for item in entries if item.filename in MODEL_FILES]
            if {item.filename for item in entries} != MODEL_FILES:
                raise ValueError("official model member list changed")
            ply = members.getinfo(MODEL)
            if (ply.file_size, ply.compress_size, ply.CRC) != (254575516, 219441845, 0x85D6D4CA):
                raise ValueError("official Train PLY metadata changed")
        else:
            entries = [item for item in entries if item.filename.startswith("tandt/train/")]
            sizes = (len(entries), sum(e.file_size for e in entries), sum(e.compress_size for e in entries))
            if sizes != (305, 219586001, 184199681):
                raise ValueError("official Train scene index changed")
        for item in sorted(entries, key=lambda entry: entry.header_offset):
            name = PurePosixPath(item.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in item.filename or ":" in item.filename:
                raise ValueError("invalid archive path")
            path = directory.joinpath(*name.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with members.open(item) as source, path.open("xb") as output:
                while True:
                    part = source.read(512 * 1024)
                    if not part:
                        break
                    output.write(part)
                    digest.update(part)
            if path.stat().st_size != item.file_size:
                raise ValueError("uncompressed length mismatch")
            manifest.append({"member": item.filename, "bytes": item.file_size,
                             "crc32": format(item.CRC, "08x"), "sha256": digest.hexdigest()})
    return {"range_bytes": archive.transferred, "files": manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new private asset directory")
    target = parser.parse_args().output.resolve()
    if target.exists():
        parser.error("choose a new destination")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".train-assets-", dir=str(target.parent)))
    try:
        records = {}
        for kind, relative, size, cap in [
            ("model", "pretrained/models.zip", 14660630999, 265_000_000),
            ("scene", "input/tandt_db.zip", 682628995, 225_000_000),
        ]:
            archive = ArchiveRanges(ROOT + relative, size, cap)
            records[kind] = unpack(kind, archive, staging)
        (staging / "asset_hashes.json").write_text(json.dumps(records, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(target)
        os.rename(staging, target)
    finally:
        if staging.is_dir():
            shutil.rmtree(staging)


if __name__ == "__main__":
    main()
