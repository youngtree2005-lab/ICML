"""Fill missing tail ranges of the locked torch wheel from the SJTU public mirror."""
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def main():
    run = Path(sys.argv[1])
    records = json.loads((run / "logs/torch-wheel-manifest.json").read_text())
    row = next(r for r in records if r["package"] == "torch")
    path = urlsplit(row["url"]).path
    if not path.startswith("/whl/") or len(row["sha256"]) != 64:
        raise ValueError("invalid public PyTorch wheel record")
    url = "https://mirror.sjtu.edu.cn/pytorch-wheels/" + path[len("/whl/"):]
    cache = run / "cache/torch-wheels"
    chunk = 12 * 2**20

    def fetch(start):
        end = min(start + chunk, row["size"]) - 1
        name = row["sha256"] + "-" + str(start) + "-" + str(end)
        target = cache / "segments" / name
        if ((cache / row["file"]).exists() or target.exists() or target.with_suffix(".part").exists()):
            return 0
        temp = target.with_suffix(".mirrorpart")
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        size = 0
        with urlopen(Request(url, headers=headers), timeout=25) as res, temp.open("wb") as out:
            if res.status != 206 or res.headers.get("Content-Range") != f"bytes {start}-{end}/{row['size']}":
                raise ValueError("unexpected mirror byte range")
            for block in iter(lambda: res.read(2**20), b""):
                size += len(block)
                if size > end + 1 - start:
                    raise ValueError("excess response length")
                out.write(block)
        if size != end + 1 - start:
            raise ValueError("incomplete mirror range")
        if not (cache / row["file"]).exists():
            try:
                os.link(temp, target)
            except FileExistsError:
                pass
        temp.unlink()
        return size

    starts = reversed(range(0, row["size"], chunk))
    transferred = 0
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for future in concurrent.futures.as_completed([pool.submit(fetch, s) for s in starts]):
            try:
                transferred += future.result()
            except (OSError, ValueError) as error:
                print("range deferred to primary downloader", type(error).__name__, flush=True)
    print("mirror bytes in complete ranges", transferred, flush=True)
    print("The primary downloader verifies the assembled wheel against the official SHA-256.")


if __name__ == "__main__":
    main()
