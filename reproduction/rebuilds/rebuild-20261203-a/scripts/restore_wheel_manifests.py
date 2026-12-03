"""Recover the exact Gate 1 distribution files and verify their public digests."""
import argparse
import concurrent.futures
import json
from html.parser import HTMLParser
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, quote, unquote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen


def request(url, limit):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "ICML-rebuild-manifest"}), timeout=22) as response:
                data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError("metadata size limit exceeded")
            return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def normalize(value):
    return re.sub(r"[-_.]+", "-", value).lower()


def inputs(logs):
    files = {}
    for log in logs:
        for name, count in re.findall(r"^verified (\S+) (\d+)$", log.read_text(), re.M):
            size = int(count)
            if name in files and files[name] != size:
                raise ValueError("inconsistent Gate 1 file size for " + name)
            files[name] = size
    return files


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        if tag == "a" and "href" in dict(attrs):
            self.urls.append(dict(attrs)["href"])


def distribution(name, size, installed):
    if name.endswith(".whl"):
        package, version = name.split("-", 2)[:2]
        package = normalize(package)
    else:
        stem = name[:-7] if name.endswith(".tar.gz") else Path(name).stem
        matches = [(p, v) for p, v in installed if normalize(stem) == normalize(p + "-" + v)]
        if len(matches) != 1:
            raise ValueError("source distribution missing from version locks: " + name)
        package, version = matches[0]
    if package in ("torch", "torchvision"):
        index = "https://download.pytorch.org/whl/cu128/" + package + "/"
        page = Links()
        page.feed(request(index, 10_000_000).decode())
        candidates = []
        for href in page.urls:
            url, fragment = urldefrag(urljoin(index, href))
            if unquote(urlsplit(url).path.rsplit("/", 1)[-1]) != name:
                continue
            if urlsplit(url).hostname not in ("download.pytorch.org", "download-r2.pytorch.org"):
                raise ValueError("unexpected PyTorch file host")
            candidates.append((url, parse_qs(fragment)["sha256"][0]))
        if not candidates or len({sha for _, sha in candidates}) != 1:
            raise ValueError("PyTorch index has no unique digest for " + name)
        url, digest = candidates[0]
    else:
        api = "https://pypi.org/pypi/" + quote(package, safe="") + "/" + quote(version, safe="") + "/json"
        release = json.loads(request(api, 6_000_000))
        matches = [f for f in release["urls"] if f["filename"] == name and f["size"] == size]
        if len(matches) != 1 or urlsplit(matches[0]["url"]).hostname != "files.pythonhosted.org":
            raise ValueError("public release does not match Gate 1 file " + name)
        url, digest = matches[0]["url"], matches[0]["digests"]["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid SHA-256 for " + name)
    return {"file": name, "package": package, "version": version, "size": size, "url": url, "sha256": digest}


def output(path, payload):
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError("conflicting existing manifest " + path.name)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    gs, bc = [args.archive / "baselines" / b / "runs/gate1-20261203-a" for b in ("original_3dgs", "libero_bc")]
    groups = {"torch": inputs(sorted((gs / "logs").glob("torch*.log"))),
              "gs": inputs([gs / "logs/gs_deps_fetch.log"]), "bc": inputs([bc / "logs/bc_deps_fetch.log"])}
    resources = json.loads((args.archive / "reports/gate1-20261203-a/resources.json").read_text())["payload_bytes_named"]
    sizes = {"torch": resources["torch_wheelhouse_unique"], "gs": resources["gs_additional_packages"],
             "bc": resources["bc_additional_packages"]}
    installed = {(normalize(p), v) for d in (gs, bc) for p, v in
                 (line.split("==",1) for line in (d/"packages.txt").read_text().splitlines() if line)}
    for kind, files in groups.items():
        if sum(files.values()) != sizes[kind]:
            raise ValueError("archived package sizes do not match for " + kind)
    unique = {}
    for files in groups.values():
        for name, size in files.items():
            if name in unique and unique[name] != size:
                raise ValueError("ambiguous size across environments")
            unique[name] = size
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending = {name: pool.submit(distribution, name, size, installed) for name, size in unique.items()}
        indexed = {name: task.result() for name, task in pending.items()}
    for kind, files in groups.items():
        rows = [indexed[name] for name in sorted(files)]
        manifest = "torch-wheel-manifest.json" if kind == "torch" else kind + "-package-manifest.json"
        output(args.root / "logs" / manifest, rows)
        print(kind, len(rows), "verified public artifact records,", sum(r["size"] for r in rows), "bytes", flush=True)
        if kind != "torch":
            report = {"install": [{"metadata": {"name": r["package"], "version": r["version"]},
                        "download_info": {"url": r["url"], "archive_info": {"hashes": {"sha256": r["sha256"]}}}}
                        for r in rows]}
            output(args.root / "logs" / (kind + "-resolve.json"), report)


if __name__ == "__main__":
    main()
