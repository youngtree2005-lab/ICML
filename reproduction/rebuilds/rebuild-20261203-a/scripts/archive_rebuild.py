"""Stage both completed acceptance runs and their receipts for a server-side Git commit."""
import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, (dict, list)):
        value = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    data = value.encode() if isinstance(value, str) else value
    if path.exists() and path.read_bytes() != data:
        raise ValueError("different existing evidence at " + str(path))
    path.write_bytes(data)


def cleaned(path, root, shared):
    text = path.read_text(errors="replace")
    for source, target in ((str(root), "${RUN}"), (str(shared), "${SHARED}"), (str(Path.home()), "${HOME}")):
        text = text.replace(source, target)
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"/tmp/(?:pip|tmp)[-_][\w.-]+", "/tmp/<build>", text)
    text = re.sub(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27,}", "<GPU-UUID>", text, flags=re.I)
    if re.search(r"-----BEGIN [^\n]*PRIVATE KEY|\b(?:github_pat_|gh[opusr]_)[A-Za-z0-9_]{12,}|https?://[^/\s]+:[^/\s]+@", text, re.I):
        raise ValueError("unexpected sensitive material in " + path.name)
    return text


def sums(directory):
    paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    content = "".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " +
                      p.relative_to(directory).as_posix() + "\n" for p in paths)
    save(directory / "SHA256SUMS", content)


def timestamp(path):
    return path.read_text().strip()


def elapsed(start, end):
    return (datetime.fromisoformat(end.replace("Z", "+00:00")) -
            datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("shared", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    root, shared, ref = args.run.resolve(), args.shared.resolve(), args.reference.resolve()
    dest = root / "evidence/reproduction"
    common = dest / "rebuilds" / root.name
    labels = {"gs": ("original_3dgs", "accept-one", "metrics.json"),
              "bc": ("libero_bc", "accept-forward", "run.json")}
    baseline_dirs = {k: dest / "baselines" / row[0] / "runs" / root.name for k, row in labels.items()}
    for k, (name, label, output_name) in labels.items():
        folder = baseline_dirs[k]
        summary = read(root / "logs" / (k + "_comparison.json"))
        if not summary["passed"] or not (root / "jobs" / (k + "_rebuild_accept.exit")).read_text().strip() == "0":
            raise ValueError("acceptance incomplete for " + name)
        save(folder / "comparison.json", summary)
        save(folder / "runtime.json", read(root / "logs" / (k + "_runtime.json")))
        save(folder / "results" / label / output_name, cleaned(root / "runs" / name / label / output_name, root, shared))
        save(folder / "packages.txt", (root / "logs" / (k + "_packages.txt")).read_bytes())
        save(folder / "configuration/packages.json", read(root / "logs" / (k + "-package-manifest.json")))
        save(folder / "configuration/smoke_config.json", (root / "records/baselines" / name / "smoke_config.json").read_bytes())
    save(baseline_dirs["gs"] / "results/asset_hashes.json", read(root / "assets/train-gate1/asset_hashes.json"))
    save(baseline_dirs["gs"] / "configuration/metric_weights.json", read(root / "logs/lpips_weights.json"))
    save(baseline_dirs["gs"] / "configuration/cuda_components.json", read(root / "cache/bootstrap/cuda_components.json"))
    save(baseline_dirs["bc"] / "configuration/verified_inputs.json", read(root / "logs/bc_verified_inputs.json"))
    terminal = {}
    for begin in sorted((root / "jobs").glob("*.started")):
        job = begin.stem
        if job == "samples":
            continue
        group = "gs" if job.startswith("gs_") or job in ("cuda_tools", "metric_weights") else (
            "bc" if job.startswith("bc_") or job == "private_mesa" else "common")
        folder = baseline_dirs.get(group, common)
        end, status = [root / "jobs" / (job + suffix) for suffix in (".finished", ".exit")]
        if not end.is_file() or not status.is_file():
            raise ValueError("pending job " + job)
        record = {"queued_utc": timestamp(begin), "finished_utc": timestamp(end), "exit": int(timestamp(status))}
        terminal[job] = record
        save(folder / "logs" / (job + ".log"), cleaned(root / "logs" / (job + ".log"), root, shared))
    save(common / "jobs.json", terminal)
    save(common / "platform.json", read(root / "logs/rebuild_platform.json"))
    for f in ("torch-wheel-manifest.json", "python-bootstrap-lock.json", "python-bootstrap-explicit.txt"):
        save(common / "manifests" / f, (root / "logs" / f).read_bytes())
    scripts = ("accept_rebuild.sh", "after.sh", "bootstrap.py", "sources.sh", "recover_libero.py",
               "fetch_locked_packages.py", "restore_wheel_manifests.py", "lock_python_bootstrap_v2.py",
               "prefetch_torch_ranges.py", "restore_python.sh", "core_install.sh", "install_extra.sh",
               "build_gs.sh", "native_smoke.sh", "lpips_assets.py", "verify_rebuild.py",
               "sample_resources.py")
    for f in scripts:
        save(common / "scripts" / f, (root / "tools" / f).read_bytes())
    save(common / "scripts/archive_rebuild.py", Path(__file__).read_bytes())
    save(common / "README.md", (root / "tools/rebuild_runbook.md").read_bytes())
    payload = read(ref / "reports/gate1-20261203-a/resources.json")["payload_bytes_named"]
    times = {}
    for k in labels:
        start = timestamp(root / "logs" / (k + "_accept.start"))
        end = terminal[k + "_rebuild_accept"]["finished_utc"]
        times[k] = {"start": start, "end": end, "elapsed_seconds": elapsed(start, end)}
    sample_file = root / "logs/resource_samples.jsonl"
    samples = [json.loads(row) for row in sample_file.read_text().splitlines() if row]
    save(common / "logs/resource_samples.jsonl", "".join(json.dumps(row) + "\n" for row in samples))
    resources = {"limits": {"transfer_gib": 12, "scratch_gib": 40, "gpu_hours_per_card": 0.5},
                 "acceptance_process_windows": times, "scratch_sampled_max_bytes": max(row["root_allocated_bytes"] for row in samples),
                 "sample_count": len(samples), "first_sample_utc": samples[0]["utc"], "last_sample_utc": samples[-1]["utc"],
                 "scratch_last_sample_bytes": samples[-1]["root_allocated_bytes"],
                 "reference_named_payload_bytes": payload, "unique_conda_package_bytes": sum(
                     x["size"] for x in read(root / "logs/python-bootstrap-lock.json")),
                 "network_meter": "Named artifacts are available. Instance-wide wire traffic and transient network overhead were not continuously metered.",
                 "gpu_meter": "Windows include GPU probe and native acceptance. Dependency waiting is excluded. CUDA compilation includes a separate import/device-capability check."}
    save(common / "resources.json", resources)
    for path in [common, *baseline_dirs.values()]:
        sums(path)
    print("staged", len(list(dest.rglob("SHA256SUMS"))), "checksum manifests")


if __name__ == "__main__":
    main()
