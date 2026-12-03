"""Compare a rebuilt native smoke run with its archived Gate 1 evidence."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def packages(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line:
            name, version = line.split("==", 1)
            key = re.sub(r"[-_.]+", "-", name).lower()
            if key in rows:
                raise ValueError("duplicate distribution " + key)
            rows[key] = version
    return rows


def package_comparison(current, reference):
    curr, ref = packages(current), packages(reference)
    differences = {k: {"reference": ref.get(k), "current": curr.get(k)}
                   for k in sorted(curr.keys() | ref.keys()) if curr.get(k) != ref.get(k)}
    return {"reference_count": len(ref), "current_count": len(curr), "differences": differences}


def asset_rows(asset):
    rows = {}
    for group, record in asset.items():
        for f in record["files"]:
            key = group + "/" + f["member"]
            if key in rows:
                raise ValueError("duplicate scene member " + key)
            rows[key] = [f["bytes"], f["crc32"], f["sha256"]]
    return rows


def gs_comparison(root, ref, source):
    current, reference = read(source / "metrics.json"), read(ref / "results/view-1/metrics.json")
    current_assets = asset_rows(read(root / "assets/train-gate1/asset_hashes.json"))
    reference_assets = asset_rows(read(ref / "results/asset_hashes.json"))
    if len(current["views"]) != 1 or len(reference["views"]) != 1:
        raise ValueError("expected exactly one held-out view")
    a, b = current["views"][0], reference["views"][0]
    metrics = {k: {"current": a[k], "reference": b[k], "abs_delta": abs(a[k] - b[k])}
               for k in ("psnr_db", "ssim")}
    hashes = {k: sha256(source / ("0_" + k + ".png")) for k in ("gt", "render")}
    checks = {"input_member_hashes": current_assets == reference_assets,
              "pngs_match_current_record": hashes == a["sha256_png"],
              "pngs_match_gate1": hashes == b["sha256_png"],
              "physical_gpu_4": current["physical_gpu"] == 4,
              "source": current["source_commit"] == reference["source_commit"],
              "same_camera_and_image_shape": all(a[k] == b[k] for k in
                      ("id", "shape_chw", "fx", "fy", "world_to_camera", "camera_center")),
              "scene_and_renderer": all(current[k] == reference[k] for k in
                      ("gaussians", "parameter_shapes", "gaussian_parameter_bytes", "active_sh_degree",
                       "separate_sh", "split", "resolution_factor", "total_test_views", "torch", "cuda_runtime")),
              "same_metrics": all(d["abs_delta"] == 0 for d in metrics.values())}
    return checks, {"camera": a["id"], "shape_chw": a["shape_chw"], "gaussians": current["gaussians"],
                    "input_members": len(current_assets), "sha256_png": hashes, "metrics": metrics,
                    "source_commit": current["source_commit"], "wall_seconds": current["wall_seconds"],
                    "peak_allocated_mib": current["peak_allocated_mib"]}


def bc_comparison(root, ref, source):
    current, reference = read(source / "run.json"), read(ref / "results/native-forward/run.json")
    a, b = current["first_forward"], reference["first_forward"]
    action, prior = a["action"], b["action"]
    if len(action) != 7 or len(prior) != 7 or not all(math.isfinite(v) for v in action + prior):
        raise ValueError("expected seven finite native action components")
    delta = max(abs(i - j) for i, j in zip(action, prior))
    device = current["device"]
    checks = {"complete": current["state"] == "complete",
              "physical_gpu_5": device["physical_gpu"] == 5 and device["cuda_uuid_matches"],
              "renderer_ready": device["renderer"] == "osmesa" and device["osmesa_library_loadable"],
              "same_demo": current["demo"] == reference["demo"],
              "same_inputs_and_stack": all(current[k] == reference[k] for k in
                      ("source_commit", "seed", "weight_kind", "checkpoint_sha256", "torch", "cuda_runtime",
                       "dataset_sequences", "control_inputs")),
              "random_weights_and_inference": current["weight_kind"] == "seeded_initialization"
                      and current["checkpoint_sha256"] is None and not current["episodes"]
                      and current["subset_success_fraction"] is None,
              "same_action": a["shape"] == b["shape"] == [1, 7] and delta == 0}
    return checks, {"action": action, "reference_action": prior, "max_abs_action_delta": delta,
                    "demo_sha256": current["demo"]["file_sha256"], "dataset_sequences": current["dataset_sequences"],
                    "source_commit": current["source_commit"], "seed": current["seed"],
                    "weight_kind": current["weight_kind"], "task_success_rate": None,
                    "forward_seconds": a["seconds"], "peak_allocated_mib": a["peak_allocated_mib"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="original reproduction directory")
    parser.add_argument("--baseline", choices=("original_3dgs", "libero_bc"), required=True)
    parser.add_argument("--label", help="acceptance output directory within the baseline")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gs = args.baseline == "original_3dgs"
    short = "gs" if gs else "bc"
    label = args.label or ("accept-one" if gs else "accept-forward")
    ref = args.reference / "baselines" / args.baseline / "runs/gate1-20261203-a"
    source = args.run / "runs" / args.baseline / label
    compare = gs_comparison if gs else bc_comparison
    checks, observations = compare(args.run, ref, source)
    packages_report = package_comparison(args.run / "logs" / (short + "_packages.txt"), ref / "packages.txt")
    checks["same_installed_versions"] = not packages_report["differences"]
    result = {"baseline": args.baseline, "run_id": args.run.name, "reference_run": "gate1-20261203-a",
              "passed": all(checks.values()), "checks": checks, "packages": packages_report, **observations}
    data = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output.exists() and args.output.read_text() != data:
        raise ValueError("choose a new output path for changed evidence")
    args.output.write_text(data)
    print(json.dumps({"baseline": args.baseline, "passed": result["passed"],
                      "failed_checks": [k for k, v in checks.items() if not v],
                      "package_differences": packages_report["differences"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
