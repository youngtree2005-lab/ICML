"""Validate every published CSV value against its identified per-view or per-step result."""
import csv
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    root = Path(__file__).resolve().parents[2]
    rid = "gate1-20261203-a"
    expected = {}
    for baseline in ("original_3dgs", "libero_bc"):
        directory = root / "baselines" / baseline / "runs" / rid
        if baseline == "original_3dgs":
            perceptual = directory / "results/lpips.json"
            for row in read(perceptual)["views"]:
                expected[baseline, row["run"], row["id"], "lpips_vgg"] = (row["lpips_vgg"], perceptual)
            for run in ("view-1", "subset-1", "subset-2"):
                path = directory / "results" / run / "metrics.json"
                for view in read(path)["views"]:
                    for metric in ("psnr_db", "ssim"):
                        expected[baseline, run, view["id"], metric] = (view[metric], path)
        else:
            for run in ("episode-0", "subset-1", "subset-2"):
                path = directory / "results" / run / "run.json"
                for ep in read(path)["episodes"]:
                    idx = str(ep["init_state"])
                    trace = path.parent / ("init_" + idx) / "steps.jsonl"
                    steps = [json.loads(line) for line in trace.read_text().splitlines()]
                    for metric, value, source in (("steps",len(steps),path),("wall_seconds",ep["wall_seconds"],path),
                            ("policy_forward_ms_mean",statistics.mean(s["forward_seconds"] for s in steps)*1000,trace)):
                        expected[baseline, run, idx, metric] = (value, source)
    with (root / "07_reproduction_results.csv").open(encoding="utf-8") as table:
        rows = list(csv.DictReader(table))
    if len(rows) != len(expected):
        raise ValueError("wrong row cardinality")
    checked = {}
    for row in rows:
        key = tuple(row[name] for name in ("baseline","repeat_id","view_or_init_id","metric"))
        value, source = expected.pop(key)
        if row["run_id"] != rid or (root/row["evidence_path"]).resolve() != source.resolve():
            raise ValueError("provenance mismatch: " + repr(key))
        if not math.isclose(float(row["value"]), value, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("value mismatch: " + repr(key))
        checked[key[0]] = checked.get(key[0],0) + 1
    if expected or checked != {"original_3dgs":21, "libero_bc":21}:
        raise ValueError("missing metric rows")
    print(json.dumps({"csv_rows_verified":len(rows),"by_baseline":checked}))


if __name__ == "__main__":
    main()
