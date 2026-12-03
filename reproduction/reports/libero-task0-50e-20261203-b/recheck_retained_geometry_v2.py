"""Recalculate outcome-independent image diagnostics from the first run's persistent RGB-D banks."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image
from spatial_geometry import GAUSSIAN, POINT, VIEWS, conditions, render


def main():
    shared, repo=map(Path,sys.argv[1:])
    ref=shared/"private/geometry"
    results={"points":[],"gaussian":[]}
    for i in range(3):
        src=ref/("init_"+str(i))
        for shift in (0.,.03):
            params=json.loads((src/("calibration_"+str(shift)+".json")).read_text())
            for (kind,count),labels in conditions().items():
                blob=(src/(kind+"_"+str(count)+".bin")).read_bytes()
                records=np.frombuffer(blob,dtype=POINT if kind=="points" else GAUSSIAN)
                assert len(records)==count
                for camera in VIEWS:
                    ref_pixels=np.asarray(Image.open(src/(str(shift)+"_"+camera+".png")))
                    px,cov=render(records,*map(np.asarray,params[camera]))
                    results[kind].append({"init_state":i,"agentview_shift_m":shift,"camera":camera,"representation":kind,
                        "entries":count,"persistent_bytes":len(blob),"budget_conditions":json.dumps(labels),
                        "coverage":cov,"normalized_rgb_mae":float(np.abs(px.astype("f4")-ref_pixels).mean()/255),
                        "bank_sha256":hashlib.sha256(blob).hexdigest(),"readout_pixel_sha256":hashlib.sha256(px.tobytes()).hexdigest(),
                        "target_pixel_sha256":hashlib.sha256(ref_pixels.tobytes()).hexdigest()})
    n=0
    for kind,rows in results.items():
        folder=repo/"reproduction/baselines"/("points" if kind=="points" else "static_gaussian")/"runs"/shared.name
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/"retained_geometry_readouts.csv"
        with path.open("w",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(rows)
        n+=len(rows)
    assert n==108
    doc=repo/"reproduction/reports"/"retained_geometry_readouts.md"
    text="# 从首次留存的 RGB-D 几何复算读出覆盖率\n\n对 3 个初态、2 个相机位置条件、2 路相机平均。覆盖率是有至少一个可见基元贡献的像素比例。\n\n| 归档大小 | 单像素点 | 各向同性 Gaussian |\n|---|---:|---:|\n"
    for budget in (5120,10240,20480):
        means=[statistics.mean(row["coverage"] for row in results[k] if row["persistent_bytes"]==budget) for k in ("points","gaussian")]
        text+=f"| {budget//1024} KiB | {100*means[0]:.2f}% | {100*means[1]:.2f}% |\n"
    text+="\n在相同字节数下，两种已实现读出送给冻结策略的可见像素比例相差很大。用于归因 Gaussian 几何之前，应加入屏幕空间覆盖相匹配的点圆盘，并保持相同的深度测试与颜色合成。完整输入下的第二目标也需先通过闭环正对照。"
    text+="[逐视角点读出](../baselines/points/runs/"+shared.name+"/retained_geometry_readouts.csv) · [逐视角 Gaussian 读出](../baselines/static_gaussian/runs/"+shared.name+"/retained_geometry_readouts.csv)\n"
    doc.write_text(text)
    print("Recomputed 108 view-specific readouts from 27 retained geometry banks and 12 retained reference images.")


if __name__=="__main__":
    main()
