"""Independently recompute PSNR and SSIM from the seven private PNG pairs on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def pixels(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("PNG hash mismatch")
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"),dtype=np.float64)/255


def scores(x,y):
    kernel = np.exp(-0.5*(np.arange(-5,6,dtype=np.float64)/1.5)**2)
    kernel /= kernel.sum()
    def blur(data):
        return cv2.sepFilter2D(data,cv2.CV_64F,kernel,kernel,borderType=cv2.BORDER_CONSTANT)
    a,b=blur(x),blur(y)
    aa,bb,ab=a*a,b*b,a*b
    variance_x,variance_y,covariance=blur(x*x)-aa,blur(y*y)-bb,blur(x*y)-ab
    ssim=((2*ab+0.01**2)*(2*covariance+0.03**2))/((aa+bb+0.01**2)*(variance_x+variance_y+0.03**2))
    return -10*math.log10(np.mean((x-y)**2)),float(ssim.mean())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    rows=[]
    for run in ("view-1","subset-1","subset-2"):
        directory=args.runs/run
        metadata=json.loads((directory/"metrics.json").read_text())
        for i,view in enumerate(metadata["views"]):
            prediction,reference=[pixels(directory/(str(i)+"_"+name+".png"),view["sha256_png"][name]) for name in ("render","gt")]
            psnr,ssim=scores(prediction,reference)
            rows.append({"run":run,"id":view["id"],"psnr_db_float64":psnr,"ssim_float64":ssim,
                         "psnr_abs_delta":abs(psnr-view["psnr_db"]),"ssim_abs_delta":abs(ssim-view["ssim"])})
    delta_psnr=max(r["psnr_abs_delta"] for r in rows)
    delta_ssim=max(r["ssim_abs_delta"] for r in rows)
    if len(rows)!=7 or delta_psnr>1e-4 or delta_ssim>5e-4:
        raise ValueError("CPU pixel scores outside predeclared tolerance: "+repr((delta_psnr,delta_ssim)))
    result={"implementation":"NumPy float64 MSE and OpenCV float64 separable 11x11 sigma=1.5 Gaussian, zero padding",
            "device":"CPU","max_abs_delta_psnr_db":delta_psnr,"max_abs_delta_ssim":delta_ssim,
            "psnr_abs_tolerance_db":1e-4,"ssim_abs_tolerance":5e-4,"pairs":rows}
    with args.output.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")
    print("CPU PNG pairs",len(rows),"maximum PSNR and SSIM deviations",delta_psnr,delta_ssim)


if __name__=="__main__":
    main()
