"""Run the pipeline on a few UECFoodPixComplete test images and compare predicted area with GT mask area.

Plate diameter is an assumption (26 cm). GT masks: red channel holds the class id.
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2
import numpy as np

from foodcal.detect import YoloSegDetector
from foodcal.scale import PlateScale
from foodcal.volume import AreaHeightPrior
from foodcal.nutrition import DBNutrition
from foodcal.pipeline import Pipeline

WEIGHTS = r"C:\Users\AutoLogon\Downloads\fine-tunedSegModel.pt"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
PLATE_CM = 26.0

test_txt = glob.glob(os.path.join(HERE, "data", "**", "test1000.txt"), recursive=True)[0]
split_dir = os.path.dirname(test_txt)
base = os.path.join(split_dir, "UECFoodPIXCOMPLETE")
ids = [l.strip() for l in open(test_txt) if l.strip()][:N]

cat = {}
for l in open(os.path.join(split_dir, "category.txt"), encoding="utf-8"):
    parts = l.split()
    if parts and parts[0].isdigit():
        cat[int(parts[0])] = " ".join(parts[1:])
name_to_id = {v: k for k, v in cat.items()}

pipe = Pipeline(YoloSegDetector(WEIGHTS, imgsz=640, conf=0.25),
                PlateScale(PLATE_CM), AreaHeightPrior(), DBNutrition())
scaler = pipe.scaler

for i in ids:
    img = os.path.join(base, "test", "img", i + ".jpg")
    msk = os.path.join(base, "test", "mask", i + ".png")
    out = pipe.run(img)
    scale = scaler.estimate(img)
    gt = cv2.imread(msk)[:, :, 2]  # red channel = class id
    print(f"\n== {i}.jpg  scale: {scale.method} ok={scale.ok} "
          f"cm/px={scale.cm_per_px and round(scale.cm_per_px, 4)} {scale.warning}")
    if out["warnings"]:
        print("  warnings:", out["warnings"])
    if not out["items"]:
        print("  no items:", out.get("total_kcal"))
        continue
    print(f"  {'detected':<26}{'conf':>6}{'pred cm2':>10}{'GT cm2':>10}{'kcal':>9}")
    for r in out["items"]:
        cname = r["item"]["class"]
        cid = name_to_id.get(cname)
        gt_cm2 = (np.sum(gt == cid) * scale.cm_per_px ** 2) if (cid and scale.cm_per_px) else float("nan")
        kcal = r["nutrition"]["kcal"]
        print(f"  {cname:<26}{r['item']['conf']:>6.2f}{r['volume']['area_cm2']:>10.1f}"
              f"{gt_cm2:>10.1f}{('-' if kcal is None else f'{kcal:.0f}'):>9}")
