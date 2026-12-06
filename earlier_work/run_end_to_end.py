"""End-to-end demo: detect dishes, then estimate calories from typical servings (with a range).

Output per image: detected dish, confidence, estimated kcal range, and the ground-truth dishes
in the UECFoodPix mask for comparison. No scale or volume is used.
Usage: python run_end_to_end.py [n_images] [first_index]
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2
from ultralytics import YOLO

from foodcal.serving import load_serving_db, serving_kcal

WEIGHTS = r"C:\Users\AutoLogon\Downloads\fine-tunedSegModel.pt"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0
CONF = 0.25
EXCLUDE = {"others", "beverage"}

test_txt = glob.glob(os.path.join(HERE, "data", "**", "test1000.txt"), recursive=True)[0]
split_dir = os.path.dirname(test_txt)
base = os.path.join(split_dir, "UECFOODPIXCOMPLETE")
ids = [l.strip() for l in open(test_txt) if l.strip()][START:START + N]

cat = {}
for l in open(os.path.join(split_dir, "category.txt"), encoding="utf-8"):
    p = l.split()
    if p and p[0].isdigit():
        cat[int(p[0])] = " ".join(p[1:])

model = YOLO(WEIGHTS)
db = load_serving_db()

total_low = total_high = 0
for i in ids:
    img_p = os.path.join(base, "test", "img", i + ".jpg")
    msk_p = os.path.join(base, "test", "mask", i + ".png")
    gt_ids = sorted(int(v) for v in set(cv2.imread(msk_p)[:, :, 2].ravel()) if v in cat)
    gt_names = sorted(cat[v] for v in gt_ids if cat[v] not in EXCLUDE)

    r = model.predict(img_p, imgsz=640, conf=CONF, verbose=False)[0]
    dets = []
    for c, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        name = model.names[int(c)]
        if name in EXCLUDE:
            continue
        kcal, lo, hi, note = serving_kcal(name, db)
        dets.append((name, conf, kcal, lo, hi, note))

    print(f"\n== {i}.jpg   ground truth: {', '.join(gt_names) or 'none'}")
    if not dets:
        print("   no dishes detected above confidence", CONF)
        continue
    print(f"   {'detected':<26}{'conf':>6}{'kcal':>8}{'range':>16}")
    for name, conf, kcal, lo, hi, note in dets:
        rng = f"{lo}-{hi}" if lo is not None else "-"
        print(f"   {name:<26}{conf:>6.2f}{(kcal if kcal is not None else '-'):>8}{rng:>16}  {note}")
        if kcal is not None:
            total_low += lo
            total_high += hi

print(f"\nTotal estimated range over these {len(ids)} images: {total_low}-{total_high} kcal (sum of all detections)")
