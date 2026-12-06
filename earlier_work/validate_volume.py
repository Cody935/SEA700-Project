"""Validate the area x height volume method on ECUSTFD.

For each top-view image (filename contains 'T('):
  - coin bbox gives the scale (coin diameter 25.0 mm = 2.5 cm)
  - food bbox seeds GrabCut -> food mask -> top-view area in cm^2
  - measured volume from density.xls (sheet values are labelled mm^3 but behave as cm^3)
  - effective height h_eff = measured volume / area

Outputs results.csv and a per-type summary. Heuristic: GrabCut on bboxes, coin bbox may be loose.
"""
import csv
import glob
import os
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np
import xlrd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data", "ecustfd", "ECUSTFD-resized--master")
COIN_CM = 2.5
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9

wb = xlrd.open_workbook(os.path.join(ROOT, "density.xls"))
vol = {}
for sh in wb.sheets():
    for r in range(1, sh.nrows):
        rid, typ, v, w = sh.row_values(r)[:4]
        vol[str(rid).strip()] = (str(typ).strip(), float(v), float(w))

pat = re.compile(r"^([a-zA-Z_]+?)(\d{3})([ST])\((\d+)\)$")
out = []
files = sorted(glob.glob(os.path.join(ROOT, "Annotations", "*.xml")))
n_done = 0
for ann in files:
    stem = os.path.basename(ann)[:-4]
    m = pat.match(stem)
    if not m or m.group(3) != "T":
        continue
    fid = m.group(1) + m.group(2)
    if fid not in vol:
        continue
    root = ET.parse(ann).getroot()
    food, coin = None, None
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        b = obj.find("bndbox")
        box = [int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if name == "coin":
            coin = box
        elif food is None:
            food = box
    if food is None or coin is None:
        continue
    img_path = os.path.join(ROOT, "JPEGImages", root.find("filename").text.strip())
    img = cv2.imread(img_path)
    if img is None:
        continue
    cw, ch = coin[2] - coin[0], coin[3] - coin[1]
    cm_per_px = COIN_CM / ((cw + ch) / 2.0)

    x1, y1, x2, y2 = food
    mask = np.zeros(img.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, (x1, y1, x2 - x1, y2 - y1), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    fg = (mask == 1) | (mask == 3)
    area = fg.sum() * cm_per_px ** 2
    typ, v, w = vol[fid]
    out.append({"id": fid, "type": typ, "view": stem, "cm_per_px": round(cm_per_px, 5),
                "area_cm2": round(area, 2), "volume_cm3": v, "weight_g": w,
                "h_eff_cm": round(v / area, 3) if area > 0 else ""})
    n_done += 1
    if n_done >= LIMIT:
        break

with open(os.path.join(HERE, "results.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
    wr.writeheader()
    wr.writerows(out)

by_type = defaultdict(list)
for r in out:
    if r["h_eff_cm"] != "":
        by_type[r["type"]].append(r)
print(f"top-view images processed: {len(out)}")
print(f"{'type':<18}{'n':>4}{'median h_eff':>14}{'IQR h_eff':>14}{'median vol':>12}")
for t, rs in sorted(by_type.items()):
    hs = sorted(float(r["h_eff_cm"]) for r in rs)
    q1, q3 = hs[len(hs) // 4], hs[(3 * len(hs)) // 4]
    print(f"{t:<18}{len(rs):>4}{st.median(hs):>14.2f}{f'{q1:.2f}-{q3:.2f}':>14}"
          f"{st.median(float(r['volume_cm3']) for r in rs):>12.1f}")
