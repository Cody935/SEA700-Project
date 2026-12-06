"""Rerun GrabCut for bread and fried_dough_twist with a tighter setup.

Changes vs validate_volume.py:
  - init mask: inner 60% of the food box = definite foreground, outside box = definite background,
    rest of box = probable foreground (instead of plain rectangle init)
  - clip the mask to the food box
  - keep only the largest connected component
Writes results_refined.csv and mask_spot_check_refined.jpg. Compares median h_eff with the old run.
"""
import csv
import glob
import os
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import xlrd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data", "ecustfd", "ECUSTFD-resized--master")
TYPES = {"bread", "fired_dough_twist"}
COIN_CM = 2.5

wb = xlrd.open_workbook(os.path.join(ROOT, "density.xls"))
vol = {}
for sh in wb.sheets():
    for r in range(1, sh.nrows):
        rid, typ, v, w = sh.row_values(r)[:4]
        vol[str(rid).strip()] = (str(typ).strip(), float(v), float(w))

pat = re.compile(r"^([a-zA-Z_]+?)(\d{3})([ST])\((\d+)\)$")


def refined_mask(img, box):
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    mask[y1:y2, x1:x2] = cv2.GC_PR_FGD
    cx1, cy1 = x1 + int(0.2 * (x2 - x1)), y1 + int(0.2 * (y2 - y1))
    cx2, cy2 = x2 - int(0.2 * (x2 - x1)), y2 - int(0.2 * (y2 - y1))
    mask[cy1:cy2, cx1:cx2] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    box_clip = np.zeros_like(fg)
    box_clip[y1:y2, x1:x2] = 1
    fg = fg * box_clip
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == biggest).astype(np.uint8)
    return fg


out, samples = [], []
for ann in sorted(glob.glob(os.path.join(ROOT, "Annotations", "*.xml"))):
    stem = os.path.basename(ann)[:-4]
    m = pat.match(stem)
    if not m or m.group(3) != "T":
        continue
    fid = m.group(1) + m.group(2)
    if fid not in vol or vol[fid][0] not in TYPES:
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
    img = cv2.imread(os.path.join(ROOT, "JPEGImages", root.find("filename").text.strip()))
    if img is None:
        continue
    cm_per_px = COIN_CM / (((coin[2] - coin[0]) + (coin[3] - coin[1])) / 2.0)
    fg = refined_mask(img, food)
    area = fg.sum() * cm_per_px ** 2
    typ, v, w = vol[fid]
    out.append({"id": fid, "type": typ, "view": stem, "area_cm2": round(area, 2),
                "volume_cm3": v, "h_eff_cm": round(v / area, 3) if area > 0 else ""})
    if len(samples) < 8:
        samples.append((stem, img, fg, food))

with open(os.path.join(HERE, "results_refined.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
    wr.writeheader()
    wr.writerows(out)

print(f"{'type':<18}{'n':>4}{'old median h':>14}{'new median h':>14}{'new IQR':>16}")
old = {"bread": 1.25, "fired_dough_twist": 2.08}
for t in sorted(TYPES):
    hs = sorted(float(r["h_eff_cm"]) for r in out if r["type"] == t and r["h_eff_cm"] != "")
    if not hs:
        print(f"{t:<18} no rows"); continue
    print(f"{t:<18}{len(hs):>4}{old[t]:>14.2f}{st.median(hs):>14.2f}"
          f"{f'{hs[len(hs)//4]:.2f}-{hs[(3*len(hs))//4]:.2f}':>16}")

tiles = []
for stem, img, fg, box in samples:
    vis = img.copy()
    vis[fg == 1] = (0.5 * vis[fg == 1] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    x1, y1, x2, y2 = box
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(vis, stem, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    tiles.append(cv2.resize(vis, (int(vis.shape[1] * 420 / vis.shape[0]), 420)))
row1 = np.hstack(tiles[:4]) if len(tiles) >= 4 else np.hstack(tiles)
row2 = np.hstack(tiles[4:8]) if len(tiles) >= 8 else np.zeros_like(row1)
w = min(row1.shape[1], row2.shape[1]) if len(tiles) > 4 else row1.shape[1]
sheet = np.vstack([row1[:, :w], row2[:, :w]]) if len(tiles) > 4 else row1
cv2.imwrite(os.path.join(HERE, "mask_spot_check_refined.jpg"), sheet)
print("wrote mask_spot_check_refined.jpg", sheet.shape)
