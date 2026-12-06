"""Spot-check GrabCut masks: overlay the mask (green) and coin box (blue) on a random sample.

Writes mask_spot_check.jpg in the project folder. Sample size and seed are arguments.
"""
import os
import random
import re
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data", "ecustfd", "ECUSTFD-resized--master")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)

pat = re.compile(r"^([a-zA-Z_]+?)(\d{3})([ST])\((\d+)\)$")
ann_files = [f for f in os.listdir(os.path.join(ROOT, "Annotations"))
             if f.endswith(".xml") and pat.match(f[:-4]) and pat.match(f[:-4]).group(3) == "T"]
picked = random.sample(ann_files, N)

tiles = []
for f in picked:
    root = ET.parse(os.path.join(ROOT, "Annotations", f)).getroot()
    food, coin = None, None
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        b = obj.find("bndbox")
        box = [int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if name == "coin":
            coin = box
        elif food is None:
            food = box
    img = cv2.imread(os.path.join(ROOT, "JPEGImages", root.find("filename").text.strip()))
    x1, y1, x2, y2 = food
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.grabCut(img, mask, (x1, y1, x2 - x1, y2 - y1), np.zeros((1, 65)), np.zeros((1, 65)),
                5, cv2.GC_INIT_WITH_RECT)
    fg = ((mask == 1) | (mask == 3)).astype(np.uint8)
    vis = img.copy()
    vis[fg == 1] = (0.5 * vis[fg == 1] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
    if coin:
        cv2.rectangle(vis, (coin[0], coin[1]), (coin[2], coin[3]), (255, 0, 0), 2)
    cv2.putText(vis, f[:-4], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    h = 420
    tiles.append(cv2.resize(vis, (int(vis.shape[1] * h / vis.shape[0]), h)))

cols = 4
rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
width = max(sum(t.shape[1] for t in r) for r in rows)
canvas = []
for r in rows:
    line = np.hstack([np.pad(t, ((0, 0), (0, width - sum(x.shape[1] for x in r) if t is r[-1] else 0), (0, 0)))
                      if False else t for t in r])
    if line.shape[1] < width:
        line = np.hstack([line, np.zeros((h, width - line.shape[1], 3), np.uint8)])
    canvas.append(line)
sheet = np.vstack(canvas)
out = os.path.join(HERE, "mask_spot_check.jpg")
cv2.imwrite(out, sheet)
print(out, sheet.shape)
