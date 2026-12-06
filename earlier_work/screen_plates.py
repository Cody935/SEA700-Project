"""Screen UECFoodPix test images for a visible, round, fully-in-frame plate.

Flags a plate candidate when YOLO-World 'plate' confidence >= 0.5, the box is roughly round
(aspect 0.85-1.15) and does not touch the image edge. Heuristic only: check flagged images by eye.
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2

from foodcal.scale import PlateScale

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
test_txt = glob.glob(os.path.join(HERE, "data", "**", "test1000.txt"), recursive=True)[0]
split_dir = os.path.dirname(test_txt)
base = os.path.join(split_dir, "UECFoodPIXCOMPLETE")
ids = [l.strip() for l in open(test_txt) if l.strip()][:N]

ps = PlateScale(26.0)
flagged = []
for i in ids:
    img = os.path.join(base, "test", "img", i + ".jpg")
    h, w = cv2.imread(img).shape[:2]
    r = ps.det.predict(img, conf=0.15, verbose=False)[0]
    if len(r.boxes) == 0:
        continue
    k = r.boxes.conf.argmax()
    conf = float(r.boxes.conf[k])
    x1, y1, x2, y2 = (float(v) for v in r.boxes.xyxy[k].tolist())
    bw, bh = x2 - x1, y2 - y1
    aspect = min(bw, bh) / max(bw, bh)
    edge = x1 < 3 or y1 < 3 or x2 > w - 3 or y2 > h - 3
    if conf >= 0.5 and 0.85 <= aspect / 1.0 and aspect <= 1.15 and not edge:
        flagged.append((i, round(conf, 2), round(aspect, 2), int(bw), int(bh)))
    if conf >= 0.5 and aspect >= 0.85 and not edge:
        pass

print(f"screened {len(ids)} images, flagged {len(flagged)}")
for row in flagged:
    print("  id=%s conf=%s aspect=%s box=%dx%d" % row)
