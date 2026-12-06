"""Measure detection/segmentation of the fine-tuned model on the UECFoodPixComplete test set.

Simplification: ground truth has one mask per class per image (no instance separation), so this
measures class-level detection. A predicted mask is a true positive if its mask IoU with the GT
mask of the same class in that image is >= 0.5 and that GT is not already matched.
'others' and 'beverage' are excluded (non-food catch-alls).

Writes detection_eval.json and prints progress every 50 images.
Usage: python eval_detection.py [limit]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = r"C:\Users\AutoLogon\Downloads\fine-tunedSegModel.pt"
EXCLUDE = {"others", "beverage"}
IOU_T = 0.5
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9

test_txt = glob.glob(os.path.join(HERE, "data", "**", "test1000.txt"), recursive=True)[0]
split_dir = os.path.dirname(test_txt)
base = os.path.join(split_dir, "UECFoodPIXCOMPLETE")
ids = [l.strip() for l in open(test_txt) if l.strip()][:LIMIT]

cat = {}
for l in open(os.path.join(split_dir, "category.txt"), encoding="utf-8"):
    p = l.split()
    if p and p[0].isdigit():
        cat[int(p[0])] = " ".join(p[1:])

model = YOLO(WEIGHTS)
names = model.names                       # model index -> name
name_to_idx = {v: k for k, v in names.items()}
# GT category id c corresponds to the model class with the same name
gt_name = {cid: n for cid, n in cat.items()}

records = defaultdict(list)               # class name -> list of (conf, is_tp)
n_gt = defaultdict(int)
n_images = 0

for k, i in enumerate(ids, 1):
    img_p = os.path.join(base, "test", "img", i + ".jpg")
    msk_p = os.path.join(base, "test", "mask", i + ".png")
    gt_lbl = cv2.imread(msk_p)[:, :, 2]
    h, w = gt_lbl.shape
    gt = {}
    for cid in np.unique(gt_lbl):
        if cid == 0 or cid not in gt_name or gt_name[cid] in EXCLUDE:
            continue
        gt[gt_name[cid]] = (gt_lbl == cid)
        n_gt[gt_name[cid]] += 1
    r = model.predict(img_p, imgsz=640, conf=0.05, retina_masks=True, verbose=False)[0]
    preds = []
    if r.masks is not None and len(r.boxes):
        masks = r.masks.data.cpu().numpy() > 0.5
        for c, conf, m in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), masks):
            name = names[int(c)]
            if name in EXCLUDE:
                continue
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            preds.append((name, conf, m))
    used = set()
    for name, conf, m in sorted(preds, key=lambda x: -x[1]):
        tp = False
        if name in gt and name not in used:
            inter = np.logical_and(m, gt[name]).sum()
            union = np.logical_or(m, gt[name]).sum()
            if union and inter / union >= IOU_T:
                tp = True
                used.add(name)
        records[name].append((conf, tp))
    n_images += 1
    if k % 50 == 0:
        print(f"{k}/{len(ids)} images done", flush=True)

aps = {}
for name, cnt in n_gt.items():
    recs = sorted(records.get(name, []), key=lambda x: -x[0])
    tp = np.array([t for _, t in recs], dtype=float)
    fp = 1 - tp
    if len(tp) == 0:
        aps[name] = 0.0
        continue
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    rec = ctp / cnt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for j in range(len(mpre) - 2, -1, -1):
        mpre[j] = max(mpre[j], mpre[j + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    aps[name] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

# operational view at conf >= 0.25
op_tp, op_pred, op_gt = 0, 0, sum(n_gt.values())
for name, recs in records.items():
    for conf, tp in recs:
        if conf >= 0.25:
            op_pred += 1
            op_tp += int(tp)

summary = {
    "images": n_images,
    "classes_with_gt": len(n_gt),
    "mAP50_mask_class_level": round(float(np.mean(list(aps.values()))), 4) if aps else None,
    "precision_at_0.25": round(op_tp / op_pred, 4) if op_pred else None,
    "recall_at_0.25": round(op_tp / op_gt, 4) if op_gt else None,
    "per_class_AP50": {k: round(v, 3) for k, v in sorted(aps.items(), key=lambda x: x[1])},
    "gt_images_per_class": dict(sorted(n_gt.items())),
}
with open(os.path.join(HERE, "detection_eval.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in summary.items() if k not in ("per_class_AP50", "gt_images_per_class")}, indent=2))
