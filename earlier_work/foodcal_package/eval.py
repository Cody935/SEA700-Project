"""M6 - Eval harness. Compares predicted grams/kcal against the weighed ground-truth set (M0).

GT file format (JSON list): [{"img": "x.jpg", "items": [{"class": "rice", "grams": 180, "kcal": 234}]}]
Matching is by class within an image (one GT item per class per image is the simple case).
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict

from .pipeline import Pipeline


def ape(pred: float, gt: float) -> float:
    return abs(pred - gt) / gt * 100.0 if gt else float("nan")


def evaluate(pipeline: Pipeline, gt_path: str) -> dict:
    gt = json.load(open(gt_path))
    per_class = defaultdict(lambda: {"mass_ape": [], "kcal_ape": []})
    detected_any, total = 0, 0
    for rec in gt:
        out = pipeline.run(rec["img"])
        by_cls = {r["item"]["class"]: r for r in out["items"]}
        for g in rec["items"]:
            total += 1
            pr = by_cls.get(g["class"])
            if pr is None:
                continue
            detected_any += 1
            per_class[g["class"]]["mass_ape"].append(ape(pr["nutrition"]["mass_g"], g["grams"]))
            if g.get("kcal") and pr["nutrition"]["kcal"] is not None:
                per_class[g["class"]]["kcal_ape"].append(ape(pr["nutrition"]["kcal"], g["kcal"]))

    report = {"detection_recall": detected_any / total if total else 0.0, "classes": {}}
    for c, d in per_class.items():
        report["classes"][c] = {
            "n": len(d["mass_ape"]),
            "mass_MAPE_%": round(st.mean(d["mass_ape"]), 1) if d["mass_ape"] else None,
            "kcal_MAPE_%": round(st.mean(d["kcal_ape"]), 1) if d["kcal_ape"] else None,
        }
    return report
