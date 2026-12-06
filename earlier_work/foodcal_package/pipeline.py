"""Wiring only. Each stage is injected, so any backend can be swapped or ablated.

Usage (Colab or local):
    from foodcal.pipeline import Pipeline
    from foodcal.detect import YoloSegDetector
    from foodcal.scale import PlateScale
    from foodcal.volume import AreaHeightPrior
    from foodcal.nutrition import DBNutrition

    p = Pipeline(YoloSegDetector("best.pt"), PlateScale(26.0), AreaHeightPrior(), DBNutrition())
    result = p.run("meal.jpg")
"""
from __future__ import annotations

from .contracts import Item, Nutrition, Scale, Volume, to_dict


class Pipeline:
    def __init__(self, detector, scaler, volumer, nutrition):
        self.detector = detector
        self.scaler = scaler
        self.volumer = volumer
        self.nutrition = nutrition

    def run(self, image_path: str) -> dict:
        items: list[Item] = self.detector.detect(image_path)                  # M1
        scale: Scale = self.scaler.estimate(image_path)                       # M2
        warnings = [scale.warning] if scale.warning else []
        if not items:
            return {"image": image_path, "items": [], "total_kcal": 0.0, "warnings": ["no food detected"] + warnings}
        if not scale.ok:
            return {"image": image_path, "items": [], "total_kcal": None, "warnings": [f"scale failed: {scale.warning}"]}

        rows = []
        for it in items:
            vol: Volume = self.volumer.estimate(it, scale)                    # M3
            nut: Nutrition = self.nutrition.estimate(vol)                     # M4
            rows.append({"item": {"class": it.class_name, "conf": round(it.conf, 3),
                                  "box": [round(v, 1) for v in it.box]},
                         "volume": to_dict(vol), "nutrition": to_dict(nut)})

        total = sum(r["nutrition"]["kcal"] or 0.0 for r in rows)
        return {"image": image_path, "items": rows, "total_kcal": round(total, 1),
                "warnings": warnings}
