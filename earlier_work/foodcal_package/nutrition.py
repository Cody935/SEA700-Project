"""M4 - Nutrition map. volume -> mass (density) -> kcal/macros, driven by food_db.csv.

food_db.csv has one row per model class. Blank fields mean "not filled in yet":
those items report no kcal and a warning, instead of silently getting a wrong number.
Only rows with verified=yes should be used for reported results.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, Optional

from .contracts import Nutrition, Volume

DB_PATH = os.path.join(os.path.dirname(__file__), "food_db.csv")
EXCLUDED = {"others", "beverage"}          # non-food classes: never produce kcal


def _f(x: str) -> Optional[float]:
    return float(x) if x.strip() else None


def load_food_db(path: str = DB_PATH) -> Dict[str, dict]:
    db = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            db[row["class"].strip()] = {
                "density": _f(row["density_g_cm3"]),
                "kcal_g": _f(row["kcal_per_g"]),
                "protein_g": _f(row["protein_g_per_g"]),
                "carb_g": _f(row["carb_g_per_g"]),
                "fat_g": _f(row["fat_g_per_g"]),
                "height_cm": _f(row["height_cm"]),
                "verified": row["verified"].strip().lower() == "yes",
            }
    return db


class DBNutrition:
    def __init__(self, db: Optional[Dict[str, dict]] = None):
        self.db = db if db is not None else load_food_db()

    def estimate(self, vol: Volume) -> Nutrition:
        if vol.class_name in EXCLUDED:
            return Nutrition(class_name=vol.class_name, mass_g=0.0, kcal=0.0,
                             warnings=["non-food class: excluded"])
        e = self.db.get(vol.class_name)
        if e is None or e["density"] is None or e["kcal_g"] is None:
            return Nutrition(class_name=vol.class_name, mass_g=0.0, kcal=None,
                             warnings=["no density/kcal in food_db.csv"])
        mass = vol.volume_cm3 * e["density"]
        w = [] if e["verified"] else ["values not verified against USDA"]
        return Nutrition(class_name=vol.class_name, mass_g=mass,
                         kcal=mass * e["kcal_g"],
                         protein_g=mass * (e["protein_g"] or 0.0),
                         carb_g=mass * (e["carb_g"] or 0.0),
                         fat_g=mass * (e["fat_g"] or 0.0),
                         warnings=w)
