"""Calorie estimate from typical serving sizes (no volume, no scale needed).

Each class maps to serving_db.csv: typical serving grams, kcal per 100 g, and a +/- range.
Values are estimates (verified = no) and must be checked before the report cites them.
'others' and 'beverage' are excluded.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, Optional, Tuple

DB_PATH = os.path.join(os.path.dirname(__file__), "serving_db.csv")
EXCLUDED = {"others", "beverage"}


def load_serving_db(path: str = DB_PATH) -> Dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["class"].strip(): {
            "serving_g": float(r["serving_g"]),
            "kcal_100g": float(r["kcal_per_100g"]),
            "range_pct": float(r["range_pct"]),
            "verified": r["verified"].strip().lower() == "yes",
        } for r in csv.DictReader(fh)}


def serving_kcal(class_name: str, db: Optional[Dict[str, dict]] = None
                 ) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    """Return (kcal, low, high, note). kcal None for excluded or unknown classes."""
    db = db if db is not None else load_serving_db()
    if class_name in EXCLUDED:
        return None, None, None, "non-food class"
    e = db.get(class_name)
    if e is None:
        return None, None, None, "no serving entry"
    kcal = e["serving_g"] * e["kcal_100g"] / 100.0
    r = e["range_pct"] / 100.0
    note = "" if e["verified"] else "estimate, not verified"
    return round(kcal), round(kcal * (1 - r)), round(kcal * (1 + r)), note
