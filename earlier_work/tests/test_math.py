"""Model-free tests: run without torch/ultralytics. Covers the scale -> area -> volume -> kcal chain."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from foodcal.contracts import Item, Scale
from foodcal.scale import cm_per_px_from_box
from foodcal.volume import AreaHeightPrior
from foodcal.nutrition import DBNutrition

TEST_DB = {
    "rice": {"density": 0.8, "kcal_g": 1.3, "protein_g": 0.027, "carb_g": 0.28,
             "fat_g": 0.003, "height_cm": 2.0, "verified": True},
    "sushi": {"density": None, "kcal_g": None, "protein_g": None, "carb_g": None,
              "fat_g": None, "height_cm": None, "verified": False},
}


def test_scale():
    cm_px, warn = cm_per_px_from_box((100, 100, 300, 300), 26.0, 640, 480)
    assert abs(cm_px - 26.0 / 200) < 1e-9 and warn == ""
    _, warn = cm_per_px_from_box((0, 100, 200, 300), 26.0, 640, 480)
    assert "edge" in warn


def test_chain_rice():
    # 10x10 px mask at 0.1 cm/px -> 1 cm^2; rice height 2 cm -> 2 cm^3 -> 1.6 g -> 2.08 kcal
    mask = np.zeros((50, 50), bool); mask[:10, :10] = True
    item = Item("rice", 0.9, (0, 0, 10, 10), mask)
    scale = Scale(ok=True, method="fixed", cm_per_px=0.1)
    vol = AreaHeightPrior(TEST_DB).estimate(item, scale)
    assert abs(vol.area_cm2 - 1.0) < 1e-9 and abs(vol.volume_cm3 - 2.0) < 1e-9
    nut = DBNutrition(TEST_DB).estimate(vol)
    assert abs(nut.mass_g - 1.6) < 1e-9
    assert abs(nut.kcal - 1.6 * 1.3) < 1e-9
    assert nut.warnings == []


def test_unfilled_class_flagged():
    mask = np.ones((4, 4), bool)
    item = Item("sushi", 0.5, (0, 0, 4, 4), mask)
    vol = AreaHeightPrior(TEST_DB).estimate(item, Scale(True, "fixed", 1.0))
    nut = DBNutrition(TEST_DB).estimate(vol)
    assert nut.kcal is None and nut.warnings


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
