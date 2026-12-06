"""M3 - Volume. Area from mask x scale, height from food_db.csv (or depth map later).

Volume is the honest bottleneck: a single top-down photo does not show food height.
"""
from __future__ import annotations

import numpy as np

from .contracts import Item, Scale, Volume
from .nutrition import load_food_db

DEFAULT_HEIGHT_CM = 2.0          # used only when a class has no height in food_db.csv
PRIOR_UNCERTAINTY_PCT = 40.0     # wide on purpose; eval (M6) should shrink it with data


class AreaHeightPrior:
    """Backend: volume = area * class height prior. Swap for depth-integration later."""

    def __init__(self, db=None):
        self.db = db if db is not None else load_food_db()

    def estimate(self, item: Item, scale: Scale) -> Volume:
        if not scale.ok or scale.cm_per_px is None:
            raise ValueError(f"no usable scale for {item.class_name}")
        px = int(item.mask.sum())
        area = px * scale.cm_per_px ** 2
        e = self.db.get(item.class_name)
        height = e["height_cm"] if e and e["height_cm"] else DEFAULT_HEIGHT_CM
        return Volume(class_name=item.class_name, area_cm2=area, height_cm=height,
                      volume_cm3=area * height, uncertainty_pct=PRIOR_UNCERTAINTY_PCT,
                      method="area_x_height_prior")


class DepthIntegration:
    """Backend: integrate a height map (cm above plate) over the mask. Needs Scale.height_map."""

    def estimate(self, item: Item, scale: Scale) -> Volume:
        if scale.height_map is None or not scale.ok or scale.cm_per_px is None:
            raise ValueError("depth backend needs height_map and a scale")
        cell_area = scale.cm_per_px ** 2
        m = item.mask
        area = m.sum() * cell_area
        vol = float(scale.height_map[m].sum() * cell_area)
        h = float(np.median(scale.height_map[m])) if m.any() else 0.0
        return Volume(class_name=item.class_name, area_cm2=float(area), height_cm=h,
                      volume_cm3=vol, uncertainty_pct=15.0, method="depth_integration")
