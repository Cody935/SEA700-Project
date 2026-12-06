"""Data contracts between pipeline modules. Every module reads/writes only these types.

Swapping a backend (e.g. coin scale -> depth scale) never requires changing a contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class Item:
    """M1 output: one detected food item."""
    class_name: str
    conf: float
    box: Tuple[float, float, float, float]          # x1, y1, x2, y2 in px
    mask: np.ndarray                                 # HxW bool, original image size


@dataclass
class Scale:
    """M2 output. Exactly one of cm_per_px / height_map is normally set."""
    ok: bool
    method: str
    cm_per_px: Optional[float] = None                # top-down scale (reference object)
    height_map: Optional[np.ndarray] = None          # HxW cm above plate (depth-based)
    warning: str = ""


@dataclass
class Volume:
    """M3 output: per-item geometry."""
    class_name: str
    area_cm2: float
    height_cm: float
    volume_cm3: float
    uncertainty_pct: float                           # +/- relative error estimate
    method: str


@dataclass
class Nutrition:
    """M4 output: per-item nutrition."""
    class_name: str
    mass_g: float
    kcal: Optional[float]                            # None if class not in food DB
    protein_g: Optional[float] = None
    carb_g: Optional[float] = None
    fat_g: Optional[float] = None
    warnings: list = field(default_factory=list)


def to_dict(obj) -> dict:
    """JSON-safe dict (drops big arrays). Use for logging / the app / eval output."""
    out = {}
    for k, v in obj.__dict__.items():
        if isinstance(v, np.ndarray):
            continue
        out[k] = v
    return out
