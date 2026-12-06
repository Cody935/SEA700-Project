"""M2 - Scale / calibration. Backends: reference object (plate/coin) now; depth model later.

Both return a Scale contract, so M3 does not care which one ran.
"""
from __future__ import annotations

from typing import Optional, Protocol, Tuple

from .contracts import Scale


class ScaleEstimator(Protocol):
    def estimate(self, image_path: str) -> Scale: ...


def cm_per_px_from_box(box: Tuple[float, float, float, float], ref_diameter_cm: float,
                       img_w: int, img_h: int) -> Tuple[float, str]:
    """Pure function: reference diameter in cm -> cm per pixel. Returns (cm_per_px, warning)."""
    x1, y1, x2, y2 = box
    d_px = max(x2 - x1, y2 - y1)
    warning = ""
    if x1 < 3 or y1 < 3 or x2 > img_w - 3 or y2 > img_h - 3:
        warning = "reference touches image edge; scale unreliable"
    if d_px <= 0:
        raise ValueError("reference box has zero size")
    return ref_diameter_cm / d_px, warning


class PlateScale:
    """Plate of known diameter as the reference. Uses YOLO-World text-prompted detection."""

    def __init__(self, plate_diameter_cm: float = 26.0,
                 weights: str = "yolov8s-worldv2.pt", conf: float = 0.15):
        from ultralytics import YOLOWorld
        self.plate_cm = plate_diameter_cm
        self.det = YOLOWorld(weights)
        self.det.set_classes(["plate"])
        self.conf = conf

    def estimate(self, image_path: str) -> Scale:
        import cv2
        h, w = cv2.imread(image_path).shape[:2]
        r = self.det.predict(image_path, conf=self.conf, verbose=False)[0]
        if len(r.boxes) == 0:
            return Scale(ok=False, method="plate", warning="no plate found")
        best = r.boxes.conf.argmax()
        box = tuple(float(v) for v in r.boxes.xyxy[best].tolist())
        cm_px, warn = cm_per_px_from_box(box, self.plate_cm, w, h)
        return Scale(ok=True, method="plate", cm_per_px=cm_px, warning=warn)


class FixedScale:
    """Known cm/px (e.g. fixed camera rig, or for tests)."""

    def __init__(self, cm_per_px: float):
        self.cm_per_px = cm_per_px

    def estimate(self, image_path: str) -> Scale:
        return Scale(ok=True, method="fixed", cm_per_px=self.cm_per_px)
