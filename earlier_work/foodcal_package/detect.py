"""M1 - Detect + segment. Backend is swappable: anything with .detect(image_path) -> list[Item]."""
from __future__ import annotations

from typing import List, Protocol

import cv2
import numpy as np

from .contracts import Item


class Detector(Protocol):
    def detect(self, image_path: str) -> List[Item]: ...


class YoloSegDetector:
    """Ultralytics YOLO11-seg (or any seg model). Masks are returned at original image size."""

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.25):
        from ultralytics import YOLO  # imported lazily so other modules run without torch
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf

    def detect(self, image_path: str) -> List[Item]:
        r = self.model.predict(image_path, imgsz=self.imgsz, conf=self.conf,
                               retina_masks=True, verbose=False)[0]
        if r.masks is None or len(r.boxes) == 0:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        items = []
        for c, conf, box, m in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                   r.boxes.xyxy.tolist(), masks):
            items.append(Item(class_name=self.model.names[int(c)], conf=float(conf),
                              box=tuple(float(v) for v in box), mask=m))
        return items


def draw(image_path: str, items: List[Item]) -> np.ndarray:
    """Debug overlay: boxes + class labels. Returns BGR image."""
    img = cv2.imread(image_path)
    for it in items:
        x1, y1, x2, y2 = map(int, it.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{it.class_name} {it.conf:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        img[it.mask] = (0.5 * img[it.mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    return img
