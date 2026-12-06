# Plate finder: the plate rim is the scale reference for turning food area in pixels into cm2.
import cv2
import numpy as np

PLATE_WORK_SIDE = 640     # the search runs on a copy downscaled to this size
PLATE_MIN_SUPPORT = 0.45  # share of the ellipse outline that must lie on an image edge
PLATE_MIN_ROUNDNESS = 0.45  # minor/major axis; lower means a very steep camera angle
PLATE_MIN_FOOD_INSIDE = 0.7  # share of the detected food that must lie inside the plate


def find_plate(img_rgb, food_mask=None):
    """Return the plate as an ellipse dict {cx, cy, major, minor, angle, support} in pixels of the input
    image, or None. Candidates are ellipses fitted to edge contours; each is scored by how much of its
    outline lies on an edge (support). The largest well-supported ellipse that contains the food wins,
    so the outer rim beats the inner well and a bowl seen from above still counts."""
    h, w = img_rgb.shape[:2]
    s = PLATE_WORK_SIDE / max(h, w)
    small = cv2.resize(img_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_rgb
    s = min(s, 1.0)
    hs, ws = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    hi = max(12.0, float(np.percentile(mag, 92)))  # thresholds follow the photo's own contrast,
    edges = cv2.Canny(gray, 0.4 * hi, hi)           # so a white plate on white still shows
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    chance = float(np.mean(dist <= 2.5))            # how often a random outline would touch an edge anyway
    min_support = max(PLATE_MIN_SUPPORT, chance + 0.3)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    fm = None
    if food_mask is not None and food_mask.any():
        fm = cv2.resize(food_mask.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST).astype(bool)
    best, best_major = None, 0.0
    for c in contours:
        if len(c) < 30:
            continue
        (cx, cy), (a1, a2), ang = cv2.fitEllipse(c)
        major, minor = max(a1, a2), min(a1, a2)
        if minor < 0.25 * min(hs, ws) or major > 1.6 * max(hs, ws) or minor / max(major, 1e-6) < PLATE_MIN_ROUNDNESS:
            continue
        if not (0 <= cx < ws and 0 <= cy < hs):
            continue
        pts = cv2.ellipse2Poly((int(round(cx)), int(round(cy))), (int(a1 / 2), int(a2 / 2)), int(round(ang)), 0, 360, 3)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < ws) & (pts[:, 1] >= 0) & (pts[:, 1] < hs)
        if inside.mean() < 0.75:
            continue
        p = pts[inside]
        support = float(np.mean(dist[p[:, 1], p[:, 0]] <= 2.5)) * float(inside.mean())
        if support < min_support:
            continue
        if fm is not None:
            em = np.zeros((hs, ws), np.uint8)
            cv2.ellipse(em, ((cx, cy), (a1, a2), ang), 1, -1)
            if em.astype(bool)[fm].mean() < PLATE_MIN_FOOD_INSIDE:
                continue
        if best is None or major > best_major * 1.03 or (major > best_major * 0.97 and support > best['support']):
            best_major = major                    # compared in working-image pixels
            best = {'cx': cx / s, 'cy': cy / s, 'a1': a1 / s, 'a2': a2 / s, 'angle': ang,
                    'major': major / s, 'minor': minor / s, 'support': support}
    return best
