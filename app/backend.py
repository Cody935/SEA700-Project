"""Back end of the meal-photo calorie estimator (SEA710 Group 3).

Everything that is not user interface lives here, as small components that can be fixed or swapped
one at a time. Each component has one job and one main method:

    Config          paths and settings (environment variables can override them)        -> load_config()
    PlateFinder     plate rim -> scale (cm per pixel) and camera tilt                   -> find(img, food_mask)
    YoloSegmenter   any Ultralytics segmentation model -> list of Detection              -> detect(img)
                    used twice: the ingredient model (FoodSeg103) and the dish model (UECFoodPix)
    HeightModel     U-Net trained on Nutrition5k depth -> food height (cm) per pixel     -> predict(img, cm_per_px)
    AngledPortionModel  CNN trained on Nutrition5k side views -> whole-plate grams, kcal  -> estimate(img)
                    (optional, for photos taken at an angle; kept separate from the per-food portions)
    PortionModel    area / volume of a food -> grams and kcal for its food group        -> estimate(group, area, volume)
    ServingTable    typical serving and kcal for each of the 100 dishes                 -> lookup(dish)
    Renderer        draws outlines, labels, the plate and the height map                -> food_overlay(...), heights(...)
    Backend         wires them together                                                -> analyze(img, name, view, plate_cm)

To swap a part, write a class with the same method and pass it to Backend(...), or change build_backend().

Results are plain dataclasses (PhotoReport, PortionResult, DishResult), so the front end only formats them.
Run `python backend.py photo1.jpg photo2.jpg` to analyse photos without the user interface.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# =====================================================================================================
# 1. Configuration
# =====================================================================================================
HERE = Path(__file__).resolve().parent


@dataclass
class Config:
    ingredient_weights: Path = HERE / 'foodseg103_seg.pt'          # FoodSeg103 ingredient segmenter
    dish_weights: Path = HERE / 'fine-tunedSegModel.pt'            # UECFoodPix dish segmenter
    serving_table: Path = HERE / 'serving_db.csv'                  # typical servings for the 100 dishes
    area_model: Path = HERE / 'portion_model.json'                 # grams / kcal per cm2 per food group
    volume_model: Path = HERE / 'portion_model_height.json'        # grams / kcal per cm3 per food group
    height_weights: Path = HERE / 'height_model.pt'                # height-from-photo network
    use_height: str = 'auto'          # 'auto': only if its calorie test error beats the area model; 'always'; 'never'
    angled_weights: Path = HERE / 'angled_model.pt'                # whole-plate model for angled photos
    use_angled: str = 'auto'          # 'auto': use angled_model.pt if it is there; 'never'
    plate_cm: float = 26.0            # default plate diameter
    fallback_view_cm: float = 35.0    # if no plate is found: assumed width of the photo's short side
    top_view_roundness: float = 0.8   # plate minor/major axis at or above this counts as "from above"
    conf: float = 0.25                # detection confidence threshold for both YOLO models
    max_side: int = 1280              # photos are downscaled to this before analysis
    device: str = 'cpu'


def load_config(**overrides) -> Config:
    """Default config, then environment variables FOODCAL_<FIELD> (e.g. FOODCAL_PLATE_CM=23), then overrides."""
    cfg = Config()
    for name, default in vars(Config()).items():
        env = os.environ.get('FOODCAL_' + name.upper())
        if env is not None:
            setattr(cfg, name, type(default)(env) if not isinstance(default, Path) else Path(env))
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


# =====================================================================================================
# 2. Result types (what the front end receives)
# =====================================================================================================
@dataclass
class Detection:
    name: str
    conf: float
    box: tuple                                   # x1, y1, x2, y2 in pixels
    mask: np.ndarray = field(repr=False)         # HxW bool


@dataclass
class Plate:
    cx: float
    cy: float
    a1: float                                    # ellipse axes as fitted (pixels)
    a2: float
    angle: float
    major: float
    minor: float
    support: float                               # share of the outline lying on image edges

    @property
    def roundness(self) -> float:                # 1.0 = seen from straight above
        return self.minor / max(self.major, 1e-6)


@dataclass
class FoodItem:
    name: str
    group: str
    conf: float
    area_cm2: float
    volume_cm3: float | None
    grams: float
    kcal: float
    kcal_low: float
    kcal_high: float
    color: str = '#257de0'
    mask: np.ndarray | None = field(default=None, repr=False)


@dataclass
class PortionResult:
    items: list[FoodItem]
    method: str                                  # 'volume (height model)' or 'area' or 'area (rough priors)'
    scale_note: str
    accuracy_note: str
    notes: list[str]
    overlay: np.ndarray = field(repr=False)      # RGB image with outlines, labels and plate
    height_view: np.ndarray | None = field(default=None, repr=False)

    @property
    def total_kcal(self):
        return sum(i.kcal for i in self.items)

    @property
    def total_low(self):
        return sum(i.kcal_low for i in self.items)

    @property
    def total_high(self):
        return sum(i.kcal_high for i in self.items)

    @property
    def total_grams(self):
        return sum(i.grams for i in self.items)


@dataclass
class Dish:
    name: str
    conf: float
    serving_g: float | None
    kcal: float | None
    kcal_low: float | None
    kcal_high: float | None
    status: str                                  # how far the calorie value has been checked
    color: str = '#257de0'


@dataclass
class DishResult:
    dishes: list[Dish]
    unrecognised: int                            # regions the dish model could not name ("others")
    ingredients: list[tuple[str, float, float]]  # (name, confidence, share of the food area)
    overlay: np.ndarray = field(repr=False)
    notes: list[str]


@dataclass
class PlateEstimate:
    """Whole-plate totals from the angled-photo model (no split by food)."""
    grams: float
    kcal: float
    kcal_low: float
    kcal_high: float
    fat_g: float
    carb_g: float
    protein_g: float
    accuracy_note: str
    notes: list[str]


@dataclass
class PhotoReport:
    name: str
    view: str                                    # 'top', 'angled' or 'unknown'
    view_reason: str
    portion: PortionResult | None                # only for photos taken from above
    dishes: DishResult
    plate_estimate: PlateEstimate | None = None  # only for photos taken at an angle, if angled_model.pt is installed


# =====================================================================================================
# 3. Food groups (FoodSeg103 ingredient -> group with a similar density); must match the notebooks
# =====================================================================================================
GROUPS = {
    'leafy greens': ['lettuce', 'salad', 'cabbage', 'rape', 'cilantro mint', 'spring onion', 'kelp', 'seaweed',
                     'bean sprouts'],
    'vegetables': ['tomato', 'cucumber', 'carrot', 'broccoli', 'cauliflower', 'pepper', 'onion', 'eggplant',
                   'pumpkin', 'white radish', 'asparagus', 'celery stick', 'okra', 'snow peas', 'green beans',
                   'French beans', 'bamboo shoots', 'garlic', 'ginger', 'corn', 'king oyster mushroom', 'shiitake',
                   'enoki mushroom', 'oyster mushroom', 'white button mushroom', 'olives'],
    'potato': ['potato', 'french fries'],
    'fruit': ['apple', 'date', 'apricot', 'avocado', 'banana', 'strawberry', 'cherry', 'blueberry', 'raspberry',
              'mango', 'peach', 'lemon', 'pear', 'fig', 'pineapple', 'grape', 'kiwi', 'melon', 'orange',
              'watermelon', 'dried cranberries'],
    'rice, noodles, pasta': ['rice', 'noodles', 'pasta'],
    'bread and baked': ['bread', 'hamburg', 'pizza', 'pie', 'hanamaki baozi', 'wonton dumplings', 'biscuit',
                        'egg tart', 'cake'],
    'meat': ['steak', 'pork', 'chicken duck', 'sausage', 'fried meat', 'lamb'],
    'fish and seafood': ['fish', 'crab', 'shellfish', 'shrimp'],
    'egg and tofu': ['egg', 'tofu'],
    'beans and nuts': ['red beans', 'soy', 'almond', 'cashew', 'walnut', 'peanut'],
    'sauce, soup, drinks': ['sauce', 'soup', 'wine', 'milkshake', 'coffee', 'juice', 'milk', 'tea'],
    'sweets and dairy': ['candy', 'chocolate', 'popcorn', 'pudding', 'ice cream', 'cheese butter'],
    'other': ['other ingredients'],
}
CLASS_TO_GROUP = {c: g for g, cs in GROUPS.items() for c in cs}

# Rough grams per cm2 and kcal per gram, used only when portion_model.json is missing (labelled as rough).
PRIOR = {
    'leafy greens': (0.4, 0.2), 'vegetables': (0.9, 0.3), 'potato': (1.2, 1.3), 'fruit': (1.0, 0.6),
    'rice, noodles, pasta': (1.6, 1.4), 'bread and baked': (1.0, 2.8), 'meat': (1.4, 2.2),
    'fish and seafood': (1.2, 1.5), 'egg and tofu': (1.0, 1.3), 'beans and nuts': (1.0, 3.0),
    'sauce, soup, drinks': (0.6, 0.8), 'sweets and dairy': (1.0, 3.5), 'other': (1.0, 1.5),
}

COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']


# =====================================================================================================
# 4. Plate finder
# =====================================================================================================
class PlateFinder:
    """Finds the plate rim as an ellipse. Edges use thresholds from the photo's own contrast; each ellipse fitted
    to an edge contour is scored by how much of its outline lies on an edge, and must beat the photo's chance level,
    be round enough, mostly inside the frame, and contain the food. The largest one wins (outer rim over inner well)."""

    def __init__(self, work_side=640, min_support=0.45, min_roundness=0.45, min_food_inside=0.7):
        self.work_side, self.min_support = work_side, min_support
        self.min_roundness, self.min_food_inside = min_roundness, min_food_inside

    def find(self, img_rgb: np.ndarray, food_mask: np.ndarray | None = None) -> Plate | None:
        h, w = img_rgb.shape[:2]
        s = min(1.0, self.work_side / max(h, w))
        small = cv2.resize(img_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_rgb
        hs, ws = small.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        hi = max(12.0, float(np.percentile(mag, 92)))
        edges = cv2.Canny(gray, 0.4 * hi, hi)
        dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
        min_support = max(self.min_support, float(np.mean(dist <= 2.5)) + 0.3)   # beat chance by 0.3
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
            if minor < 0.25 * min(hs, ws) or major > 1.6 * max(hs, ws) or minor / max(major, 1e-6) < self.min_roundness:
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
                if em.astype(bool)[fm].mean() < self.min_food_inside:
                    continue
            if best is None or major > best_major * 1.03 or (major > best_major * 0.97 and support > best.support):
                best_major = major
                best = Plate(cx / s, cy / s, a1 / s, a2 / s, ang, major / s, minor / s, support)
        return best


# =====================================================================================================
# 5. YOLO segmentation models (ingredients and dishes)
# =====================================================================================================
class YoloSegmenter:
    """Wraps an Ultralytics segmentation model. Loaded on first use; .available is False if the file is missing."""

    def __init__(self, weights: Path, conf=0.25, imgsz=640, device='cpu'):
        self.weights, self.conf, self.imgsz, self.device = Path(weights), conf, imgsz, device
        self._model = None

    @property
    def available(self) -> bool:
        return self.weights.exists()

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(str(self.weights))
        return self._model

    def detect(self, img_rgb: np.ndarray) -> list[Detection]:
        r = self.model.predict(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), imgsz=self.imgsz, conf=self.conf,
                               retina_masks=True, device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.masks is None:
            return []
        masks = r.masks.data.cpu().numpy() > 0.5
        names = self.model.names
        dets = [Detection(names[int(c)].strip(), float(s), tuple(b), m)          # .strip(): some labels have stray spaces
                for c, s, b, m in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), masks)]
        return sorted(dets, key=lambda d: -d.conf)


def resolve_overlaps(dets: list[Detection], shape) -> np.ndarray:
    """Owner map: index of the detection each pixel belongs to (most confident wins), -1 for none."""
    owner = np.full(shape, -1, np.int32)
    for i in sorted(range(len(dets)), key=lambda k: dets[k].conf):
        owner[dets[i].mask] = i
    return owner


def box_inside(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


# =====================================================================================================
# 6. Height model (optional)
# =====================================================================================================
class HeightModel:
    """U-Net (ResNet34 encoder) that predicts food height in cm per pixel. The photo is resized so one pixel covers
    the same distance on the plate as in training (checkpoint['cm_per_px']), then the prediction is resized back."""

    def __init__(self, weights: Path, device='cpu'):
        self.weights, self.device = Path(weights), device
        self._net, self._ck = None, None

    @property
    def available(self) -> bool:
        return self.weights.exists()

    def _load(self):
        if self._net is None:
            import torch
            ck = torch.load(str(self.weights), map_location=self.device, weights_only=False)
            net = _build_height_net()
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
            self._net, self._ck = net.to(self.device).eval(), ck
        return self._net, self._ck

    def predict(self, img_rgb: np.ndarray, cm_per_px: float) -> np.ndarray:
        import torch
        net, ck = self._load()
        h, w = img_rgb.shape[:2]
        f = cm_per_px / ck['cm_per_px']
        small = cv2.resize(img_rgb, (max(32, round(w * f)), max(32, round(h * f))),
                           interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        x = torch.as_tensor(small, device=self.device).permute(2, 0, 1)[None].float() / 255
        mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)
        with torch.no_grad():
            pred = net((x - mean) / std)[0].float().cpu().numpy()
        return cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)


def _build_height_net():
    """The architecture saved in height_model.pt (must match the training notebook)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class Up(nn.Module):
        def __init__(self, cin, cskip, cout):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        def forward(self, x, skip):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            return self.conv(torch.cat([x, skip], dim=1))

    class HeightNet(nn.Module):
        def __init__(self):
            super().__init__()
            enc = torchvision.models.resnet34(weights=None)
            self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
            self.pool = enc.maxpool
            self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
            self.up4, self.up3 = Up(512, 256, 256), Up(256, 128, 128)
            self.up2, self.up1 = Up(128, 64, 64), Up(64, 64, 64)
            self.head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))

        def forward(self, x):
            size = x.shape[-2:]
            s0 = self.stem(x)
            s1 = self.l1(self.pool(s0))
            s2 = self.l2(s1)
            s3 = self.l3(s2)
            s4 = self.l4(s3)
            d = self.up1(self.up2(self.up3(self.up4(s4, s3), s2), s1), s0)
            d = F.interpolate(d, size=size, mode='bilinear', align_corners=False)
            return F.softplus(self.head(d)).squeeze(1)

    return HeightNet()


# =====================================================================================================
# 6b. Angled-photo model (optional): whole plate from a side view
# =====================================================================================================
class AngledPortionModel:
    """ResNet (resnet34 in the current angled_model.pt) trained on frames of Nutrition5k's side-view videos (four cameras around a turntable) to predict the
    total grams, kcal, fat, carbs and protein of everything on the plate, from the whole photo. It has no ruler and does
    not split the total by food, so it is shown as a separate, rough estimate. Preprocessing must match the notebook."""

    def __init__(self, weights: Path, device='cpu'):
        self.weights, self.device = Path(weights), device
        self._net, self._ck, self._tf = None, None, None

    @property
    def available(self) -> bool:
        return self.weights.exists()

    def _load(self):
        if self._net is None:
            import torch
            import torch.nn as nn
            import torchvision
            import torchvision.transforms as T
            ck = torch.load(str(self.weights), map_location=self.device, weights_only=False)
            net = getattr(torchvision.models, ck.get('arch', 'resnet50'))(weights=None)
            net.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.fc.in_features, len(ck['targets'])))
            net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
            self._tf = T.Compose([T.Resize(ck['resize']), T.CenterCrop(ck['img']), T.ToTensor(),
                                  T.Normalize(ck['mean'], ck['std'])])
            self._net, self._ck = net.to(self.device).eval(), ck
        return self._net, self._ck

    def predict(self, img_rgb: np.ndarray) -> dict[str, float]:
        """{'mass_g': .., 'kcal': .., 'fat_g': .., 'carb_g': .., 'protein_g': ..} for the whole photo."""
        import torch
        from PIL import Image
        net, ck = self._load()
        x = self._tf(Image.fromarray(img_rgb))[None].to(self.device)
        with torch.no_grad():
            z = net(x)[0].float().cpu().numpy()
        vals = np.expm1(z * np.array(ck['y_sd']) + np.array(ck['y_mu']))
        return {t: float(max(0.0, v)) for t, v in zip(ck['targets'], vals)}

    def kcal_error(self) -> float:
        _, ck = self._load()
        return ck['test']['single_photo']['kcal_median_ape_pct'] / 100

    def accuracy_note(self) -> str:
        _, ck = self._load()
        t = ck['test']
        sp, base = t['single_photo'], t.get('baseline_median', {})
        guess = (f' (guessing an average dish: ±{base["kcal_median_ape_pct"]:.0f}%)'
                 if 'kcal_median_ape_pct' in base else '')
        return (f'Typical error (median) on {t["dishes"]} held-out Nutrition5k dishes, one photo each: '
                f'grams ±{sp["mass_median_ape_pct"]:.0f}%, calories ±{sp["kcal_median_ape_pct"]:.0f}%{guess}.')

    def estimate(self, img_rgb: np.ndarray) -> PlateEstimate:
        v = self.predict(img_rgb)
        r = self.kcal_error()
        notes = ['Estimated from the look of the whole photo, without a ruler and without splitting it by food. The model '
                 'learned from side views of cafeteria plates in one lab, so photos of other plates and rooms can be '
                 'further off than the typical error.']
        return PlateEstimate(v['mass_g'], v['kcal'], v['kcal'] * max(0.0, 1 - r), v['kcal'] * (1 + r),
                             v['fat_g'], v['carb_g'], v['protein_g'], self.accuracy_note(), notes)


# =====================================================================================================
# 7. Portion models (fitted on Nutrition5k weighed dishes)
# =====================================================================================================
class PortionModel:
    """Turns a food's area (cm2) or volume (cm3) into grams and kcal for its food group.
    kind = 'area' uses grams / kcal per cm2; kind = 'volume' uses grams / kcal per cm3 and needs a HeightModel."""

    def __init__(self, kind: str, densities: dict, kcal_error: float, mass_error: float | None,
                 source: str, calibrated: bool = True):
        self.kind, self.densities, self.kcal_error, self.mass_error = kind, densities, kcal_error, mass_error
        self.source, self.calibrated = source, calibrated

    @classmethod
    def from_json(cls, path: Path) -> 'PortionModel | None':
        if not Path(path).exists():
            return None
        pm = json.load(open(path))
        kind = 'volume' if pm.get('mode') == 'volume' else 'area'
        unit = 'cm3' if kind == 'volume' else 'cm2'
        allf = pm['all_food']
        dens = {g: (v[f'g_per_{unit}'] or allf[f'g_per_{unit}'], v[f'kcal_per_{unit}'] or allf[f'kcal_per_{unit}'])
                for g, v in pm['groups'].items()}
        t = pm['test']
        return cls(kind, dens, t['kcal_median_ape_pct'] / 100, t['mass_median_ape_pct'] / 100,
                   f"{t['dishes']} held-out Nutrition5k dishes")

    @classmethod
    def priors(cls) -> 'PortionModel':
        return cls('area', {g: (gpc, gpc * kpg) for g, (gpc, kpg) in PRIOR.items()}, 0.5, None,
                   'rough prior values (no calibration file)', calibrated=False)

    def estimate(self, group: str, area_cm2: float, volume_cm3: float | None) -> tuple[float, float]:
        g, k = self.densities.get(group, self.densities.get('other', (1.0, 1.0)))
        x = volume_cm3 if self.kind == 'volume' else area_cm2
        return x * g, x * k

    def accuracy_note(self) -> str:
        if not self.calibrated:
            return 'Portion values are rough priors (portion_model.json not installed); treat as a guess.'
        mass = f'mass ±{self.mass_error * 100:.0f}%, ' if self.mass_error is not None else ''
        return f'Typical error (median) on {self.source}: {mass}calories ±{self.kcal_error * 100:.0f}%.'


def choose_portion_model(cfg: Config, height: HeightModel) -> tuple[PortionModel, HeightModel | None, str]:
    """Pick the area or the volume model. With use_height='auto', the volume (height) model is used only if its
    measured test error on calories (what the app reports) is lower than the area model's."""
    area = PortionModel.from_json(cfg.area_model) or PortionModel.priors()
    volume = PortionModel.from_json(cfg.volume_model) if height.available else None
    if volume is None or cfg.use_height == 'never':
        return area, None, ''
    if cfg.use_height == 'always' or not area.calibrated:
        return volume, height, ''
    if volume.kcal_error < area.kcal_error:
        return volume, height, ''
    note = (f'A height model is installed, but its test error (calories ±{volume.kcal_error * 100:.0f}%) is not better '
            f'than the area model (±{area.kcal_error * 100:.0f}%), so the area model is used.')
    return area, None, note


# =====================================================================================================
# 8. Typical servings for the 100 dishes
# =====================================================================================================
class ServingTable:
    STATUS = {'yes': 'checked (USDA)', 'partial': 'partly checked', 'no': 'rough estimate'}

    def __init__(self, path: Path):
        self.rows = {}
        if Path(path).exists():
            with open(path, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    self.rows[r['class'].strip()] = r

    def lookup(self, dish: str) -> tuple[float, float, float, float, str] | None:
        """(serving grams, kcal, kcal low, kcal high, status) for one typical serving, or None."""
        r = self.rows.get(dish)
        if r is None:
            return None
        g = float(r['serving_g'])
        kcal = g * float(r['kcal_per_100g']) / 100
        rng = float(r['range_pct']) / 100
        return g, kcal, kcal * (1 - rng), kcal * (1 + rng), self.STATUS.get(r['verified'].strip().lower(), '?')


# =====================================================================================================
# 9. Drawing
# =====================================================================================================
class Renderer:
    SEQ = ['#f4f9ff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']   # light = flat, dark = tall

    @staticmethod
    def _bgr(hex_color):
        v = hex_color.lstrip('#')
        return int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16)

    def food_overlay(self, img_rgb, regions: list[tuple[str, str, np.ndarray]], plate: Plate | None) -> np.ndarray:
        """regions: (label, hex colour, mask). Draws the plate outline, tinted regions and numbered labels."""
        out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        h, w = out.shape[:2]
        fs = max(0.5, min(h, w) / 800)
        th = max(1, round(fs * 2))
        if plate is not None:
            box = ((plate.cx, plate.cy), (plate.a1, plate.a2), plate.angle)
            cv2.ellipse(out, box, (255, 255, 255), th + 2, cv2.LINE_AA)
            cv2.ellipse(out, box, (40, 40, 40), th, cv2.LINE_AA)
        for label, color, m in regions:
            if m is None or not m.any():
                continue
            c = np.array(self._bgr(color))
            out[m] = (0.5 * out[m] + 0.5 * c).astype(np.uint8)
            lab = cv2.connectedComponents(m.astype(np.uint8))[1]
            sizes = np.bincount(lab[m])
            k = int(np.argmax(sizes[1:]) + 1) if len(sizes) > 1 else 0
            yy, xx = np.nonzero(lab == k)
            (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            x0 = int(np.clip(int(np.median(xx)) - tw // 2, 2, max(2, w - tw - 4)))
            y0 = int(np.clip(int(np.median(yy)), tht + 6, h - 6))
            cv2.rectangle(out, (x0 - 3, y0 - tht - 5), (x0 + tw + 3, y0 + 5), tuple(int(v) for v in c), -1)
            cv2.putText(out, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

    def heights(self, H: np.ndarray, img_rgb: np.ndarray, food: np.ndarray) -> np.ndarray:
        """Height map coloured inside the food (white = flat, dark blue = tall), faint photo elsewhere."""
        vmax = max(1.0, float(np.percentile(H[food], 99))) if food.any() else 1.0
        stops = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in self.SEQ], float)
        t = np.clip(H / vmax, 0, 1)
        rgb = np.stack([np.interp(t, np.linspace(0, 1, len(stops)), stops[:, k]) for k in range(3)], axis=-1)
        base = cv2.cvtColor(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(float)
        out = np.where(food[..., None], rgb, 0.75 * 255 + 0.25 * base).astype(np.uint8)
        h, w = out.shape[:2]
        fs = max(0.5, min(h, w) / 800)
        label = f'height: white 0 cm, dark blue {vmax:.1f} cm or more'
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(out, (4, 4), (tw + 14, tht + 16), (255, 255, 255), -1)
        cv2.putText(out, label, (9, tht + 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (25, 25, 25), 1, cv2.LINE_AA)
        return out


# =====================================================================================================
# 10. The back end: wires the components together
# =====================================================================================================
NOT_A_DISH = {'others', 'beverage'}


class Backend:
    def __init__(self, cfg: Config, ingredients: YoloSegmenter, dishes: YoloSegmenter, plate: PlateFinder,
                 portion: PortionModel, height: HeightModel | None, servings: ServingTable, renderer: Renderer,
                 setup_notes: list[str] | None = None, angled: AngledPortionModel | None = None):
        self.cfg, self.ingredients, self.dishes, self.plate = cfg, ingredients, dishes, plate
        self.portion, self.height, self.servings, self.renderer = portion, height, servings, renderer
        self.setup_notes = setup_notes or []
        self.angled = angled

    # ---------------------------------------------------------------- public
    def status(self) -> dict:
        """What is installed, for the front end's 'About' panel."""
        return {
            'Ingredient model (FoodSeg103)': self.ingredients.available,
            'Dish model (UECFoodPix)': self.dishes.available,
            'Portion model': f'{self.portion.kind} ({"calibrated" if self.portion.calibrated else "rough priors"})',
            'Height model in use': self.height is not None,
            'Angled-photo model (whole plate)': self.angled is not None,
            'Notes': ' '.join(self.setup_notes),
        }

    def analyze(self, img_rgb: np.ndarray, name: str = 'photo', view: str = 'auto',
                plate_cm: float | None = None) -> PhotoReport:
        """view: 'auto' (decide from the plate), 'top' (photo from above) or 'angle' (any angle: no per-food portions,
        but a whole-plate estimate if the angled-photo model is installed)."""
        img = self._prepare(img_rgb)
        plate_cm = plate_cm or self.cfg.plate_cm
        ing = self.ingredients.detect(img) if self.ingredients.available else []
        owner = resolve_overlaps(ing, img.shape[:2])
        food = owner >= 0
        plate = self.plate.find(img, food if food.any() else None)
        kind, reason = self._classify_view(plate, view)
        portion = self._portions(img, ing, owner, plate, plate_cm) if kind == 'top' and ing else None
        if kind == 'top' and not ing:
            reason += ' No food was found, so no portions.'
        plate_estimate = self._whole_plate(img, kind, ing) if kind != 'top' else None
        return PhotoReport(name, kind, reason, portion, self._what_is_on_the_plate(img, ing, owner), plate_estimate)

    # ---------------------------------------------------------------- steps
    def _prepare(self, img_rgb):
        img = np.ascontiguousarray(img_rgb[:, :, :3])
        h, w = img.shape[:2]
        if max(h, w) > self.cfg.max_side:
            s = self.cfg.max_side / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        return img

    def _classify_view(self, plate: Plate | None, view: str) -> tuple[str, str]:
        if view == 'top':
            return 'top', 'You marked this photo as taken from above.'
        if view == 'angle':
            return 'angled', 'You marked this photo as taken at an angle, so calories per food are not estimated.'
        if plate is None:
            return 'unknown', ('No plate rim was found, so the app cannot tell the camera angle or measure portions. '
                               'Choose "From above" if the photo was taken from directly above.')
        if plate.roundness >= self.cfg.top_view_roundness:
            return 'top', f'The plate looks round (roundness {plate.roundness:.2f}), so the photo was taken from above.'
        return 'angled', (f'The plate looks oval (roundness {plate.roundness:.2f}), so the photo was taken at an angle. '
                          'Calories per food are only estimated for photos taken from directly above.')

    def _portions(self, img, ing, owner, plate, plate_cm) -> PortionResult:
        h, w = img.shape[:2]
        notes = list(self.setup_notes)
        if plate is not None:
            cm_px = plate_cm / plate.major
            cm2_px = cm_px ** 2 * plate.major / max(plate.minor, 1e-6)     # undo the foreshortening of a tilted plate
            scale_note = f'Scale from the plate rim, assuming a {plate_cm:g} cm plate.'
        else:
            cm_px = self.cfg.fallback_view_cm / min(h, w)
            cm2_px = cm_px ** 2
            scale_note = (f'No plate found: the scale is a guess (short side of the photo = {self.cfg.fallback_view_cm:g} cm), '
                          'so portions are much less reliable.')
        H = self.height.predict(img, cm_px) if self.height is not None else None
        extra = 0.0 if plate is not None else 0.25                            # wider range without a plate
        by_name: dict[str, list[int]] = {}
        for i, d in enumerate(ing):
            by_name.setdefault(d.name, []).append(i)
        items = []
        for name, idx in by_name.items():
            mask = np.isin(owner, idx)
            if not mask.any():
                continue
            group = CLASS_TO_GROUP.get(name, 'other')
            area = float(mask.sum()) * cm2_px
            volume = float(H[mask].sum()) * cm2_px if H is not None else None
            grams, kcal = self.portion.estimate(group, area, volume)
            r = self.portion.kcal_error + extra
            items.append(FoodItem(name, group, max(ing[i].conf for i in idx), area, volume, grams, kcal,
                                  kcal * max(0.0, 1 - r), kcal * (1 + r), mask=mask))
        items.sort(key=lambda it: -it.kcal)
        for k, it in enumerate(items):
            it.color = COLORS[k % len(COLORS)]
        overlay = self.renderer.food_overlay(img, [(f'{k} {it.name}', it.color, it.mask) for k, it in enumerate(items, 1)], plate)
        height_view = self.renderer.heights(H, img, owner >= 0) if H is not None else None
        method = ('volume (height model)' if self.portion.kind == 'volume'
                  else 'area' if self.portion.calibrated else 'area (rough priors)')
        return PortionResult(items, method, scale_note, self.portion.accuracy_note(), notes, overlay, height_view)

    def _whole_plate(self, img, kind, ing) -> PlateEstimate | None:
        if self.angled is None:
            return None
        pe = self.angled.estimate(img)
        if kind == 'unknown':
            pe.notes.append('The camera angle is unknown. This model was trained on photos taken at an angle; if this '
                            'photo was taken from directly above, choose "From directly above" for per-food portions.')
        if self.ingredients.available and not ing:
            pe.notes.append('The ingredient model found no food in this photo, so this estimate may not mean anything.')
        return pe

    def _what_is_on_the_plate(self, img, ing, owner) -> DishResult:
        notes = []
        dishes, regions, unknown, kept_unknown_boxes = [], [], 0, []
        if self.dishes.available:
            for d in self.dishes.detect(img):
                if d.name in NOT_A_DISH:
                    if d.name == 'others' and not any(box_inside(d.box, b) >= 0.7 for b in kept_unknown_boxes):
                        kept_unknown_boxes.append(d.box)
                        unknown += 1
                    continue
                s = self.servings.lookup(d.name)
                color = COLORS[len(dishes) % len(COLORS)]
                dishes.append(Dish(d.name, d.conf, *(s if s else (None, None, None, None, 'no calorie entry')), color=color))
                regions.append((f'{len(dishes)} {d.name}', color, d.mask))
        else:
            notes.append('The dish model is not installed.')
        total_food = max(1, int((owner >= 0).sum()))
        shares: dict[str, tuple[float, int]] = {}
        for i, d in enumerate(ing):
            px = int((owner == i).sum())
            c, n = shares.get(d.name, (0.0, 0))
            shares[d.name] = (max(c, d.conf), n + px)
        ingredients = sorted(((n, c, px / total_food) for n, (c, px) in shares.items() if px), key=lambda t: -t[2])
        if not dishes:
            notes.append('None of the 100 dishes the dish model knows (mostly Japanese meals) was recognised.')
        return DishResult(dishes, unknown, ingredients, self.renderer.food_overlay(img, regions, None), notes)


def build_backend(cfg: Config | None = None) -> Backend:
    """Default wiring. Swap a component here (or pass your own to Backend) to change one part."""
    cfg = cfg or load_config()
    height = HeightModel(cfg.height_weights, cfg.device)
    portion, height_in_use, note = choose_portion_model(cfg, height)
    angled = AngledPortionModel(cfg.angled_weights, cfg.device)
    return Backend(cfg,
                   ingredients=YoloSegmenter(cfg.ingredient_weights, cfg.conf, device=cfg.device),
                   dishes=YoloSegmenter(cfg.dish_weights, cfg.conf, device=cfg.device),
                   plate=PlateFinder(),
                   portion=portion, height=height_in_use,
                   servings=ServingTable(cfg.serving_table),
                   renderer=Renderer(),
                   setup_notes=[note] if note else [],
                   angled=angled if angled.available and cfg.use_angled != 'never' else None)


# =====================================================================================================
# 11. Export
# =====================================================================================================
CSV_COLUMNS = ['photo', 'view', 'section', 'item', 'group', 'confidence', 'area_cm2', 'volume_cm3', 'grams',
               'kcal', 'kcal_low', 'kcal_high', 'fat_g', 'carb_g', 'protein_g', 'basis']


def reports_to_rows(reports: list[PhotoReport]) -> list[dict]:
    """One row per food (portion section), per whole-plate estimate and per dish (dish section), for a CSV download."""
    def r1(v):
        return None if v is None else round(float(v), 1)
    rows = []
    for rep in reports:
        if rep.portion:
            for it in rep.portion.items:
                rows.append(dict(photo=rep.name, view=rep.view, section='portions', item=it.name, group=it.group,
                                 confidence=round(it.conf, 2), area_cm2=r1(it.area_cm2), volume_cm3=r1(it.volume_cm3),
                                 grams=r1(it.grams), kcal=r1(it.kcal), kcal_low=r1(it.kcal_low),
                                 kcal_high=r1(it.kcal_high), basis=rep.portion.method))
        pe = rep.plate_estimate
        if pe:
            rows.append(dict(photo=rep.name, view=rep.view, section='whole plate', item='everything in the photo',
                             group='whole plate', grams=r1(pe.grams), kcal=r1(pe.kcal), kcal_low=r1(pe.kcal_low),
                             kcal_high=r1(pe.kcal_high), fat_g=r1(pe.fat_g), carb_g=r1(pe.carb_g),
                             protein_g=r1(pe.protein_g), basis='angled-photo model (Nutrition5k side views)'))
        for d in rep.dishes.dishes:
            rows.append(dict(photo=rep.name, view=rep.view, section='dishes', item=d.name, group='dish',
                             confidence=round(d.conf, 2), area_cm2=None, volume_cm3=None, grams=r1(d.serving_g),
                             kcal=r1(d.kcal), kcal_low=r1(d.kcal_low), kcal_high=r1(d.kcal_high),
                             basis='typical serving, ' + d.status))
    return rows


# =====================================================================================================
# 12. Command line: python backend.py photo1.jpg photo2.jpg [--top | --angle] [--plate-cm 23]
# =====================================================================================================
def load_photo(path) -> np.ndarray:
    """RGB array, rotated upright using the phone's EXIF orientation."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))


if __name__ == '__main__':
    args = sys.argv[1:]
    view = 'top' if '--top' in args else 'angle' if '--angle' in args else 'auto'
    plate_cm = float(args[args.index('--plate-cm') + 1]) if '--plate-cm' in args else None
    photos = [a for a in args if not a.startswith('--') and Path(a).exists()]
    be = build_backend()
    print({k: v for k, v in be.status().items() if v != ''})
    for p in photos:
        rep = be.analyze(load_photo(p), Path(p).name, view, plate_cm)
        print(f'\n== {rep.name}: view = {rep.view}. {rep.view_reason}')
        if rep.portion:
            pr = rep.portion
            print(f'   portions ({pr.method}): about {pr.total_kcal:.0f} kcal (range {pr.total_low:.0f}-{pr.total_high:.0f}), '
                  f'{pr.total_grams:.0f} g. {pr.scale_note}')
            for it in pr.items:
                print(f'     {it.name:22s} {it.group:20s} {it.area_cm2:6.0f} cm2  {it.grams:6.0f} g  {it.kcal:6.0f} kcal')
        if rep.plate_estimate:
            pe = rep.plate_estimate
            print(f'   whole plate (angled-photo model): about {pe.kcal:.0f} kcal (range {pe.kcal_low:.0f}-{pe.kcal_high:.0f}), '
                  f'{pe.grams:.0f} g; fat {pe.fat_g:.0f} g, carbs {pe.carb_g:.0f} g, protein {pe.protein_g:.0f} g')
        dr = rep.dishes
        print('   dishes:', ', '.join(f'{d.name} ({d.conf:.2f})' for d in dr.dishes) or 'none',
              f'| unrecognised regions: {dr.unrecognised}')
        print('   ingredients:', ', '.join(f'{n} {s * 100:.0f}%' for n, c, s in dr.ingredients[:8]) or 'none')
