"""Meal photo -> foods -> portion-aware calories (SEA710 Group 3), version 3.

Methods, all from the team's own models (the best available one is the default):
1. Ingredients + volume (height model): the FoodSeg103 ingredient segmenter outlines each food; the plate rim
   sets the scale; a height-from-photo network trained on Nutrition5k depth images predicts food height at
   every pixel; volume per food x grams and kcal per cm3 for its food group (fitted on weighed dishes).
2. Ingredients + area: as above without height; grams and kcal per cm2 of plate covered.
3. Whole dishes + typical servings: the UECFoodPix dish detector (100 dishes) and serving-size calories.

Run locally:   python app.py            (http://127.0.0.1:7860)
Run on Colab:  python app.py --share    (public link for 72 hours)
"""
from __future__ import annotations

import csv
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plate import find_plate                                                   # noqa: E402
from portion_common import CLASS_TO_GROUP, PRIOR, class_pixel_areas            # noqa: E402

DISH_WEIGHTS = os.environ.get('FOODCAL_DISH_WEIGHTS', os.path.join(HERE, 'fine-tunedSegModel.pt'))
ING_WEIGHTS = os.environ.get('FOODCAL_ING_WEIGHTS', os.path.join(HERE, 'foodseg103_seg.pt'))
PORTION_JSON = os.environ.get('FOODCAL_PORTION_JSON', os.path.join(HERE, 'portion_model.json'))
HEIGHT_PT = os.environ.get('FOODCAL_HEIGHT_PT', os.path.join(HERE, 'height_model.pt'))
PORTION_H_JSON = os.environ.get('FOODCAL_PORTION_H_JSON', os.path.join(HERE, 'portion_model_height.json'))

MAX_SIDE = 1280
METHOD_VOL = 'Ingredients + volume (height model)'
METHOD_ING = 'Ingredients + area'
METHOD_DISH = 'Whole dishes + typical servings'
NOT_COUNTED = {'beverage', 'others'}
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
SEQ = ['#f4f9ff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']
COLUMNS = ['#', 'food', 'group', 'confidence', 'area (cm²)', 'grams', 'kcal', 'low', 'high', 'basis', 'portion ×']
EDIT_COL = COLUMNS.index('portion ×')
STATUS = {'yes': 'checked (USDA)', 'partial': 'partly checked', 'no': 'rough estimate'}


# ---------------------------------------------------------------- data tables and models
def load_serving_db(path):
    with open(path, newline='', encoding='utf-8') as f:
        return {r['class'].strip(): {'serving_g': float(r['serving_g']), 'kcal_100g': float(r['kcal_per_100g']),
                                     'range_pct': float(r['range_pct']), 'verified': r['verified'].strip().lower()}
                for r in csv.DictReader(f)}


def load_portion_model(path):
    """Grams and kcal per cm2 per food group (area method), or rough priors if the calibration file is missing."""
    if os.path.exists(path):
        pm = json.load(open(path))
        allf = pm['all_food']
        groups = {g: (v['g_per_cm2'] or allf['g_per_cm2'], v['kcal_per_cm2'] or allf['kcal_per_cm2'])
                  for g, v in pm['groups'].items()}
        return {'groups': groups, 'calibrated': True, 'range': pm['test']['kcal_median_ape_pct'] / 100,
                'note': (f"area model calibrated on {pm['fitted_on_dishes']} weighed Nutrition5k dishes "
                         f"(test median error: mass {pm['test']['mass_median_ape_pct']:.0f}%, "
                         f"calories {pm['test']['kcal_median_ape_pct']:.0f}%)")}
    groups = {g: (gpc, gpc * kpg) for g, (gpc, kpg) in PRIOR.items()}
    return {'groups': groups, 'calibrated': False, 'range': 0.5,
            'note': 'area model NOT calibrated yet: rough prior values (add portion_model.json)'}


def load_volume_model(path):
    """Grams and kcal per cm3 per food group for the height-model method, or None."""
    if not os.path.exists(path):
        return None
    pm = json.load(open(path))
    allf = pm['all_food']
    groups = {g: (v['g_per_cm3'] or allf['g_per_cm3'], v['kcal_per_cm3'] or allf['kcal_per_cm3'])
              for g, v in pm['groups'].items()}
    t = pm['test']
    return {'groups': groups, 'range': t['kcal_median_ape_pct'] / 100,
            'note': (f"height model and volume densities fitted on Nutrition5k (test: height error "
                     f"{t['height_mae_cm_food_pixels']:.1f} cm on food; dish mass median error "
                     f"{t['mass_median_ape_pct']:.0f}%, calories {t['kcal_median_ape_pct']:.0f}%)")}


SERVING_DB = load_serving_db(os.path.join(HERE, 'serving_db.csv'))
PORTION = load_portion_model(PORTION_JSON)
VOLUME = load_volume_model(PORTION_H_JSON)

_models = {}


def model(kind):
    """Load a model once ('ing', 'dish' or 'height'). Returns None if its file is missing."""
    if kind not in _models:
        path = {'ing': ING_WEIGHTS, 'dish': DISH_WEIGHTS, 'height': HEIGHT_PT}[kind]
        if not os.path.exists(path):
            _models[kind] = None
        elif kind == 'height':
            from height_net import load_height_model
            _models[kind] = load_height_model(path)
        else:
            from ultralytics import YOLO
            _models[kind] = YOLO(path)
    return _models[kind]


def available_methods():
    methods = []
    if os.path.exists(ING_WEIGHTS):
        if os.path.exists(HEIGHT_PT) and VOLUME is not None:
            methods.append(METHOD_VOL)
        methods.append(METHOD_ING)
    methods.append(METHOD_DISH)
    return methods


# ---------------------------------------------------------------- analysis
def _prepare(image_rgb):
    img = np.ascontiguousarray(image_rgb[:, :, :3])
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def _predict(kind, img, conf):
    return model(kind).predict(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), imgsz=640, conf=conf,
                               retina_masks=True, verbose=False)[0]


def scale_from_plate(img, food_mask, plate_cm, fallback_view_cm):
    """Returns (cm per pixel along the plate's widest direction, cm2 per pixel on the plate plane,
    roundness minor/major, plate or None, note)."""
    h, w = img.shape[:2]
    plate = find_plate(img, food_mask)
    if plate is not None:
        cm_px = plate_cm / plate['major']
        round_ = plate['minor'] / max(plate['major'], 1e-6)
        return cm_px, cm_px ** 2 / round_, round_, plate, (
            f'Scale from the plate rim, assuming a {plate_cm:g} cm plate (change it under Settings if yours differs).')
    cm_px = fallback_view_cm / min(h, w)
    return cm_px, cm_px ** 2, 1.0, None, (
        f'**No plate found**, so the scale is a guess: the short side of the photo is taken as {fallback_view_cm:g} cm. '
        'Portions are much less reliable. A photo from above with the whole plate in view works best.')


def analyze_ingredients(img, conf, plate_cm, fallback_view_cm, use_height):
    res = _predict('ing', img, conf)
    names = model('ing').names
    areas_px, owner = class_pixel_areas(res, names)
    food_mask = owner >= 0 if owner is not None else None
    cm_px, cm2_px, round_, plate, scale_note = scale_from_plate(img, food_mask, plate_cm, fallback_view_cm)
    notes = [scale_note]
    H = None
    if use_height:
        net, ck = model('height')
        from height_net import predict_height_cm
        H = predict_height_cm(net, ck, img, cm_px)
        if plate is not None and round_ < 0.8:
            notes.append('The photo is taken at an angle; the height model was trained on photos from directly above, '
                         'so heights are less reliable.')
    pm = VOLUME if use_height else PORTION
    r = pm['range'] + (0.0 if plate is not None else 0.25)
    rows, regions = [], []
    have = res.boxes is not None and len(res.boxes)
    cls = res.boxes.cls.cpu().numpy().astype(int) if have else np.zeros(0, int)
    confs = res.boxes.conf.cpu().numpy() if have else np.zeros(0)
    for name, px in sorted(areas_px.items(), key=lambda kv: -kv[1]):
        group = CLASS_TO_GROUP.get(name, 'other')
        idx = [i for i, c in enumerate(cls) if names[c].strip() == name]
        region = np.isin(owner, idx)
        area = px * cm2_px
        if use_height:
            vol = float(H[region].sum()) * cm2_px
            g_cm3, k_cm3 = pm['groups'][group]
            grams, kcal = vol * g_cm3, vol * k_cm3
            basis = f'volume {vol:.0f} cm³ (about {vol / max(area, 1e-6):.1f} cm high)'
        else:
            g_cm2, k_cm2 = pm['groups'][group]
            grams, kcal = area * g_cm2, area * k_cm2
            basis = 'area × calibrated density' if PORTION['calibrated'] else 'area × rough prior'
        rows.append({'food': name, 'group': group, 'conf': float(confs[idx].max()) if idx else 0.0, 'area': area,
                     'grams': grams, 'kcal': kcal, 'low': kcal * max(0.0, 1 - r), 'high': kcal * (1 + r), 'basis': basis})
        regions.append(region)
    notes.append(pm['note'][0].upper() + pm['note'][1:] + '.')
    return rows, regions, plate, notes, H


def _inside(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def analyze_dishes(img, conf, plate_cm, fallback_view_cm):
    res = _predict('dish', img, conf)
    names = model('dish').names
    rows, regions = [], []
    if res.boxes is None or not len(res.boxes):
        return [], [], None, ['The dish model found nothing it knows (it covers 100 UECFoodPix dishes).']
    masks = res.masks.data.cpu().numpy() > 0.5 if res.masks is not None else [None] * len(res.boxes)
    food = np.zeros(img.shape[:2], bool)
    for m in masks:
        if m is not None:
            food |= m
    _, cm2_px, _, plate, _ = scale_from_plate(img, food if food.any() else None, plate_cm, fallback_view_cm)
    boxes = res.boxes.xyxy.cpu().numpy()
    kept_unknown = []
    for i in np.argsort(-res.boxes.conf.cpu().numpy()):
        name = names[int(res.boxes.cls[i])]
        c = float(res.boxes.conf[i])
        if name == 'others':      # parts of one unrecognised region: keep only the outer box
            if any(_inside(boxes[i], boxes[j]) >= 0.7 for j in kept_unknown):
                continue
            kept_unknown.append(i)
        m = masks[i]
        area = float(m.sum()) * cm2_px if m is not None else None
        e = SERVING_DB.get(name)
        if name in NOT_COUNTED or e is None:
            rows.append({'food': 'unrecognised food' if name == 'others' else name, 'group': 'dish', 'conf': c,
                         'area': area, 'grams': None, 'kcal': None, 'low': None, 'high': None,
                         'basis': 'not counted: ' + ('drink' if name == 'beverage' else 'not one of the 100 dishes')})
        else:
            kcal = e['serving_g'] * e['kcal_100g'] / 100
            rr = e['range_pct'] / 100
            rows.append({'food': name, 'group': 'dish', 'conf': c, 'area': area, 'grams': e['serving_g'],
                         'kcal': kcal, 'low': kcal * (1 - rr), 'high': kcal * (1 + rr),
                         'basis': 'typical serving, ' + STATUS.get(e['verified'], '?')})
        regions.append(m)
    return rows, regions, plate, ['Each dish counts as one typical serving; the plate is used only to report its area.']


def dish_hint(img, conf):
    if model('dish') is None:
        return ''
    res = _predict('dish', img, conf)
    if res.boxes is None or not len(res.boxes):
        return ''
    names = model('dish').names
    seen = {}
    for c, s in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        n = names[int(c)]
        if n not in NOT_COUNTED:
            seen[n] = max(seen.get(n, 0), s)
    if not seen:
        return ''
    return 'The dish model also sees: ' + ', '.join(f'{n} ({s:.2f})' for n, s in sorted(seen.items(), key=lambda kv: -kv[1])) + '.'


# ---------------------------------------------------------------- drawing and table
def _bgr(hex_color):
    v = hex_color.lstrip('#')
    return int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16)


def draw(img_rgb, rows, regions, plate):
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = out.shape[:2]
    fs = max(0.5, min(h, w) / 800)
    th = max(1, round(fs * 2))
    if plate is not None:
        box = ((plate['cx'], plate['cy']), (plate['a1'], plate['a2']), plate['angle'])
        cv2.ellipse(out, box, (255, 255, 255), th + 2, cv2.LINE_AA)
        cv2.ellipse(out, box, (40, 40, 40), th, cv2.LINE_AA)
    for n, (row, m) in enumerate(zip(rows, regions), 1):
        color = _bgr(COLORS[(n - 1) % len(COLORS)]) if row['kcal'] is not None else (150, 150, 150)
        if m is None or not m.any():
            continue
        out[m] = (0.5 * out[m] + 0.5 * np.array(color)).astype(np.uint8)
        lab = cv2.connectedComponents(m.astype(np.uint8))[1]
        ys, xs = np.nonzero(m)
        sizes = np.bincount(lab[ys, xs])
        k = int(np.argmax(sizes[1:]) + 1) if len(sizes) > 1 else 0
        yy, xx = np.nonzero(lab == k)
        text = f'{n} {row["food"]}'
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        x0 = int(np.clip(int(np.median(xx)) - tw // 2, 2, max(2, w - tw - 4)))
        y0 = int(np.clip(int(np.median(yy)), tht + 6, h - 6))
        cv2.rectangle(out, (x0 - 3, y0 - tht - 5), (x0 + tw + 3, y0 + 5), color, -1)
        cv2.putText(out, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def height_image(H, img_rgb, food):
    """Colour the predicted height inside the detected foods (light = flat, dark = tall) over a faint copy of the photo."""
    vmax = max(1.0, float(np.percentile(H[food], 99))) if food.any() else 1.0
    stops = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in SEQ], float)
    pos = np.linspace(0, 1, len(stops))
    t = np.clip(H / vmax, 0, 1)
    rgb = np.stack([np.interp(t, pos, stops[:, k]) for k in range(3)], axis=-1)
    base = cv2.cvtColor(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(float)
    out = np.where(food[..., None], rgb, 0.75 * 255 + 0.25 * base).astype(np.uint8)
    h, w = out.shape[:2]
    fs = max(0.5, min(h, w) / 800)
    label = f'height: white 0 cm, dark blue {vmax:.1f} cm or more'
    (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    cv2.rectangle(out, (4, 4), (tw + 14, tht + 16), (255, 255, 255), -1)
    cv2.putText(out, label, (9, tht + 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (25, 25, 25), 1, cv2.LINE_AA)
    return out


def rows_table(rows):
    def r1(v):
        return None if v is None else round(float(v))
    data = [[n, r['food'], r['group'], round(r['conf'], 2), r1(r['area']), r1(r['grams']), r1(r['kcal']),
             r1(r['low']), r1(r['high']), r['basis'], 1 if r['kcal'] is not None else 0]
            for n, r in enumerate(rows, 1)]
    return pd.DataFrame(data, columns=COLUMNS)


def total_markdown(df):
    if df is None or len(df) == 0:
        return '**No food found.**'
    f = pd.to_numeric(df['portion ×'], errors='coerce').fillna(0).clip(0, 20)
    k = pd.to_numeric(df['kcal'], errors='coerce').fillna(0)
    lo = pd.to_numeric(df['low'], errors='coerce').fillna(0)
    hi = pd.to_numeric(df['high'], errors='coerce').fillna(0)
    g = pd.to_numeric(df['grams'], errors='coerce').fillna(0)
    n = int(((f > 0) & (k > 0)).sum())
    if n == 0:
        return '**No calories estimated.** None of the items has a calorie value.'
    return (f'## About {round((f * k).sum())} kcal\n'
            f'Range {round((f * lo).sum())} to {round((f * hi).sum())} kcal · about {round((f * g).sum())} g of food · '
            f'{n} item{"s" if n != 1 else ""}')


def run(image, method, plate_cm, conf, fallback_view_cm):
    empty = pd.DataFrame(columns=COLUMNS)
    if image is None:
        return None, None, empty, 'Upload a meal photo first.', ''
    img = _prepare(image)
    methods = available_methods()
    notes = []
    if method not in methods:
        notes.append(f'"{method}" is not installed, so "{methods[0]}" was used.')
        method = methods[0]
    H = None
    if method in (METHOD_VOL, METHOD_ING):
        rows, regions, plate, more, H = analyze_ingredients(img, conf, plate_cm, fallback_view_cm, method == METHOD_VOL)
        hint = dish_hint(img, max(conf, 0.4))
        if hint:
            more.append(hint)
    else:
        rows, regions, plate, more = analyze_dishes(img, conf, plate_cm, fallback_view_cm)
    notes += more
    if not rows:
        notes.append('Nothing found. Try a photo from above with the whole plate in view, or lower the confidence.')
    notes.append('Use **portion ×** in the table to correct an item (0 removes it); the total updates.')
    df = rows_table(rows)
    food = np.zeros(img.shape[:2], bool)
    for m in regions:
        if m is not None:
            food |= m
    hm = height_image(H, img, food) if H is not None else None
    return draw(img, rows, regions, plate), hm, df, total_markdown(df), '\n'.join(f'- {n}' for n in notes)


# ---------------------------------------------------------------- user interface
HEADER = """# Meal photo calorie estimator
Take a photo **from directly above with the whole plate in view**. The app outlines each food, estimates how much there is, and turns that into grams and calories.
"""

FOOTER = """**How it works.** An ingredient segmenter trained on FoodSeg103 (103 ingredients) outlines each food, and the plate rim sets the scale. *Volume method:* a height network trained on Nutrition5k depth images predicts how high the food is at every point, giving volume per food × density for its group. *Area method:* the food's area × grams per cm² for its group, so the height is assumed typical. Both are fitted on weighed Nutrition5k dishes. *Dish method:* a detector fine-tuned on UECFoodPix (100 dishes) with typical-serving calories.

**Limits.** The plate size is an assumption (26 cm unless you change it). The height model was trained on one cafeteria's overhead photos, so angled shots, unusual plates and lighting are less reliable. Not for medical or dietary use.

Data: FoodSeg103 (Wu et al., 2021), Nutrition5k (Thames et al., 2021), UECFoodPix Complete (Okamoto & Yanai, 2021), USDA FoodData Central.
"""


def build_ui():
    import gradio as gr
    methods = available_methods()
    with gr.Blocks(title='Meal photo calorie estimator') as demo:
        gr.Markdown(HEADER)
        with gr.Row():
            with gr.Column():
                image = gr.Image(type='numpy', label='Meal photo', sources=['upload', 'webcam', 'clipboard'])
                method = gr.Radio(methods, value=methods[0], label='Method')
                with gr.Accordion('Settings', open=False):
                    plate_cm = gr.Slider(15, 35, value=26, step=0.5, label='Plate diameter (cm)')
                    conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label='Detection confidence threshold')
                    fallback = gr.Slider(15, 60, value=35, step=1,
                                         label="If no plate is found: width of the photo's short side (cm)")
                go = gr.Button('Estimate calories', variant='primary')
            with gr.Column():
                annotated = gr.Image(label='What the app sees', interactive=False)
                total = gr.Markdown()
        heightmap = gr.Image(label='Estimated food height (volume method only)', interactive=False)
        table = gr.Dataframe(headers=COLUMNS, label='Foods (edit "portion ×" to correct an item)', interactive=True,
                             wrap=True, static_columns=[i for i in range(len(COLUMNS)) if i != EDIT_COL])
        notes = gr.Markdown()
        gr.Markdown(FOOTER)
        inputs = [image, method, plate_cm, conf, fallback]
        outputs = [annotated, heightmap, table, total, notes]
        go.click(run, inputs, outputs)
        image.upload(run, inputs, outputs)
        table.input(total_markdown, table, total)
    return demo


demo = build_ui()

if __name__ == '__main__':
    demo.launch(share='--share' in sys.argv)
