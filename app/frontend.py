"""Front end of the meal-photo calorie estimator (SEA710 Group 3).

Only layout and formatting live here; all analysis is in backend.py. The page has one layout:
upload one or more photos, press Analyze, and get one card per photo with two separate sections:

    1. Portions and calories   photos taken from directly above: calories per food (portion model + plate as ruler)
       Whole plate             photos taken at an angle: one rough total for the plate (angled-photo model), if
                               angled_model.pt is installed; never mixed with the per-food portions
    2. What's on the plate     any angle: named dishes with typical-serving calories, and the ingredient mix

Run:   python frontend.py            (http://127.0.0.1:7860)
       python frontend.py --share    (adds a public link for 72 hours, e.g. on Colab)

To change the look, edit CSS and the html_* functions. To change the analysis, edit backend.py.
"""
from __future__ import annotations

import base64
import csv
import html
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import backend as be

BACKEND = be.build_backend()

VIEW_CHOICES = {
    'Detect automatically': 'auto',
    'From directly above': 'top',
    'At an angle': 'angle',
}

INTRO = """
# Meal photo calorie estimator
Upload one or more meal photos. **Photos taken from directly above, with the whole plate in view,** get portion sizes and calories.
Photos from any angle get the dishes and ingredients the models recognise.
""" + ("Photos taken at an angle also get a rough calorie total for the whole plate.\n"
       if BACKEND.angled is not None else "")

CSS = """
.fc-card {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 18px 20px; margin: 0 0 18px 0;
          background: var(--block-background-fill);}
.fc-head {display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;}
.fc-head h3 {margin: 0; font-size: 1.1rem;}
.fc-badge {font-size: 0.8rem; padding: 3px 10px; border-radius: 999px; border: 1px solid var(--border-color-primary);}
.fc-badge.top {background: #e8f1fc; color: #0e3d7e; border-color: #84b9f3;}
.fc-badge.angled, .fc-badge.unknown {background: #f3f3f3; color: #444; border-color: #ccc;}
.fc-reason {color: var(--body-text-color-subdued); font-size: 0.9rem; margin: 6px 0 4px 0;}
.fc-section {margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border-color-primary);}
.fc-section h4 {margin: 0 0 8px 0; font-size: 1rem;}
.fc-total {font-size: 1.6rem; font-weight: 600; margin: 2px 0;}
.fc-sub {color: var(--body-text-color-subdued); font-size: 0.9rem;}
.fc-imgs {display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 460px)); gap: 12px; margin: 10px 0;}
.fc-imgs figure {margin: 0;}
.fc-imgs img {width: 100%; border-radius: 8px; display: block;}
.fc-imgs figcaption {font-size: 0.8rem; color: var(--body-text-color-subdued); margin-top: 4px;}
table.fc-table {width: 100%; border-collapse: collapse; font-size: 0.9rem; margin: 6px 0; border: 0 !important;}
.fc-card table.fc-table th, .fc-card table.fc-table td {border-left: 0 !important; border-right: 0 !important; border-top: 0 !important;}
table.fc-table th {text-align: left; font-weight: 600; border-bottom: 1px solid var(--border-color-primary); padding: 6px 8px;}
table.fc-table td {border-bottom: 1px solid var(--border-color-primary); padding: 6px 8px;}
table.fc-table td.num, table.fc-table th.num {text-align: right; font-variant-numeric: tabular-nums;}
.fc-dot {display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: middle;}
.fc-chips {display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0;}
.fc-chip {font-size: 0.85rem; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--border-color-primary);}
.fc-notes {margin: 8px 0 0 0; padding-left: 18px; color: var(--body-text-color-subdued); font-size: 0.85rem;}
.fc-empty {color: var(--body-text-color-subdued); padding: 30px 0; text-align: center;}
"""


# ---------------------------------------------------------------- formatting helpers
def esc(x) -> str:
    return html.escape(str(x))


def num(x, unit='', nd=0) -> str:
    return '–' if x is None else f'{x:,.{nd}f}{unit}'


def img_tag(rgb: np.ndarray, alt: str, max_side=900) -> str:
    """Embed an RGB image as a JPEG data URL (keeps the page self-contained)."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return f'<img alt="{esc(alt)}" src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}">'


def figure(rgb, caption) -> str:
    return f'<figure>{img_tag(rgb, caption)}<figcaption>{esc(caption)}</figcaption></figure>'


def notes_list(notes) -> str:
    notes = [n for n in notes if n]
    return '<ul class="fc-notes">' + ''.join(f'<li>{esc(n)}</li>' for n in notes) + '</ul>' if notes else ''


# ---------------------------------------------------------------- sections
def html_portions(pr: be.PortionResult) -> str:
    rows = ''.join(
        f'<tr><td><span class="fc-dot" style="background:{it.color}"></span>{k}. {esc(it.name)}</td>'
        f'<td>{esc(it.group)}</td><td class="num">{num(it.area_cm2, " cm²")}</td>'
        f'<td class="num">{num(it.grams, " g")}</td><td class="num"><b>{num(it.kcal)}</b></td>'
        f'<td class="num">{num(it.kcal_low)}–{num(it.kcal_high)}</td></tr>'
        for k, it in enumerate(pr.items, 1))
    figs = figure(pr.overlay, 'Foods found and the plate rim used for scale')
    if pr.height_view is not None:
        figs += figure(pr.height_view, 'Estimated food height')
    return f"""
    <div class="fc-section">
      <h4>Portions and calories</h4>
      <div class="fc-total">About {num(pr.total_kcal)} kcal</div>
      <div class="fc-sub">Likely range {num(pr.total_low)}–{num(pr.total_high)} kcal · about {num(pr.total_grams)} g of food ·
           method: {esc(pr.method)}</div>
      <div class="fc-imgs">{figs}</div>
      <table class="fc-table">
        <tr><th>Food</th><th>Group</th><th class="num">Area</th><th class="num">Grams</th>
            <th class="num">kcal</th><th class="num">Range</th></tr>{rows}
      </table>
      {notes_list([pr.scale_note, pr.accuracy_note] + pr.notes)}
    </div>"""


def html_dishes(dr: be.DishResult) -> str:
    if dr.dishes:
        rows = ''.join(
            f'<tr><td><span class="fc-dot" style="background:{d.color}"></span>{esc(d.name)}</td>'
            f'<td class="num">{d.conf:.2f}</td><td class="num">{num(d.serving_g, " g")}</td>'
            f'<td class="num"><b>{num(d.kcal)}</b></td><td class="num">{num(d.kcal_low)}–{num(d.kcal_high)}</td>'
            f'<td>{esc(d.status)}</td></tr>' for d in dr.dishes)
        dish_html = f"""
        <table class="fc-table">
          <tr><th>Dish</th><th class="num">Confidence</th><th class="num">Typical serving</th>
              <th class="num">kcal per serving</th><th class="num">Range</th><th>Calorie value</th></tr>{rows}
        </table>"""
        fig = f'<div class="fc-imgs">{figure(dr.overlay, "Dishes recognised")}</div>'
    else:
        dish_html, fig = '', ''
    chips = ''.join(f'<span class="fc-chip">{esc(n)} · {s * 100:.0f}%</span>' for n, c, s in dr.ingredients)
    ing_html = (f'<div class="fc-sub">Ingredients seen, by share of the food area:</div><div class="fc-chips">{chips}</div>'
                if chips else '<div class="fc-sub">No ingredients recognised.</div>')
    extra = [f'{dr.unrecognised} region(s) look like food the dish model does not know.'] if dr.unrecognised else []
    return f"""
    <div class="fc-section">
      <h4>What's on the plate</h4>
      {fig}{dish_html}{ing_html}
      {notes_list(dr.notes + extra + ['Dish calories are for one typical serving and are not added to the portion estimate above.'])}
    </div>"""


def html_whole_plate(pe: be.PlateEstimate) -> str:
    return f"""
    <div class="fc-section">
      <h4>Whole plate (angled-photo model)</h4>
      <div class="fc-total">About {num(pe.kcal)} kcal</div>
      <div class="fc-sub">Likely range {num(pe.kcal_low)}–{num(pe.kcal_high)} kcal · about {num(pe.grams)} g of food ·
           fat {num(pe.fat_g, " g")} · carbs {num(pe.carb_g, " g")} · protein {num(pe.protein_g, " g")}</div>
      {notes_list([pe.accuracy_note] + pe.notes + ['Calories per food are only estimated for photos taken from directly '
                                                   'above.'])}
    </div>"""


BADGE = {'top': ('top', 'Taken from above'), 'angled': ('angled', 'Taken at an angle'), 'unknown': ('unknown', 'Angle unknown')}


def html_report(rep: be.PhotoReport) -> str:
    cls, label = BADGE[rep.view]
    if rep.portion is not None:
        portion = html_portions(rep.portion)
    elif rep.plate_estimate is not None:
        portion = html_whole_plate(rep.plate_estimate)
    else:
        portion = ('<div class="fc-section"><h4>Portions and calories</h4><div class="fc-sub">Not estimated for this photo. '
                   'Take the photo from directly above with the whole plate in view, or choose "From directly above" '
                   'if it already is.</div></div>')
    return f"""
    <div class="fc-card">
      <div class="fc-head"><h3>{esc(rep.name)}</h3><span class="fc-badge {cls}">{label}</span></div>
      <div class="fc-reason">{esc(rep.view_reason)}</div>
      {portion}
      {html_dishes(rep.dishes)}
    </div>"""


def html_status() -> str:
    rows = ''.join(f'<tr><td>{esc(k)}</td><td>{esc("yes" if v is True else "no" if v is False else v)}</td></tr>'
                   for k, v in BACKEND.status().items() if v != '')
    return f'<table class="fc-table">{rows}</table>'


# ---------------------------------------------------------------- actions
def write_csv(reports) -> str | None:
    rows = be.reports_to_rows(reports)
    if not rows:
        return None
    path = Path(tempfile.mkdtemp()) / 'calorie_results.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=be.CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return str(path)


def analyze(files, view_label, plate_cm, progress=None):
    if not files:
        return '<div class="fc-empty">Upload one or more photos and press Analyze.</div>', None
    view = VIEW_CHOICES.get(view_label, 'auto')
    reports, cards = [], []
    for k, f in enumerate(files):
        path = f if isinstance(f, str) else getattr(f, 'name', str(f))
        name = Path(path).name
        if progress is not None:
            progress((k, len(files)), desc=f'Analysing {name}')
        try:
            rep = BACKEND.analyze(be.load_photo(path), name, view, float(plate_cm))
            reports.append(rep)
            cards.append(html_report(rep))
        except Exception as e:      # one bad file should not stop the others
            cards.append(f'<div class="fc-card"><div class="fc-head"><h3>{esc(name)}</h3></div>'
                         f'<div class="fc-sub">Could not analyse this file: {esc(type(e).__name__)}: {esc(e)}</div></div>')
    return ''.join(cards), write_csv(reports)


# ---------------------------------------------------------------- layout
def build_ui():
    import gradio as gr

    def run(files, view_label, plate_cm, progress=gr.Progress()):
        return analyze(files, view_label, plate_cm, progress)

    with gr.Blocks(title='Meal photo calorie estimator') as demo:
        gr.Markdown(INTRO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                files = gr.File(label='Meal photos', file_count='multiple', file_types=['image'])
                view = gr.Radio(list(VIEW_CHOICES), value='Detect automatically', label='How was the photo taken?')
                plate = gr.Slider(15, 35, value=BACKEND.cfg.plate_cm, step=0.5, label='Plate diameter (cm)',
                                  info='Used as the ruler for portions. Measure your plate for best results.')
                go = gr.Button('Analyze', variant='primary')
                csv_out = gr.File(label='Results as CSV', interactive=False)
                with gr.Accordion('About the models', open=False):
                    gr.HTML(html_status())
            with gr.Column(scale=3):
                results = gr.HTML('<div class="fc-empty">Upload one or more photos and press Analyze.</div>')
        go.click(run, [files, view, plate], [results, csv_out])
    return demo


if __name__ == '__main__':
    build_ui().launch(share='--share' in sys.argv, css=CSS)
