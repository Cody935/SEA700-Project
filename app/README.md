# Meal photo calorie estimator, v5 (front end + back end)

- `frontend.py`: the web page (Gradio). Upload photos, see one card per photo, download a CSV. Layout only.
- `backend.py`: all analysis, as swappable parts (plate finder, ingredient model, dish model, height model, portion model, angled-photo model, serving table, drawing). Run `python backend.py photo.jpg` to test without the page.

**New in v5:** photos taken at an angle get a separate "Whole plate (angled-photo model)" section with one rough total (kcal, grams, fat, carbs, protein), when `angled_model.pt` is in the folder. Top-view photos are unchanged. The height model is now chosen on its calorie error (what the app shows) instead of its mass error, so with the v2 files it is used automatically.

## Files that must sit next to the two .py files

| File | From |
|---|---|
| `foodseg103_seg.pt` | FoodSeg103 training notebook |
| `fine-tunedSegModel.pt`, `serving_db.csv` | the team's dish model and serving table |
| `portion_model.json` | portion notebook, part A |
| `height_model.pt`, `portion_model_height.json` | portion notebook v2, part B |
| `angled_model.pt` | `training/train_angled_model.py` (ResNet-34, trained on a laptop CPU; includes a bias calibration). Included in this folder; optional |

Any optional file that is missing is skipped and the rest of the app still works.

## Run

```
pip install -r requirements.txt
python frontend.py          # http://127.0.0.1:7860
python frontend.py --share  # public link (Colab)
```

Settings can be changed in `Config` (top of `backend.py`) or with environment variables, e.g. `FOODCAL_PLATE_CM=23`, `FOODCAL_USE_HEIGHT=never`, `FOODCAL_USE_ANGLED=never`.
