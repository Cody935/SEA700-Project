# Meal photo calorie estimator, v4 (front end + back end)

- `frontend.py`: the web page (Gradio). Upload photos, see one card per photo, download a CSV. Layout only.
- `backend.py`: all analysis, as swappable parts (plate finder, ingredient model, dish model, height model, portion model, serving table, drawing). Run `python backend.py photo.jpg` to test without the page.

## Files that must sit next to the two .py files

| File | From |
|---|---|
| `foodseg103_seg.pt` | FoodSeg103 training notebook (included) |
| `fine-tunedSegModel.pt`, `serving_db.csv` | the team's dish model and serving table (included) |
| `portion_model.json` | portion notebook, part A (included, from the Dec 3 run) |
| `height_model.pt`, `portion_model_height.json` | portion notebook v2, part B (**add after the v2 run**). They are used only if their test error beats the area model |

## Run

```
pip install -r requirements.txt
python frontend.py          # http://127.0.0.1:7860
python frontend.py --share  # public link (Colab)
```

Settings can be changed in `Config` (top of `backend.py`) or with environment variables, e.g. `FOODCAL_PLATE_CM=23`, `FOODCAL_USE_HEIGHT=never`.
