---
title: Meal Photo Calorie Estimator
short_description: Outline each food, estimate its height and volume, and give grams and calories
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# Meal photo calorie estimator, version 3 (SEA710 Group 3)

Take a photo from directly above with the whole plate in view. The app outlines each food, estimates its height and volume, and turns that into grams and calories, with a range.

## How it works

| Step | What | Trained or calibrated on |
|---|---|---|
| 1. Find the foods | YOLO11s-seg ingredient segmenter, 103 classes | FoodSeg103 (`foodseg103_train_colab.ipynb`) |
| 2. Scale | The plate rim, found as an ellipse, sets cm per pixel; a tilted plate is corrected. Plate 26 cm unless changed | — |
| 3. Height | U-Net (ResNet34 encoder) predicts food height in cm at every pixel. The photo is first resized so one pixel covers the same ground distance as in training | Nutrition5k photos with depth-sensor heights (`portion_models_n5k_colab.ipynb`, part B) |
| 4. Portion | Volume per food × grams and kcal per cm³ for its food group (13 groups) | Nutrition5k weighed dishes (part B) |

Other methods in the app: **Ingredients + area** (no height: area × grams per cm², from part A) and **Whole dishes + typical servings** (UECFoodPix dish detector with `serving_db.csv`). The best installed method is the default.

## Files

| File | What it is | Where it comes from |
|---|---|---|
| `app.py`, `plate.py`, `portion_common.py`, `height_net.py` | The app, plate finder, food groups, and height network | this folder |
| `fine-tunedSegModel.pt`, `serving_db.csv` | Dish detector and serving table | the team's earlier work |
| **`foodseg103_seg.pt`** | Ingredient segmenter | `foodseg103_train_colab.ipynb` → `MyDrive/foodcal_runs/` |
| **`portion_model.json`** | Area model (grams and kcal per cm²) | `portion_models_n5k_colab.ipynb` part A → `MyDrive/foodcal_runs/` |
| **`height_model.pt`**, **`portion_model_height.json`** | Height model and volume densities | `portion_models_n5k_colab.ipynb` part B → `MyDrive/foodcal_runs/` |

Any missing file just removes that method: no height files means the area method is used, no ingredient model means the dish method is used.

## Run it

**On Colab:** open `foodcal_app_colab.ipynb` and run cells 1 and 2. It fetches the trained files from `MyDrive/foodcal_runs/` and prints a public link that lasts 72 hours.

**Locally:** `pip install -r requirements.txt gradio==6.33.0`, then `python app.py` and open http://127.0.0.1:7860.

**As a hosted website (Hugging Face Spaces, free):** create a Space (SDK **Gradio**, hardware **CPU basic**), then go to Files › Add file › Upload files and upload every file above, including this README. The build takes a few minutes.

## Limits

- The plate size is an assumption (26 cm by default). A 23 cm plate taken as 26 cm overstates areas by about 28% and volumes by more, so change it under Settings. With no plate in view, the scale is a guess.
- The height model was trained on one cafeteria's overhead photos (Nutrition5k). Angled photos, unusual plates and lighting are less reliable, and the app says so when the plate looks tilted.
- Accuracy on held-out data is in `foodseg103_test_metrics.json` (ingredients) and `portion_model*.json` (portions). Results on your own photos may be worse.
- Not for medical or dietary use.

## Data

FoodSeg103 (Wu et al., ACM MM 2021) · Nutrition5k (Thames et al., CVPR 2021) · UECFoodPix Complete (Okamoto & Yanai, 2021; non-commercial research use) · USDA FoodData Central.
