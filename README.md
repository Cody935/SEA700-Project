# Snap & Estimate: meal calories from a single photo

SEA710 course project (Seneca Polytechnic), Group 3: Cody, Kevin, Ryan, Amir.

Upload a photo of a meal and get an estimate of what is on the plate, how much of each food there is, and how many calories the meal has, with a stated range.

- **Project website (with the Colab live demo):** https://cody935.github.io/SEA700-Project/
- **Code:** this repository

> These are rough estimates for a course project, not medical or dietary advice.

## What is in the repository

| Folder | Contents |
|---|---|
| `app/` | The web app (Gradio): `frontend.py` (page) and `backend.py` (all analysis), the trained models (`*.pt`, `*.json`), the serving table and `requirements.txt` |
| `training/` | How each model was trained: `foodseg103_train_colab.ipynb` (ingredient segmenter), `portion_models_n5k_colab_v2.ipynb` (height network and portion models), `train_angled_model.py` (angled-photo whole-plate model) |
| `results/` | Result tables, per-dish predictions and figures for every model, and the Nutrition5k label check |
| `earlier_work/` | Our first pipeline, the dish detector evaluation, tests and earlier app versions |
| `docs/` | Source of the project website (GitHub Pages) |

## Try the app without installing anything

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Cody935/SEA700-Project/blob/main/app/run_in_colab.ipynb)

Open the notebook, choose **Runtime, Run all**, wait 2 to 4 minutes, and open the `gradio.live` link printed by the last cell. It runs in your own Colab session (a CPU runtime is enough). The project website also has this button.

## Run the app on your computer

```bash
git clone https://github.com/Cody935/SEA700-Project
cd SEA700-Project/app
pip install -r requirements.txt
python frontend.py          # opens http://127.0.0.1:7860
```

Python 3.10 to 3.12. The app runs on a CPU (about 0.7 s per overhead photo). To analyse a photo without the page: `python backend.py photo.jpg --top --plate-cm 26`.

## How it works

A photo taken from above goes through: (1) an ingredient segmenter (YOLO11s-seg, FoodSeg103), (2) a plate finder that sets the scale from the plate rim, (3) a height network (U-Net, trained on Nutrition5k depth), (4) a portion model (grams and kcal per cm³ for 13 food groups) and (5) the web app. A photo taken at an angle goes to a separate whole-plate model (ResNet-34 trained on Nutrition5k side-view video frames).

## Results (held-out test data)

| | Median error: mass | Median error: calories |
|---|---|---|
| Angled photo, one photo (whole plate, 671 dishes) | **20.5%** | **25.7%** |
| Angled photo, guessing the average dish | 53.3% | 64.7% |
| Overhead photo, full method (506 dishes) | 44.6% | 53.2% |
| Overhead photo, guessing the average dish | 50.4% | 57.8% |

The overhead method has the lowest mean absolute errors (93.2 g and 147.4 kcal against 115.3 g and 167.3 kcal for the average-dish guess). Ingredient segmenter: mask mAP50 0.33 on the FoodSeg103 test set. Details, limitations and figures are on the project website and in `results/`.

## Retrain

- Ingredient segmenter and height/portion models: open the notebooks in `training/` in Google Colab (T4 GPU) and Run all.
- Angled-photo model (needs ffmpeg; about 8 hours on a laptop CPU, much faster on a GPU):

```bash
cd training
pip install numpy pandas requests matplotlib pillow torch torchvision
python train_angled_model.py --stage download
python train_angled_model.py --stage train --arch resnet34 --img 224 --frames-per-video 3 --epochs 12 --allow-cpu
```

Options are described at the top of `train_angled_model.py`.

## Data and credits

Nutrition5k (Thames et al., CVPR 2021), FoodSeg103 (Wu et al., ACM MM 2021), UECFoodPix Complete (Okamoto and Yanai, 2021), ECUSTFD and USDA FoodData Central. Each dataset keeps its own licence; the datasets are not included here. Built with Ultralytics YOLO11, PyTorch, OpenCV, SciPy and Gradio.

## Use of AI

Most of the code and the first drafts of the text were written with Claude (Anthropic) and were run, checked and corrected by the team, who decided which approaches to keep. The datasets, measured results and the team's decisions are not AI-generated.
