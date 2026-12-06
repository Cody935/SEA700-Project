# Angled-photo model: results (Dec 5, 2026)

Model: ResNet-34, 224 px, trained on frames of Nutrition5k side-view videos (3 of 4 stored frames per video), 12 epochs on a laptop CPU, epoch 7 kept (lowest validation error), then a bias calibration fitted on the validation dishes only. The model file is `app/angled_model.pt`.

| Folder / file | What it is | Use it for the report? |
|---|---|---|
| `final_calibrated/` | **The final model's test results**: tables (`angled_results_summary.csv`, `..._macros.csv`, `..._per_camera.csv`), figures (`fig_angled_scatter.png`, `fig_angled_per_camera.png`, `fig_angled_examples.png`), per-dish and per-frame test predictions, the dish list with splits, and a corrected `angled_model.json` | **Yes** |
| `comparison_overhead_vs_angled.csv` | Overhead models vs the angled model on the 472 test dishes both cover | Yes (indicative; different inputs and training sets) |
| `fig_angled_training_12epochs.png` | Validation error over the 12 training epochs (best epoch 7) | Yes (this is the training curve of the final model) |
| `fig_side_views.png`, `probe_cameras.png` | The four side cameras for one dish | Yes (method figure) |
| `first_run_uncalibrated/` | Results of the same weights **before** calibration, plus `training_history_12_epochs.csv` | For "before vs after calibration" only |
| `finetune_not_used/` | History of a 3-epoch fine-tuning pass that made validation worse and was discarded | Mention only; do not use its figures |

Notes
- The `_ft` file names from the run (`angled_model_ft.pt`, `angled_outputs_ft.zip`) are misleading: the weights are identical to the first run; only the calibration constants differ.
- Headline (single photo, 671 test dishes): median error 20.5% mass, 25.7% kcal; average-dish guess 53.3% / 64.7%. Kcal mean absolute error (68.3) did not improve with calibration.
- Test-set caveat: 65 of 705 official test dishes have an identical dish in train scanned under 5 minutes apart.
- See the repository README and the project website for the full story; the commands that were run are listed at the top of `training/train_angled_model.py`.
