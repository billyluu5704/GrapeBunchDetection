# outputs/ index

Results in the order of the project story. Single-split numbers use the 5-image farm test set
(219 near-row bunches); cross-validation numbers use all 22 labelled farm images.

| Folder | What is in it | Key result |
|---|---|---|
| `eval/zenodo_test_*.json` | Zenodo model on the Zenodo test set (2035 images) | SAHI F1 0.944: the model works on web-style data |
| `eval/farm_zenodo_only_*.json` | Same model on farm photos, no farm training | F1 about 0.01: it does not transfer to the farm |
| `eval/farm_ft_*.json` | Fine-tuned on 11 farm photos (single split) | SAHI F1 0.664, MAE 5.0 |
| `eval/farm_ft_online_sahi.json` | Zenodo, then online images, then farm (single split) | F1 0.674, MAE 4.4 |
| `eval/visible_only_experiment/` | Training without occluded bunches | No gain (F1 0.596 against 0.602) |
| `sweeps/` | 9 SAHI merge and tiling settings on val | Current setting is already the best; merging hurts |
| `cross_validation/cv_base.*` | 4-fold CV, Zenodo, then farm | F1 0.660, per-image count accuracy 83.7% |
| `cross_validation/cv_online.*` | 4-fold CV, Zenodo, then online, then farm | F1 0.690, 85.5%: online stage +3 F1, 3 of 4 folds |
| `label_review/` | 62 model-found bunches missing from the labels, checked by hand | Candidates, crops, reject list |
| `cross_validation/cv_online_relabel.*` | Same CV models scored on corrected labels | Not independent (the added boxes came from these models) |
| `cross_validation/cv_online_v2.*` | CV retrained on corrected labels: **the reported result** | Per-image count accuracy 88.7%, total 95.2%, MAE 5.05, F1 0.700 |
| `cross_validation/cv_online_v2_check.*` | The same v2 fold models re-scored after the code cleanup | Identical to v2, plus each photo's true and predicted count |
| `yield/row5.json` | Yield factor fitted on the row-5 harvest (`estimate_yield.py`) | 0.103 lb per detected bunch; 349 harvested vs 474 labelled vs 514 detected |
| `training_logs/farm_final.log` | Final model, all 22 images, 75 epochs | Use `runs/farm_final/weights/last.pt`, threshold 0.5 |
| `figures/` | Graphs for the presentation, made by `scripts/plot_results.py` (and `plot_confusion.py` for the single-split matrices) | `1_` to `6_` in slide order |
| `overlays/` | Prediction and error overlays (fp_diagnostic: green TP, red background FP, orange FP on a bunch, cyan miss) | |
| `data/` | Generated config data (capture catalog, Zenodo data.yaml) | |

Each `.json` has a matching `.log` where the run was logged with `tee`.
