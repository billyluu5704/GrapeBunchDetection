# `scripts/`: command-line entry points

Command-line entry points over the package. Each one parses arguments, loads the config, calls package
functions, and prints a summary. Logic that is worth testing belongs in the package, not here.

Run from the `grapevision/` folder with the venv active. Every script prints its usage and an example
command with `--help`. Most take `--config` (a project config layered on the package defaults; see
`../configs/README.md`). The training, evaluation and label-review scripts take `--device auto` to pick
the least-loaded GPU.

## Which script do I need?

Scripts are listed in the order you use them. "GPU" means the script needs the detector stack
(`ultralytics`, `sahi`, `torch`).

| Stage | Script | GPU | What it does | Writes |
|---|---|---|---|---|
| **1. Prepare data** | `build_catalog.py` | no | Indexes the capture folders and previews the train/val/test split | `outputs/catalog.csv` |
| | *(label in CVAT, export COCO 1.0)* | | | |
| | `export_dataset.py` | no | Turns a CVAT export into a YOLO dataset and quality crops | `datasets/<name>/` |
| | `build_online_dataset.py` | no | Cleans the online vineyard photos into a YOLO dataset for the first fine-tune | `datasets/online_vineyard/` |
| **2. Fix labels** | `label_review.py` | yes | Lists confident detections with no label, so you can check them for missed bunches | `outputs/label_review/` |
| | `merge_candidates.py` | no | Adds the accepted candidates to the labels as new bunch boxes | a new COCO JSON |
| **3. Train** | `train_detector.py` | yes | Trains or fine-tunes the detector | `runs/<name>/weights/` |
| | `cross_validate.py` | yes | Trains and tests 4 folds so every farm image is tested once: the accuracy we report | `outputs/cross_validation/` |
| **4. Evaluate** | `eval_counts.py` | yes | Scores counts and boxes on a held-out split | `outputs/eval/` |
| | `sweep_inference.py` | yes | Compares inference settings on the val split | `outputs/sweeps/` |
| | `fp_diagnostic.py` | yes | Explains where false positives and missed bunches come from | printed report, optional overlays |
| | `plot_confusion.py` | no | Draws confusion matrices from the `eval_counts.py` results | `outputs/figures/` |
| | `plot_results.py` | no | Draws the presentation graphs from the saved results | `outputs/figures/` |
| **5. Count** | `run_pipeline.py` | yes | Counts bunches in every cataloged photo | `outputs/annotated/`, `outputs/per_*.csv` |
| **6. Yield** | `estimate_yield.py` | no | Fits pounds per detected bunch on a weighed row and estimates yield | `outputs/yield/` |
| **Helper** | `best_gpu.py` | no | Prints the least-loaded GPU, or runs a command on it | |

For what each output folder holds and which results are the final ones, see `../outputs/README.md`.

The sections below describe the four core scripts in more detail. For the others, `--help` is the
reference.

---

## `build_catalog.py --config configs/west_zone2.yaml`

1. For each folder in `paths.captures`: `data.scan_capture`, then prints image and video counts and the
   landscape/portrait split.
2. Writes all records to `paths.catalog_csv` with `data.write_catalog`.
3. Runs `data.group_split` on the images with the config's `split` settings and prints which groups land
   in train/val/test. It only *previews* the split; nothing is copied. `export_dataset.py` recomputes the
   same split, which is deterministic for a given seed and set of photos.

## `export_dataset.py --coco <export.json> --capture <capture folder> --out <dir> [--near-only] [--config ...]`

1. `data.load_coco` reads the labels, then matches them to photos by `rel_path` = COCO `file_name`.
2. If any labeled file isn't found under `--capture`, it **exits with an error** listing examples. The
   usual cause is uploading files to CVAT one by one instead of as a zip, which loses the
   `row5/Section1/` part of the name.
3. Splits only the *labeled* photos with `data.group_split` (by `split.level`).
4. Per split:
   - `data.export_yolo_split` → `<out>/detector/<split>/{images,labels}/`. With `--near-only`, far-row boxes
     are left out.
   - `quality.export_quality_crops` → `<out>/quality/<split>/<class>/*.jpg`.
5. `detect.write_data_yaml` → `<out>/detector/data.yaml`.

Relative `--out` paths resolve against the project root.

## `train_detector.py --data <data.yaml> [--epochs 150] [--name detector] [--workers 4] [--config ...]`

Calls `detect.train_detector` with `detector.weights`, `detector.imgsz` and `detector.device` from the
config (`cuda:0` becomes Ultralytics' `0`), and `split.seed`. Output goes to `runs/<name>/`. The
`if __name__ == "__main__":` guard is required on Windows (see `detect/README.md`). Lower `--workers` if
RAM runs short.

## `run_pipeline.py --weights <best.pt> [--level row|section|image] [--config ...]`

1. Reads `outputs/catalog.csv` (run `build_catalog.py` first) and keeps the images.
2. `count.build_pipeline(cfg)` with `detector.weights` overridden by `--weights`.
3. Per image: `pipeline.run`, then appends a row to `outputs/per_image.csv`
   (`capture, rel_path, row, section, detected, near, countable`). Saves
   `viz.draw_result` to `outputs/annotated/<capture>__<label_stem>.jpg` and prints the three counts.
4. `count.aggregate` at `--level` → `outputs/per_<level>.csv`.

It runs on *all* cataloged images, including those used for training. Those counts show what the model
does, but they don't measure accuracy. Accuracy comes from `eval/` on the test split.

## Estimating yield for a new row

The yield factor in `outputs/yield/row5.json` was fitted on the row-5 harvest. It is pounds per bunch
*detected*, so new counts must come from the same detector settings:

1. Count the row: `run_pipeline.py --config configs/farm_count.yaml --weights runs/farm_final/weights/last.pt --level row`
   (first add the capture to `paths.captures` in that config and run `build_catalog.py --config configs/farm_count.yaml`).
2. Take the row's `detected` column from `outputs/per_row.csv`.
3. Estimate: `estimate_yield.py --harvest configs/harvest_row5.yaml --cv-report cv_online_v2_check.json --detected <count>`.

The factor rests on one harvested row, and its uncertainty band covers detector error only; see the
script's `--help`.

## Testing

`tests/test_scripts.py` runs `build_catalog.py` and `export_dataset.py` in a subprocess against a fake
capture, as a user would, including the missing-file error. The two GPU scripts are covered through the
package functions they call (`tests/test_backends.py`).
