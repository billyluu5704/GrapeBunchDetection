r"""Runs section-grouped k-fold cross-validation of the farm fine-tune.

Every labelled farm image is tested exactly once.

Usage:

    python scripts/cross_validate.py \
        --dataset-dir datasets/west_zone2_near/detector \
        --config configs/farm_finetune.yaml \
        --weights runs/online_ft/weights/best.pt --name cv_online \
        --device auto [inference flags as for eval_counts.py]

What it does:

- Pools every image under --dataset-dir/{train,val,test} and groups them by
  section (row5__Section1 ...), so the shots of one section never straddle
  train and test.
- Deals the sections into --folds groups per row. The --seed is fixed, so two
  runs with different --weights get identical folds and can be compared
  image for image. Fold i: test = group i, val = group i+1, train = the rest.
- Trains each fold from --weights (runs/<name>_fold<i>), tunes the threshold
  on that fold's val split, and scores its test split. Test images are
  pooled over all folds for one count and box report, plus one per fold, in
  outputs/cross_validation/<name>.json, with the true and predicted count
  of every test image.
- --skip-train re-scores existing fold weights, e.g. with different inference
  flags (give --out a new name).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from grapevision.config import load_config, resolve_path
from grapevision.detect import train_detector, write_data_yaml
from grapevision.eval.heldout import (
    add_inference_args,
    infer_split,
    inference_settings,
    make_detector,
    pick_threshold,
    score,
    split_images,
)
from grapevision.gpu import use_best_gpu


def section_of(stem: str) -> str:
    """Returns the section of an exported image stem.

    The export flattens the capture path, so 'row5__Section1__sequence2'
    belongs to section 'row5__Section1'.

    Args:
        stem: The image file stem.

    Returns:
        The stem without its last '__' part.
    """
    return stem.rsplit("__", 1)[0] if "__" in stem else stem


def make_folds(sections: list[str], k: int, seed: int) -> list[list[str]]:
    """Deals each row's sections round-robin into k groups.

    Every group then mixes sections from different rows.

    Args:
        sections: Section names such as 'row5__Section1'.
        k: Number of groups.
        seed: Seed for the per-row shuffle.

    Returns:
        k lists of section names.
    """
    by_row: dict[str, list[str]] = defaultdict(list)
    for s in sorted(sections):
        by_row[s.split("__")[0]].append(s)
    rng = random.Random(seed)
    groups: list[list[str]] = [[] for _ in range(k)]
    offset = 0
    for row in sorted(by_row):
        secs = by_row[row]
        rng.shuffle(secs)
        for j, s in enumerate(secs):
            groups[(j + offset) % k].append(s)
        offset += len(secs)
    return groups


def write_fold(
    images: dict[str, list[Path]], groups: list[list[str]], i: int, root: Path
) -> Path:
    """Writes fold i as a YOLO dataset, replacing any old copy.

    Args:
        images: Image paths per section.
        groups: Section groups from make_folds().
        i: Fold index; group i is test and group i+1 is val.
        root: Folder for the fold's train, val and test splits.

    Returns:
        The fold's data.yaml.
    """
    k = len(groups)
    role = dict.fromkeys(groups[i], "test") | dict.fromkeys(
        groups[(i + 1) % k], "val"
    )
    if root.exists():
        shutil.rmtree(root)
    for section, paths in images.items():
        split = role.get(section, "train")
        for img in paths:
            for sub, src in (
                ("images", img),
                ("labels", img.parent.parent / "labels" / f"{img.stem}.txt"),
            ):
                dst = root / split / sub
                dst.mkdir(parents=True, exist_ok=True)
                if src.exists():
                    shutil.copy2(src, dst / src.name)
    return write_data_yaml(root)


def main() -> None:
    """Trains and scores every fold, then writes the pooled report."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="exported detector dataset whose splits are pooled",
    )
    parser.add_argument(
        "--weights", required=True, help="starting checkpoint for every fold"
    )
    parser.add_argument(
        "--name",
        required=True,
        help="run prefix: runs/<name>_fold<i> and the report name",
    )
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="fold assignment seed (keep equal across compared runs)",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="score existing runs/<name>_fold<i> weights",
    )
    parser.add_argument(
        "--device",
        default=None,
        help='"auto" = least-loaded GPU, or e.g. "1" (default: config)',
    )
    parser.add_argument(
        "--out",
        default=None,
        help="report name in outputs/cross_validation/ (default <name>.json)",
    )
    parser.add_argument("--config", default=None)
    add_inference_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    det = cfg["detector"]

    if args.device == "auto":
        train_device = use_best_gpu()
    else:
        train_device = (
            args.device
            if args.device is not None
            else det["device"].split(":")[-1]
        )
    infer_device = (
        f"cuda:{train_device}" if train_device.isdigit() else train_device
    )

    src = Path(args.dataset_dir)
    images: dict[str, list[Path]] = defaultdict(list)
    for split in ("train", "val", "test"):
        if (src / split / "images").is_dir():
            for p in split_images(src / split):
                images[section_of(p.stem)].append(p)
    groups = make_folds(list(images), args.folds, args.seed)
    n_images = sum(map(len, images.values()))
    print(f"{n_images} images in {len(images)} sections, {args.folds} folds:")
    for i, g in enumerate(groups):
        n_test = sum(len(images[s]) for s in g)
        print(
            f"  fold {i}: test {g} ({n_test} images), "
            f"val {groups[(i + 1) % args.folds]}"
        )

    settings = inference_settings(det, args)
    train_args = dict(cfg.get("train", {}))
    if args.batch is not None:
        train_args["batch"] = args.batch
    # Re-running a fold overwrites runs/<name>_fold<i> instead of making
    # _fold02.
    train_args["exist_ok"] = True

    pooled, folds_report = [], []
    for i in range(args.folds):
        fold_dir = resolve_path("datasets") / "cv" / args.name / f"fold{i}"
        data_yaml = write_fold(images, groups, i, fold_dir)
        run = f"{args.name}_fold{i}"
        weights = resolve_path("runs") / run / "weights" / "best.pt"
        if not args.skip_train:
            print(f"\n==== fold {i}: training {run}")
            train_detector(
                data_yaml,
                weights=args.weights,
                imgsz=det["imgsz"],
                epochs=args.epochs,
                device=train_device,
                workers=args.workers,
                project=resolve_path("runs"),
                name=run,
                seed=cfg["split"]["seed"],
                **train_args,
            )
        if not weights.exists():
            raise SystemExit(
                f"missing {weights}; train first (drop --skip-train)"
            )
        detector = make_detector(str(weights), settings, infer_device)
        val = infer_split(detector, fold_dir / "val")
        test = infer_split(detector, fold_dir / "test")
        threshold = pick_threshold(val, args.objective)
        result = score(test, threshold)
        # infer_split walks split_images in the same order, so zip pairs
        # each image with its own result.
        per_image = [
            {
                "image": path.stem,
                "true": len(gt),
                "pred": sum(d.score >= threshold for d in dets),
            }
            for path, (gt, dets) in zip(
                split_images(fold_dir / "test"), test, strict=True
            )
        ]
        folds_report.append(
            {
                "fold": i,
                "test_sections": groups[i],
                "weights": str(weights),
                **result,
                "per_image": per_image,
            }
        )
        pooled.extend(
            (g, [d for d in dets if d.score >= threshold]) for g, dets in test
        )
        b = result["boxes"]
        print(
            f"fold {i}: thr {threshold:.2f}  MAE {result['count']['mae']:.1f}  "
            f"P {b['precision']:.3f} R {b['recall']:.3f} F1 {b['f1']:.3f}"
        )

    # Detections were already cut at each fold's own val threshold.
    total = score(pooled, 0.0)
    total.pop("threshold")
    report = {
        "name": args.name,
        "start_weights": args.weights,
        "settings": settings,
        "objective": args.objective,
        "folds": args.folds,
        "seed": args.seed,
        "pooled_test": total,
        "per_fold": folds_report,
    }
    out = (
        resolve_path(cfg["paths"]["output_dir"])
        / "cross_validation"
        / (args.out or f"{args.name}.json")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    b, c = total["boxes"], total["count"]
    lo, hi = total["mae_ci95"]
    print(
        f"\nPOOLED over {c['n']} test images: MAE {c['mae']:.2f} "
        f"(95% CI {lo:.1f}-{hi:.1f}), "
        f"count accuracy {total['count_accuracy_per_image']:.3f} per image / "
        f"{total['count_accuracy_total']:.3f} total, "
        f"P {b['precision']:.3f} R {b['recall']:.3f} F1 {b['f1']:.3f}"
    )
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
