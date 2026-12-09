"""Held-out evaluation shared by eval_counts.py, sweep_inference.py and cross_validate.py.

One inference pass per image at a low confidence floor; the real threshold is then picked on val (by count MAE
or by box F1) and applied unchanged to test, so test is never used for tuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from grapevision.eval.metrics import bootstrap_ci, count_metrics, detection_metrics, tune_threshold
from grapevision.io import load_image
from grapevision.types import Box, Detection

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2).tolist()

Scored = list[tuple[list[Box], list[Detection]]]  # one (ground truth, detections) pair per image


def read_yolo_boxes(label_path: Path, width: int, height: int) -> list[Box]:
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, w, h = (float(v) for v in parts[1:5])
            boxes.append(Box((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def split_images(split_dir: Path) -> list[Path]:
    return sorted(p for p in (split_dir / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def infer_split(detector: Any, split_dir: Path, limit: int | None = None) -> Scored:
    images = split_images(split_dir)[:limit]
    out = []
    for i, path in enumerate(images, 1):
        image = load_image(path)
        gt = read_yolo_boxes(split_dir / "labels" / f"{path.stem}.txt", *image.size)
        out.append((gt, detector(image)))
        if i % 100 == 0:
            print(f"  {split_dir.name}: {i}/{len(images)}")
    return out


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    """Command-line overrides for the detector section of the config. Unset = use the config value."""
    g = parser.add_argument_group("inference overrides (default: config detector section)")
    g.add_argument("--no-sahi", action="store_true", help="one full-image pass instead of SAHI tiling")
    g.add_argument("--conf-floor", type=float, default=None, help="SAHI only honours a merge setting at >= 0.1")
    g.add_argument("--postprocess", default=None, choices=["NMM", "GREEDYNMM", "NMS", "LSNMS"])
    g.add_argument("--match-threshold", type=float, default=None)
    g.add_argument("--match-metric", default=None, choices=["IOS", "IOU"])
    g.add_argument("--tile-size", type=int, default=None)
    g.add_argument("--tile-overlap", type=float, default=None)
    g.add_argument("--objective", default="mae", choices=["mae", "f1"],
                   help="what the val threshold optimizes: count MAE (default) or box F1")


def inference_settings(det_cfg: dict, args: argparse.Namespace) -> dict:
    s = {
        "sahi": not args.no_sahi,
        "imgsz": det_cfg["imgsz"],
        "conf_floor": det_cfg["conf_floor"],
        "postprocess": det_cfg.get("postprocess_type", "NMM"),
        "match_threshold": det_cfg.get("postprocess_match_threshold", 0.5),
        "match_metric": det_cfg.get("postprocess_match_metric", "IOS"),
        "tile_size": det_cfg["tile_size"],
        "tile_overlap": det_cfg["tile_overlap"],
    }
    for key in ("conf_floor", "postprocess", "match_threshold", "match_metric", "tile_size", "tile_overlap"):
        value = getattr(args, key, None)
        if value is not None:
            s[key] = value
    return s


def make_detector(weights: str, settings: dict, device: str) -> Any:
    from grapevision.detect import FullImageDetector, SahiDetector

    if not settings["sahi"]:
        return FullImageDetector(weights, settings["imgsz"], settings["conf_floor"], device)
    return SahiDetector(
        weights, settings["tile_size"], settings["tile_overlap"], settings["conf_floor"], device,
        settings["postprocess"], settings["match_threshold"], settings["match_metric"],
    )


def pick_threshold(val: Scored, objective: str = "mae") -> float:
    """Threshold chosen on val only: lowest count MAE, or highest box F1. Ties go to the higher threshold."""
    if objective == "mae":
        return tune_threshold([len(g) for g, _ in val], [[d.score for d in dets] for _, dets in val])[0]
    best = max(
        THRESHOLD_GRID,
        key=lambda t: (detection_metrics((g, [d.box for d in dets if d.score >= t]) for g, dets in val)["f1"], t),
    )
    return float(best)


def score(images: Scored, threshold: float) -> dict:
    """Count error (with bootstrap CI on per-image absolute error) and box P/R/F1 at a fixed threshold."""
    kept = [(g, [d for d in dets if d.score >= threshold]) for g, dets in images]
    true_counts = [len(g) for g, _ in kept]
    pred_counts = [len(dets) for _, dets in kept]
    lo, hi = bootstrap_ci([abs(p - t) for p, t in zip(pred_counts, true_counts, strict=True)])
    total_true = sum(true_counts)
    abs_err = sum(abs(p - t) for p, t in zip(pred_counts, true_counts, strict=True))
    return {
        "threshold": threshold,
        "count": count_metrics(true_counts, pred_counts),
        "mae_ci95": [lo, hi],
        # 1 - |total predicted - total true| / total true: over- and under-counts in different images cancel
        "count_accuracy_total": 1 - abs(sum(pred_counts) - total_true) / total_true if total_true else None,
        # 1 - sum of per-image |error| / total true: no cancelling, the stricter of the two
        "count_accuracy_per_image": 1 - abs_err / total_true if total_true else None,
        "boxes": detection_metrics((g, [d.box for d in dets]) for g, dets in kept),
    }
