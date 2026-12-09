r"""Evaluates a detector's counts on held-out data.

No row filter or quality stage is applied.

Usage:

    python scripts/eval_counts.py --weights runs/detector/weights/best.pt \
        --dataset-dir ../GrapevineBunchDetection

Runs SAHI inference (or, with --no-sahi, one full-image pass) once per image
on the val and test splits and picks the confidence threshold on val (count
MAE by default, or box F1 with --objective f1). It then reports test count
error (with a bootstrap CI), count accuracy and box precision, recall and F1
at that fixed threshold. Ground truth is the YOLO label files. The inference
flags override the config's detector section, so a setting found with
sweep_inference.py can be checked on test without editing the config. Use a
labeled split of your *target* view (farm frames): scores on web-style data
do not predict field accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grapevision.config import load_config, resolve_path
from grapevision.eval.heldout import (
    add_inference_args,
    infer_split,
    inference_settings,
    make_detector,
    pick_threshold,
    score,
)
from grapevision.gpu import use_best_gpu


def main() -> None:
    """Runs the evaluation and writes the JSON report."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap images per split (quick check)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help='e.g. "cuda:1", or "auto" = least-loaded GPU (default: config)',
    )
    parser.add_argument(
        "--out",
        default=None,
        help="report name in outputs/eval/ (default eval_counts_<mode>.json)",
    )
    parser.add_argument("--config", default=None)
    add_inference_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = cfg["detector"]["device"]
    if args.device == "auto":
        device = "cuda:" + use_best_gpu()
    elif args.device:
        device = args.device

    settings = inference_settings(cfg["detector"], args)
    detector = make_detector(args.weights, settings, device)
    root = Path(args.dataset_dir)
    val = infer_split(detector, root / args.val_split, args.limit)
    test = infer_split(detector, root / args.test_split, args.limit)

    threshold = pick_threshold(val, args.objective)
    report = {
        "weights": args.weights,
        "inference": "sahi" if settings["sahi"] else "full_image",
        "settings": settings,
        "objective": args.objective,
        **score(test, threshold),
        "val": score(val, threshold),
    }
    name = (
        args.out or f"eval_counts_{'sahi' if settings['sahi'] else 'full'}.json"
    )
    out = resolve_path(cfg["paths"]["output_dir"]) / "eval" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
