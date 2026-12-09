r"""Lists confident detections that overlap no labelled box.

A person then checks these candidates in CVAT for missed bunches.

Usage:

    python scripts/label_review.py \
        --cv-report outputs/cross_validation/cv_online.json \
        --coco datasets/west_zone2_coco_stripped.json \
        --config configs/farm_finetune.yaml --device auto

Uses the cross-validation fold models from --cv-report: every image is scored
by the fold model that never trained on it, so a model cannot have learned to
ignore an unlabelled bunch in that very image. A detection is a candidate
when it scores >= max(fold threshold, --min-score) and overlaps every CVAT
box (any row, any quality) by IoU < --max-iou.

Writes to outputs/label_review/:

    candidates.csv      image (CVAT file_name), id, x1, y1, x2, y2
                        (pixels, CVAT grid), score
    <image>.jpg         the photo with numbered yellow candidate boxes
                        (labelled boxes drawn thin grey)
    <image>__crops.jpg  a zoomed crop of each candidate, same numbers

In CVAT, add each near-row bunch you missed and ignore far-row bunches,
leaves and netting. Then re-export and rerun cross-validation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from grapevision.config import load_config, resolve_path
from grapevision.data import label_stem, load_coco
from grapevision.eval.heldout import make_detector, split_images
from grapevision.gpu import use_best_gpu
from grapevision.io import load_image
from grapevision.types import Box

CROP = 160  # side of each zoomed crop in the contact sheet, px


def contact_sheet(
    image: Image.Image, boxes: list[Box], per_row: int = 6
) -> Image.Image:
    """Builds a grid of numbered, zoomed crops, one per box.

    Args:
        image: The full photo.
        boxes: Candidate boxes in pixel coordinates; numbered from 1.
        per_row: Crops per row of the sheet.

    Returns:
        The contact sheet image.
    """
    tiles = []
    for n, b in enumerate(boxes, 1):
        side = max(b.width, b.height) * 2.5  # some context around the bunch
        cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
        tile = image.crop(
            (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
        ).resize((CROP, CROP))
        pen = ImageDraw.Draw(tile)
        scale = CROP / side
        pen.rectangle(
            [
                (b.x1 - cx) * scale + CROP / 2,
                (b.y1 - cy) * scale + CROP / 2,
                (b.x2 - cx) * scale + CROP / 2,
                (b.y2 - cy) * scale + CROP / 2,
            ],
            outline="yellow",
            width=2,
        )
        pen.rectangle([0, 0, 26, 16], fill="black")
        pen.text((3, 2), str(n), fill="yellow")
        tiles.append(tile)
    rows = (len(tiles) + per_row - 1) // per_row
    sheet = Image.new(
        "RGB", (CROP * min(per_row, len(tiles)), CROP * rows), "white"
    )
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % per_row) * CROP, (i // per_row) * CROP))
    return sheet


def main() -> None:
    """Writes the candidate list, marked photos and crop sheets."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cv-report", required=True, help="cross_validate.py report (.json)"
    )
    parser.add_argument(
        "--coco",
        required=True,
        help="CVAT export with file_names relative to the capture root",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.5,
        help="ignore weaker detections (default 0.5)",
    )
    parser.add_argument(
        "--max-iou",
        type=float,
        default=0.1,
        help="max overlap with any labelled box (default 0.1)",
    )
    parser.add_argument(
        "--out", default="label_review", help="folder in the output dir"
    )
    parser.add_argument(
        "--device",
        default=None,
        help='"auto" = least-loaded GPU (default: config)',
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = (
        "cuda:" + use_best_gpu()
        if args.device == "auto"
        else args.device or cfg["detector"]["device"]
    )

    report = json.loads(Path(args.cv_report).read_text())
    cvat = {label_stem(lab.file_name): lab for lab in load_coco(args.coco)}
    fold_root = resolve_path("datasets") / "cv" / report["name"]
    out = resolve_path(cfg["paths"]["output_dir"]) / args.out
    out.mkdir(parents=True, exist_ok=True)

    rows, n_images = [], 0
    for fold in report["per_fold"]:
        threshold = max(fold["threshold"], args.min_score)
        detector = make_detector(fold["weights"], report["settings"], device)
        for path in split_images(fold_root / f"fold{fold['fold']}" / "test"):
            n_images += 1
            image = load_image(path)
            labels = cvat[path.stem]
            labelled = [b.box for b in labels.bunches]
            cands = [
                d
                for d in detector(image)
                if d.score >= threshold
                and all(d.box.iou(g) < args.max_iou for g in labelled)
            ]
            cands.sort(key=lambda d: -d.score)
            print(
                f"fold {fold['fold']} {labels.file_name}: "
                f"{len(cands)} candidates"
            )
            if not cands:
                continue
            canvas = image.copy()
            pen = ImageDraw.Draw(canvas)
            for g in labelled:
                pen.rectangle(
                    [g.x1, g.y1, g.x2, g.y2], outline=(150, 150, 150), width=1
                )
            for n, d in enumerate(cands, 1):
                b = d.box
                pen.rectangle(
                    [b.x1, b.y1, b.x2, b.y2], outline="yellow", width=3
                )
                pen.rectangle([b.x1, b.y1 - 14, b.x1 + 22, b.y1], fill="black")
                pen.text((b.x1 + 3, b.y1 - 13), str(n), fill="yellow")
                box = [round(b.x1), round(b.y1), round(b.x2), round(b.y2)]
                rows.append([labels.file_name, n, *box, round(d.score, 3)])
            canvas.save(out / f"{path.stem}.jpg", quality=92)
            contact_sheet(image, [d.box for d in cands]).save(
                out / f"{path.stem}__crops.jpg", quality=92
            )

    with open(out / "candidates.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "id", "x1", "y1", "x2", "y2", "score"])
        writer.writerows(rows)
    print(f"\n{len(rows)} candidates in {n_images} images -> {out}")


if __name__ == "__main__":
    main()
