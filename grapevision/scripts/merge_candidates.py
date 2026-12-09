r"""Adds hand-checked label_review.py candidates to the annotations.

Accepted candidates are added as near-row bunches.

Usage:

    python scripts/merge_candidates.py \
        --coco datasets/west_zone2_coco_stripped.json \
        --candidates outputs/label_review/candidates.csv \
        --reject outputs/label_review/reject.txt \
        --out datasets/west_zone2_coco_reviewed.json

The reject file lists the candidates that are NOT near-row bunches (far-row
bunch, leaf, shadow, piece of a bunch that is already boxed), one image per
line, with the numbers shown in label_review's images and crop sheets:

    # comments and blank lines are ignored
    row5/Section2/sequence1.jpg: 3, 7
    row7/Section3/sequence2.jpg: all

Every candidate not listed is added as a `bunch` box with row=near, no
quality, and source=review. An empty reject file accepts all candidates. The
input COCO file is never modified. Unknown image names or numbers are an
error, so a typo cannot silently accept a candidate.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_rejects(path: Path, known: dict[str, set[int]]) -> dict[str, set[int]]:
    """Parses the reject file.

    Args:
        path: The reject file.
        known: Candidate numbers per image, from candidates.csv.

    Returns:
        The rejected candidate numbers per image.

    Raises:
        SystemExit: If a line is malformed or names an unknown image or
            candidate number.
    """
    rejects: dict[str, set[int]] = defaultdict(set)
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise SystemExit(
                f"{path}:{lineno}: expected '<image>: <numbers>', got {raw!r}"
            )
        image, nums = (s.strip() for s in line.split(":", 1))
        if image not in known:
            raise SystemExit(
                f"{path}:{lineno}: {image!r} has no candidates "
                "(check the name in candidates.csv)"
            )
        if nums.lower() == "all":
            rejects[image] |= known[image]
            continue
        for tok in nums.replace(",", " ").split():
            if not tok.isdigit() or int(tok) not in known[image]:
                raise SystemExit(
                    f"{path}:{lineno}: {image} has no candidate {tok!r} "
                    f"(has {sorted(known[image])})"
                )
            rejects[image].add(int(tok))
    return rejects


def main() -> None:
    """Writes the new COCO file and prints a per-image summary."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--coco",
        required=True,
        help="CVAT COCO export (file_names relative to the capture root)",
    )
    parser.add_argument(
        "--candidates",
        required=True,
        help="candidates.csv from label_review.py",
    )
    parser.add_argument(
        "--reject",
        required=True,
        help="text file of rejected candidates (may be empty)",
    )
    parser.add_argument("--out", required=True, help="new COCO file to write")
    args = parser.parse_args()
    if Path(args.out).resolve() == Path(args.coco).resolve():
        raise SystemExit(
            "--out must differ from --coco; "
            "the original annotations are kept unchanged"
        )

    coco = json.loads(Path(args.coco).read_text())
    image_ids = {im["file_name"]: im["id"] for im in coco["images"]}
    categories = coco.get("categories") or []
    if len(categories) != 1:
        names = [c["name"] for c in categories]
        raise SystemExit(f"expected one label (bunch), found {names}")
    category_id = categories[0]["id"]

    with open(args.candidates, newline="") as f:
        cands = list(csv.DictReader(f))
    known: dict[str, set[int]] = defaultdict(set)
    for c in cands:
        if c["image"] not in image_ids:
            raise SystemExit(
                f"candidate image {c['image']!r} is not in {args.coco}"
            )
        known[c["image"]].add(int(c["id"]))
    rejects = read_rejects(Path(args.reject), known)

    next_id = max((a["id"] for a in coco.get("annotations", [])), default=0) + 1
    added: dict[str, int] = defaultdict(int)
    for c in cands:
        image, n = c["image"], int(c["id"])
        if n in rejects.get(image, set()):
            continue
        x1, y1, x2, y2 = (float(c[k]) for k in ("x1", "y1", "x2", "y2"))
        coco["annotations"].append(
            {
                "id": next_id,
                "image_id": image_ids[image],
                "category_id": category_id,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
                "segmentation": [],
                "attributes": {
                    "row": "near",
                    "occluded": False,
                    "rotation": 0.0,
                    "source": "review",
                },
            }
        )
        next_id += 1
        added[image] += 1

    Path(args.out).write_text(json.dumps(coco))
    n_rej = sum(len(v) for v in rejects.values())
    for image in sorted(known):
        print(
            f"  {image:32s} candidates {len(known[image]):2d}  "
            f"added {added[image]:2d}  "
            f"rejected {len(rejects.get(image, ())):2d}"
        )
    print(
        f"added {sum(added.values())} of {len(cands)} candidates "
        f"({n_rej} rejected) -> {args.out}"
    )


if __name__ == "__main__":
    main()
