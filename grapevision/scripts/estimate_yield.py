r"""Calibrates the bunch counter against a weighed harvest and estimates yield.

Usage (from grapevision/):

    # Fit the yield factor on row 5 and write outputs/yield/row5.json.
    .venv/bin/python scripts/estimate_yield.py \
        --harvest configs/harvest_row5.yaml \
        --cv-report cv_online_v2_check.json
    # Also estimate another row from its detected bunch count.
    .venv/bin/python scripts/estimate_yield.py \
        --harvest configs/harvest_row5.yaml \
        --cv-report cv_online_v2_check.json --detected 600

The algorithm is yield = bunches detected x pounds per detected bunch. The
factor is fitted on the harvested row: its weighed net yield divided by the
bunches the detector counted in that row's photos. The counts come from
--cv-report (written by cross_validate.py), so each photo is counted by a
model that never trained on it, as a new row would be.

For a new row, count its photos with
`run_pipeline.py --config configs/farm_count.yaml` (farm_final at threshold
0.5, the same tiling as here) and pass the `detected` column of per_row.csv
as --detected. The factor was fitted on fold models whose thresholds ranged
from 0.35 to 0.6, so it belongs to a counter close to, but not identical
to, farm_final at 0.5.

Limitations:

- On the calibration row the estimate equals the harvest by construction.
- The uncertainty band covers detector error only: it simulates new rows
  by resampling the held-out photos of all folds.
- The factor rests on one harvested row. How the photos relate to the
  harvest (bunches hidden in photos, tiny bunches left on the vine) cannot
  be checked and is assumed to be the same on every row.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from grapevision.config import load_config, resolve_path
from grapevision.harvest import (
    G_PER_LB,
    berry_weight_g,
    calibrate,
    relative_error_band,
)

KG_PER_LB = G_PER_LB / 1000


def main() -> None:
    """Fits the yield factor, prints a summary and saves it as JSON."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--harvest", required=True, help="harvest file, e.g. harvest_row5.yaml"
    )
    parser.add_argument(
        "--cv-report",
        required=True,
        help="cross_validate.py report in outputs/cross_validation/ "
        "with per-image counts",
    )
    parser.add_argument(
        "--detected",
        type=int,
        default=None,
        help="also estimate a row with this many detected bunches",
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    harvest = yaml.safe_load(Path(resolve_path(args.harvest)).read_text())
    out_root = resolve_path(load_config(args.config)["paths"]["output_dir"])
    report = json.loads(
        (out_root / "cross_validation" / args.cv_report).read_text()
    )
    photos = [r for f in report["per_fold"] for r in f.get("per_image", [])]
    if not photos:
        raise SystemExit(
            f"{args.cv_report} has no per-image counts; re-score it with "
            "cross_validate.py --skip-train"
        )
    row = [p for p in photos if p["image"].startswith(f"row{harvest['row']}__")]
    if not row:
        raise SystemExit(f"no photos of row {harvest['row']} in the report")

    detected = sum(p["pred"] for p in row)
    labelled = sum(p["true"] for p in row)
    cal = calibrate(
        harvest["gross_lb"],
        harvest["container_lb"],
        harvest["bunches"],
        detected,
    )
    berry_g = berry_weight_g([tuple(c) for c in harvest["berry_cups"]])
    low, high = relative_error_band(
        [(p["true"], p["pred"]) for p in photos],
        photos_per_row=len(row),
        reference_ratio=detected / labelled,
    )

    sections: dict[str, dict[str, float]] = defaultdict(
        lambda: {"photos": 0, "detected": 0}
    )
    for p in row:
        section = p["image"].split("__")[1]
        sections[section]["photos"] += 1
        sections[section]["detected"] += p["pred"]
    for s in sections.values():
        s["estimated_lb"] = round(cal.estimate_lb(s["detected"]), 2)

    result: dict[str, Any] = {
        "harvest_file": args.harvest,
        "cv_report": args.cv_report,
        "row": harvest["row"],
        "photos": len(row),
        "net_lb": round(cal.net_lb, 2),
        "net_kg": round(cal.net_lb * KG_PER_LB, 2),
        "bunches": {
            "harvested": cal.harvested_bunches,
            "hand_labelled_in_photos": labelled,
            "detected_in_photos": detected,
        },
        "bunch_weight_g": round(cal.bunch_weight_g, 1),
        "berry_weight_g": round(berry_g, 3),
        "berries_per_bunch": round(cal.bunch_weight_g / berry_g, 1),
        "factor": {
            "lb_per_detected_bunch": round(cal.lb_per_detection, 4),
            "kg_per_detected_bunch": round(cal.lb_per_detection * KG_PER_LB, 4),
            "harvested_bunches_per_detection": round(
                cal.bunches_per_detection, 3
            ),
        },
        "detector_error_band_95": [round(low, 3), round(high, 3)],
        "per_section": dict(sorted(sections.items())),
    }
    if args.detected is not None:
        est = cal.estimate_lb(args.detected)
        result["new_row"] = {
            "detected": args.detected,
            "estimated_lb": round(est, 1),
            "band_lb": [round(est / (1 + high), 1), round(est / (1 + low), 1)],
        }

    out = out_root / "yield" / f"row{harvest['row']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    b = result["bunches"]
    print(
        f"row {result['row']}: {cal.net_lb:.1f} lb "
        f"({result['net_kg']:.1f} kg) net, {b['harvested']} bunches "
        f"harvested"
    )
    print(
        f"  photos ({len(row)}): {labelled} bunches hand-labelled, "
        f"{detected} detected"
    )
    print(
        f"  bunch {cal.bunch_weight_g:.1f} g = about "
        f"{result['berries_per_bunch']:.0f} berries of {berry_g:.3f} g"
    )
    print(
        f"  factor: {cal.lb_per_detection:.4f} lb "
        f"({cal.lb_per_detection * G_PER_LB:.1f} g) per detected bunch; "
        f"{cal.bunches_per_detection:.2f} harvested bunches per detection"
    )
    print(
        f"  detector error on a new {len(row)}-photo row (95%): "
        f"{low:+.0%} to {high:+.0%}"
    )
    for name, s in result["per_section"].items():
        print(
            f"    {name}: {s['detected']:.0f} detected in "
            f"{s['photos']:.0f} photos -> {s['estimated_lb']:.1f} lb"
        )
    if "new_row" in result:
        n = result["new_row"]
        print(
            f"  new row, {n['detected']} detected: {n['estimated_lb']:.1f} lb "
            f"(detector band {n['band_lb'][0]:.1f}-{n['band_lb'][1]:.1f} lb)"
        )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
