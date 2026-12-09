r"""Ranks several inference settings on the val split only.

The settings vary the SAHI merge, the tiling, and full-image inference.

Usage:

    python scripts/sweep_inference.py \
        --weights runs/farm_ft_online/weights/best.pt \
        --dataset-dir datasets/west_zone2_near/detector \
        --config configs/farm_finetune.yaml --device auto

For each setting: one inference pass over val, a threshold tuned on val by
--objective, then the val count error and box F1 at that threshold. Test is
never touched: run eval_counts.py once with the winner's flags (printed at
the end). With about 6 val images, differences of a point or two are noise;
prefer settings that win clearly, and confirm with cross_validate.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from grapevision.config import load_config, resolve_path
from grapevision.eval.heldout import (
    infer_split,
    make_detector,
    pick_threshold,
    score,
)
from grapevision.gpu import use_best_gpu

# (name, overrides of the config's detector settings). "current" reproduces
# what every evaluation so far has used.
GRID: list[tuple[str, dict[str, Any]]] = [
    (
        "current (floor 0.05 -> SAHI forces NMS/IOU)",
        {"conf_floor": 0.05, "postprocess": "NMS", "match_metric": "IOU"},
    ),
    ("full image, no tiles", {"sahi": False, "conf_floor": 0.05}),
    ("NMM IOS 0.5", {}),
    ("NMM IOS 0.3", {"match_threshold": 0.3}),
    ("NMM IOS 0.7", {"match_threshold": 0.7}),
    ("GREEDYNMM IOS 0.5", {"postprocess": "GREEDYNMM"}),
    ("NMS IOS 0.5", {"postprocess": "NMS"}),
    ("NMM IOS 0.5, overlap 0.4", {"tile_overlap": 0.4}),
    ("NMM IOS 0.5, tile 1024", {"tile_size": 1024}),
]
# Applied before each row's overrides: the merge-friendly defaults (floor 0.1
# so SAHI keeps the merge setting).
BASE: dict[str, Any] = {
    "sahi": True,
    "conf_floor": 0.1,
    "postprocess": "NMM",
    "match_threshold": 0.5,
    "match_metric": "IOS",
}


def flags_for(s: dict[str, Any]) -> str:
    """Returns the eval_counts.py flags that reproduce a setting.

    Args:
        s: Detector settings, as built in main().

    Returns:
        The command-line flags, space separated.
    """
    if not s["sahi"]:
        return f"--no-sahi --conf-floor {s['conf_floor']}"
    return (
        f"--conf-floor {s['conf_floor']} "
        f"--postprocess {s['postprocess']} "
        f"--match-threshold {s['match_threshold']} "
        f"--match-metric {s['match_metric']} "
        f"--tile-size {s['tile_size']} "
        f"--tile-overlap {s['tile_overlap']}"
    )


def main() -> None:
    """Runs the sweep, prints the ranking and saves it as JSON."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--val-split", default="val")
    parser.add_argument(
        "--objective",
        default="f1",
        choices=["mae", "f1"],
        help="threshold + ranking criterion",
    )
    parser.add_argument(
        "--device",
        default=None,
        help='"auto" = least-loaded GPU (default: detector.device)',
    )
    parser.add_argument(
        "--out",
        default=None,
        help="results file in outputs/sweeps/ (default sweep_<run>.json)",
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    det = cfg["detector"]
    device = (
        "cuda:" + use_best_gpu()
        if args.device == "auto"
        else args.device or det["device"]
    )

    rows = []
    for name, overrides in GRID:
        settings = {
            "imgsz": det["imgsz"],
            "tile_size": det["tile_size"],
            "tile_overlap": det["tile_overlap"],
            **BASE,
            **overrides,
        }
        print(f"\n== {name}")
        val = infer_split(
            make_detector(args.weights, settings, device),
            Path(args.dataset_dir) / args.val_split,
        )
        threshold = pick_threshold(val, args.objective)
        result = score(val, threshold)
        rows.append(
            {
                "name": name,
                "settings": settings,
                "flags": flags_for(settings),
                **result,
            }
        )

    if args.objective == "f1":
        rows.sort(key=lambda r: -r["boxes"]["f1"])
    else:
        rows.sort(key=lambda r: r["count"]["mae"])
    print(
        f"\nVAL ranking by {args.objective} "
        "(threshold tuned on val for each row)"
    )
    print(
        f"{'setting':46s} {'thr':>5s} {'MAE':>5s} {'P':>6s} {'R':>6s} "
        f"{'F1':>6s} {'FP':>4s} {'FN':>4s}"
    )
    for r in rows:
        b = r["boxes"]
        print(
            f"{r['name']:46s} {r['threshold']:5.2f} "
            f"{r['count']['mae']:5.1f} {b['precision']:6.3f} "
            f"{b['recall']:6.3f} {b['f1']:6.3f} {b['fp']:4d} {b['fn']:4d}"
        )

    name = args.out or f"sweep_{Path(args.weights).parent.parent.name}.json"
    out = resolve_path(cfg["paths"]["output_dir"]) / "sweeps" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "weights": args.weights,
                "objective": args.objective,
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"\nresults -> {out}")
    print("check the winner on test once with:")
    run = Path(args.weights).parent.parent.name
    print(
        f"  .venv/bin/python scripts/eval_counts.py --weights {args.weights} "
        f"--dataset-dir {args.dataset_dir} "
        f"--config {args.config or '<config>'} --device auto "
        f"--objective {args.objective} {rows[0]['flags']} "
        f"--out eval_best_{run}.json"
    )


if __name__ == "__main__":
    main()
