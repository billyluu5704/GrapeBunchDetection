r"""Draws the presentation graphs from the saved evaluation results.

Usage (from grapevision/):

    .venv/bin/python scripts/plot_results.py
    .venv/bin/python scripts/plot_results.py \
        --cv-report cv_online_v2_check.json

Needs no GPU: it only reads outputs/eval/, outputs/cross_validation/ and the
fold training logs in runs/. Writes these PNGs to outputs/figures/:

    1_domain_gap.png          box F1 of each training stage, single split
    2_cv_progress.png         count accuracy and F1 of the three CV runs
    3_per_fold.png            count accuracy and F1 of each fold
    4_confusion_cv.png        pooled TP, FP and FN over all 22 images
    5_count_scatter.png       predicted vs true bunches per image
    6_training_curves.png     val mAP50 per epoch, one line per fold
    7_yield_row5.png          bunches harvested vs seen, and yield by section

5_count_scatter.png needs per-image counts, which only reports written by
the current cross_validate.py contain; without them it is skipped.
7_yield_row5.png needs outputs/yield/row5.json from estimate_yield.py.

"Count accuracy" is 1 - (sum of per-image |predicted - true|) / (sum of
true), so an image's overcount cannot cancel another's undercount.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grapevision.config import load_config, resolve_path

# Validated categorical palette (light mode), in its fixed slot order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
TARGET = 0.85  # the project's count-accuracy goal

# (eval report, label) for the single-split story, in training order.
STAGES = [
    ("zenodo_test_sahi", "Web photos (Zenodo test set)"),
    ("farm_zenodo_only_sahi", "Farm photos, no farm training"),
    ("farm_ft_sahi", "Farm photos, fine-tuned on farm"),
    ("farm_ft_online_sahi", "Farm photos, + online vineyard stage"),
]
# (cross-validation report, label), in the order the runs were made.
CV_RUNS = [
    ("cv_base", "Zenodo → farm"),
    ("cv_online", "+ online vineyard stage"),
    ("cv_online_v2", "+ 62 missed bunches labelled"),
]


def style() -> None:
    """Sets quiet, slide-friendly matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "font.size": 11,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def load_json(path: Path) -> dict[str, Any]:
    """Reads a JSON report.

    Args:
        path: The .json file.

    Returns:
        The parsed report.
    """
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    """Saves a figure to out_dir and closes it.

    Args:
        fig: The figure.
        out_dir: The figures folder.
        name: The file name.
    """
    fig.savefig(out_dir / name)
    plt.close(fig)
    print(f"  {out_dir / name}")


def domain_gap(eval_dir: Path, out_dir: Path) -> None:
    """Plots box F1 for each training stage on the single split.

    Args:
        eval_dir: outputs/eval/.
        out_dir: The figures folder.
    """
    labels = [label for _, label in STAGES]
    f1 = [
        load_json(eval_dir / f"{key}.json")["boxes"]["f1"] for key, _ in STAGES
    ]
    colors = [MUTED, ORANGE, BLUE, BLUE]
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, f1, height=0.5, color=colors)
    for yi, v in zip(y, f1, strict=True):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Box F1 (IoU ≥ 0.5)")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "A web-trained model finds almost nothing on farm photos;\n"
        "fine-tuning on our farm photos recovers most of the gap"
    )
    fig.text(
        0.0,
        -0.04,
        "Farm rows: 5 held-out test images, 219 bunches. Grey bar: a "
        "different test set (2,035 web images).",
        color=TEXT_2,
        fontsize=9,
    )
    save(fig, out_dir, "1_domain_gap.png")


def cv_progress(cv_dir: Path, final: dict[str, Any], out_dir: Path) -> None:
    """Plots pooled count accuracy and F1 of the three CV runs.

    Args:
        cv_dir: outputs/cross_validation/.
        final: The report used for the last run (may be a re-score).
        out_dir: The figures folder.
    """
    reports = [load_json(cv_dir / f"{key}.json") for key, _ in CV_RUNS[:-1]]
    reports.append(final)
    acc = [r["pooled_test"]["count_accuracy_per_image"] for r in reports]
    f1 = [r["pooled_test"]["boxes"]["f1"] for r in reports]
    x = np.arange(len(reports))
    w = 0.28
    fig, ax = plt.subplots(figsize=(9, 4.5))
    # The goal line runs behind the bars so it never crosses a value label.
    ax.bar(
        x - w / 2 - 0.01, acc, w, color=BLUE, label="Count accuracy", zorder=3
    )
    ax.bar(x + w / 2 + 0.01, f1, w, color=ORANGE, label="Box F1", zorder=3)
    for xi, a, f in zip(x, acc, f1, strict=True):
        for cx, v, label in (
            (xi - w / 2, a, f"{a:.1%}"),
            (xi + w / 2, f, f"{f:.2f}"),
        ):
            ax.text(
                cx,
                v - 0.045,
                label,
                ha="center",
                color="white",
                fontweight="bold",
                zorder=4,
            )
    ax.axhline(TARGET, color=TEXT, linewidth=1, zorder=2)
    ax.text(
        0.01,
        TARGET + 0.015,
        f"{TARGET:.0%} goal",
        color=TEXT,
        fontsize=9,
        transform=ax.get_yaxis_transform(),
    )
    ax.set_xticks(x, [label for _, label in CV_RUNS])
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2)
    ax.set_title(
        "Each step raised counting accuracy\n"
        "4-fold cross-validation over all 22 farm images"
    )
    fig.text(
        0.0,
        -0.04,
        "Count accuracy = 1 \u2212 Σ|predicted \u2212 true| / Σ true, "
        "over all 22 images. Each image is scored by a model that never "
        "trained on it.",
        color=TEXT_2,
        fontsize=9,
    )
    save(fig, out_dir, "2_cv_progress.png")


def per_fold(report: dict[str, Any], out_dir: Path) -> None:
    """Plots count accuracy and F1 for each fold of one CV run.

    Args:
        report: A cross_validate.py report.
        out_dir: The figures folder.
    """
    folds = report["per_fold"]
    x = np.arange(len(folds))
    acc = [f["count_accuracy_per_image"] for f in folds]
    f1 = [f["boxes"]["f1"] for f in folds]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(x, acc, "o", ms=9, color=BLUE, mec="white", mew=2)
    ax.plot(x, f1, "o", ms=9, color=ORANGE, mec="white", mew=2)
    pooled = report["pooled_test"]
    ax.axhline(pooled["count_accuracy_per_image"], color=BLUE, lw=1)
    ax.axhline(pooled["boxes"]["f1"], color=ORANGE, lw=1)
    ax.text(
        len(x) - 0.6,
        pooled["count_accuracy_per_image"] + 0.012,
        f"count accuracy, all images {pooled['count_accuracy_per_image']:.1%}",
        ha="right",
        color=TEXT_2,
        fontsize=9,
    )
    ax.text(
        -0.4,
        pooled["boxes"]["f1"] - 0.03,
        f"box F1, all images {pooled['boxes']['f1']:.2f}",
        ha="left",
        color=TEXT_2,
        fontsize=9,
    )
    ticks = [
        f"Fold {f['fold'] + 1}\n{f['count']['n']} images, "
        f"{int(f['count']['total_true'])} bunches"
        for f in folds
    ]
    ax.set_xticks(x, ticks, fontsize=9)
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="x", visible=False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, ms=8)
        for c in (BLUE, ORANGE)
    ]
    ax.legend(handles, ["Count accuracy", "Box F1"], loc="lower right")
    ax.set_title(
        f"Count accuracy ranges {min(acc):.0%}\u2013{max(acc):.0%} "
        "across the four folds"
    )
    save(fig, out_dir, "3_per_fold.png")


def confusion(report: dict[str, Any], out_dir: Path) -> None:
    """Plots the pooled detection confusion matrix of one CV run.

    Args:
        report: A cross_validate.py report.
        out_dir: The figures folder.
    """
    b = report["pooled_test"]["boxes"]
    cells = np.array([[b["tp"], b["fn"]], [b["fp"], 0]], dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cells, cmap="Blues", vmin=0, vmax=cells.max() * 1.15)
    names = [["Found (TP)", "Missed (FN)"], ["False alarm (FP)", ""]]
    for i in range(2):
        for j in range(2):
            if (i, j) == (1, 1):
                ax.text(j, i, "n/a", ha="center", va="center", color=TEXT_2)
                continue
            v = int(cells[i, j])
            ink = "white" if v > 0.5 * cells.max() else TEXT
            ax.text(j, i - 0.08, str(v), ha="center", fontsize=20, color=ink)
            ax.text(j, i + 0.2, names[i][j], ha="center", color=ink)
    ax.set_xticks([0, 1], ["Bunch", "Background"])
    ax.set_yticks([0, 1], ["Bunch", "Background"])
    ax.set_xlabel("Model says")
    ax.set_ylabel("Labelled as")
    ax.grid(False)
    ax.set_title(
        f"Precision {b['precision']:.2f}   Recall {b['recall']:.2f}   "
        f"F1 {b['f1']:.2f}",
        fontsize=11,
    )
    fig.suptitle(
        "Bunch detection over all 22 farm images",
        x=0.02,
        ha="left",
        fontweight="bold",
        color=TEXT,
    )
    save(fig, out_dir, "4_confusion_cv.png")


def count_scatter(report: dict[str, Any], out_dir: Path) -> None:
    """Plots predicted against true bunch count, one dot per image.

    Args:
        report: A cross_validate.py report with per-image counts.
        out_dir: The figures folder.
    """
    rows = [r for f in report["per_fold"] for r in f.get("per_image", [])]
    if not rows:
        print(
            "  skipped 5_count_scatter.png: the report has no per-image "
            "counts (re-score it with the current cross_validate.py)"
        )
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    top = max(max(r["true"], r["pred"]) for r in rows) * 1.1
    ax.plot([0, top], [0, top], color=MUTED, lw=1)
    ax.text(
        top * 0.66,
        top * 0.69,
        "perfect count",
        rotation=45,
        rotation_mode="anchor",
        color=TEXT_2,
    )
    for row_name, color in (("row5", BLUE), ("row7", ORANGE)):
        pts = [r for r in rows if r["image"].startswith(row_name)]
        ax.plot(
            [r["true"] for r in pts],
            [r["pred"] for r in pts],
            "o",
            ms=9,
            color=color,
            mec="white",
            mew=2,
            label=f"Row {row_name[3:]}",
        )
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xlabel("True bunches in the photo (hand-labelled)")
    ax.set_ylabel("Bunches counted by the model")
    ax.legend(loc="upper left")
    pooled = report["pooled_test"]
    ax.set_title(
        f"Counts per photo: {pooled['count_accuracy_per_image']:.1%} "
        f"count accuracy\nMAE {pooled['count']['mae']:.2f} bunches per photo",
    )
    save(fig, out_dir, "5_count_scatter.png")


def training_curves(report: dict[str, Any], out_dir: Path) -> None:
    """Plots val mAP50 per epoch for each fold of one CV run.

    Args:
        report: A cross_validate.py report.
        out_dir: The figures folder.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for f, color in zip(
        report["per_fold"], (BLUE, ORANGE, AQUA, YELLOW), strict=False
    ):
        results = Path(f["weights"]).parent.parent / "results.csv"
        if not results.exists():
            print(f"  skipped fold {f['fold'] + 1} curve: no {results}")
            continue
        with open(results, newline="") as fh:
            rows = list(csv.DictReader(fh))
        epochs = [int(r["epoch"]) for r in rows]
        map50 = [float(r["metrics/mAP50(B)"]) for r in rows]
        ax.plot(epochs, map50, lw=2, color=color, label=f"Fold {f['fold'] + 1}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP50 on the fold's validation images")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", ncol=4)
    ax.set_title("Training converges in every fold")
    fig.text(
        0.0,
        -0.04,
        "Training stops early when validation mAP has not improved for "
        "40 epochs.",
        color=TEXT_2,
        fontsize=9,
    )
    save(fig, out_dir, "6_training_curves.png")


def yield_row(path: Path, out_dir: Path) -> None:
    """Plots the yield calibration of one harvested row.

    Args:
        path: The estimate_yield.py result for the row.
        out_dir: The figures folder.
    """
    if not path.exists():
        print(f"  skipped 7_yield_row5.png: no {path} (run estimate_yield.py)")
        return
    y = load_json(path)
    b = y["bunches"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    labels = [
        "Detected by the model",
        "Hand-labelled in the photos",
        "Harvested (full bunches)",
    ]
    values = [
        b["detected_in_photos"],
        b["hand_labelled_in_photos"],
        b["harvested"],
    ]
    ys = np.arange(3)
    left.barh(ys, values, height=0.5, color=[BLUE, MUTED, ORANGE])
    for yi, v in zip(ys, values, strict=True):
        left.text(v + 8, yi, str(v), va="center", color=TEXT)
    left.set_yticks(ys, labels)
    left.set_xlim(0, max(values) * 1.15)
    left.set_xlabel("Bunches")
    left.grid(axis="y", visible=False)
    left.set_title(f"Row {y['row']}: bunches seen vs harvested")

    sections = y["per_section"]
    names = list(sections)
    lb = [sections[n]["estimated_lb"] for n in names]
    xs = np.arange(len(names))
    right.bar(xs, lb, width=0.5, color=BLUE)
    for xi, v in zip(xs, lb, strict=True):
        right.text(xi, v + 0.4, f"{v:.1f}", ha="center", color=TEXT)
    right.set_xticks(xs, [n.replace("Section", "Section ") for n in names])
    right.set_ylabel("Estimated yield (lb)")
    right.grid(axis="x", visible=False)
    right.set_title(
        f"Estimated yield by section (total {y['net_lb']:.1f} lb)\n"
        "Row total equals the harvest by construction;\n"
        "split in proportion to detections",
        fontsize=11,
    )

    f = y["factor"]
    fig.text(
        0.0,
        -0.06,
        f"Yield = bunches detected \u00d7 {f['lb_per_detected_bunch']:.3f} lb "
        f"({f['kg_per_detected_bunch'] * 1000:.0f} g). Fitted on row "
        f"{y['row']}: {y['net_lb']:.1f} lb / {b['detected_in_photos']} "
        f"detected. A harvested bunch weighs {y['bunch_weight_g']:.0f} g "
        f"(about {y['berries_per_bunch']:.0f} berries of "
        f"{y['berry_weight_g']:.3f} g).",
        color=TEXT_2,
        fontsize=9,
    )
    fig.tight_layout()
    save(fig, out_dir, f"7_yield_row{y['row']}.png")


def main() -> None:
    """Draws every graph into outputs/figures/."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cv-report",
        default="cv_online_v2.json",
        help="final CV report in outputs/cross_validation/ "
        "(default cv_online_v2.json)",
    )
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    out_root = resolve_path(load_config(args.config)["paths"]["output_dir"])
    cv_dir = out_root / "cross_validation"
    out_dir = out_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    final = load_json(cv_dir / args.cv_report)

    style()
    print(f"figures from {args.cv_report} ->")
    domain_gap(out_root / "eval", out_dir)
    cv_progress(cv_dir, final, out_dir)
    per_fold(final, out_dir)
    confusion(final, out_dir)
    count_scatter(final, out_dir)
    training_curves(final, out_dir)
    yield_row(out_root / "yield" / "row5.json", out_dir)


if __name__ == "__main__":
    main()
