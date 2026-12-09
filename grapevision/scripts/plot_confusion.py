"""Plots detection confusion matrices for the single-split farm evaluations.

The matrices show TP, FN and FP at IoU >= 0.5. Detection has no true
negatives, so that cell is marked n/a.

Usage (from grapevision/):

    .venv/bin/python scripts/plot_confusion.py

Reads outputs/eval/<run>.json (written by eval_counts.py) and writes
outputs/figures/confusion_matrix_farm.png.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grapevision.config import load_config, resolve_path

RUNS = [
    ("farm_zenodo_only_full", "Zenodo only, full image"),
    ("farm_zenodo_only_sahi", "Zenodo only, SAHI"),
    ("farm_ft_full", "Farm fine-tuned, full image"),
    ("farm_ft_sahi", "Farm fine-tuned, SAHI"),
]


def main() -> None:
    """Draws one matrix per run and saves the figure."""
    out_dir = resolve_path(load_config()["paths"]["output_dir"])
    fig, axes = plt.subplots(1, len(RUNS), figsize=(4 * len(RUNS), 4.2))
    for ax, (key, title) in zip(axes, RUNS, strict=True):
        report = json.loads((out_dir / "eval" / f"{key}.json").read_text())
        b = report["boxes"]
        cells = np.array([[b["tp"], b["fn"]], [b["fp"], 0]])
        vmax = max(b["tp"], b["fn"], b["fp"], 1)
        ax.imshow(cells, cmap="Blues", vmax=vmax)
        for i in range(2):
            for j in range(2):
                if (i, j) == (1, 1):
                    ax.text(
                        j,
                        i,
                        "TN\n(n/a)",
                        ha="center",
                        va="center",
                        color="gray",
                    )
                else:
                    v = int(cells[i, j])
                    ax.text(
                        j,
                        i,
                        str(v),
                        ha="center",
                        va="center",
                        fontsize=16,
                        color="white" if v > 0.55 * vmax else "black",
                    )
        ax.set_xticks([0, 1], ["Bunch", "Background"])
        ax.set_yticks([0, 1], ["Bunch", "Background"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(
            f"{title} (thr {report['threshold']})\n"
            f"P={b['precision']:.3f} R={b['recall']:.3f} F1={b['f1']:.3f}"
        )
    fig.suptitle(
        "Farm test set (5 images, 219 bunches): "
        "detection confusion matrices (IoU >= 0.5)"
    )
    plt.tight_layout()
    out = out_dir / "figures" / "confusion_matrix_farm.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
