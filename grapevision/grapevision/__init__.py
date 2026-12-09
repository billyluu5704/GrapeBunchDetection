"""Grape bunch detection and yield counting.

The pipeline runs in stages, one subpackage each:

    data       Catalog of field captures, leakage-free splits, and
               annotation import/export.
    detect     YOLO training and SAHI tiled inference (stage 1: find every
               bunch).
    rowfilter  Near-row versus background-row decision (stage 2).
    quality    "Large and full" judgement (stage 3).
    count      Runs the stages and aggregates counts per row and section.
    eval       Count and box metrics, threshold tuning on the val split.
    viz        Drawing results.
"""

from grapevision.types import Box, Detection

__all__ = ["Box", "Detection"]
__version__ = "0.1.0"
