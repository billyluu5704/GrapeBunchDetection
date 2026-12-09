"""Stage 2: near-row versus background-row decision."""

from grapevision.rowfilter.filter import (
    DepthRowFilter,
    KeepAllRowFilter,
    box_depth,
    netting_score,
    otsu_split,
    split_near_far,
)

__all__ = [
    "DepthRowFilter",
    "KeepAllRowFilter",
    "box_depth",
    "netting_score",
    "otsu_split",
    "split_near_far",
]
