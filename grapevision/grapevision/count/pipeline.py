"""The counting pipeline: detect, row filter, quality, count.

Also totals the counts per row or section.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from grapevision.data.catalog import MediaRecord
from grapevision.io import load_image
from grapevision.quality import AcceptAllQuality, SizeBaselineQuality
from grapevision.rowfilter import DepthRowFilter, KeepAllRowFilter
from grapevision.types import Detection


class Stage(Protocol):
    """A pipeline stage that annotates detections in place."""

    def apply(self, image: Image.Image, detections: list[Detection]) -> None:
        """Sets fields such as `row` or `quality` on each detection."""
        ...


@dataclass
class ImageResult:
    """The pipeline's output for one image.

    Attributes:
        image: Image path.
        detections: Every detection above the pipeline's threshold.
    """

    image: str
    detections: list[Detection]

    @property
    def total(self) -> int:
        """Number of detections."""
        return len(self.detections)

    @property
    def near(self) -> int:
        """Number of near-row detections."""
        return sum(d.near for d in self.detections)

    @property
    def countable(self) -> int:
        """Number of detections that count toward yield."""
        return sum(d.countable for d in self.detections)


class CountingPipeline:
    """Runs detection, row filtering and quality judgement on images."""

    def __init__(
        self,
        detector: Callable[[Image.Image], list[Detection]],
        row_filter: Stage | None = None,
        quality: Stage | None = None,
        conf: float = 0.25,
    ):
        """Sets up the pipeline.

        Args:
            detector: Callable taking a PIL image and returning detections.
            row_filter: Row stage; default keeps every detection as near.
            quality: Quality stage; default accepts every bunch.
            conf: Detections scoring below this are dropped.
        """
        self.detector = detector
        self.row_filter = row_filter or KeepAllRowFilter()
        self.quality = quality or AcceptAllQuality()
        self.conf = conf

    def run(self, image_path: str | Path) -> ImageResult:
        """Runs every stage on one image.

        Args:
            image_path: The image file.

        Returns:
            The detections, with row and quality filled in.
        """
        image = load_image(image_path)
        detections = [d for d in self.detector(image) if d.score >= self.conf]
        self.row_filter.apply(image, detections)
        self.quality.apply(image, [d for d in detections if d.near])
        return ImageResult(str(image_path), detections)


def build_pipeline(cfg: dict[str, Any]) -> CountingPipeline:
    """Assembles the pipeline from a config.

    Args:
        cfg: Config dict; see grapevision/default_config.yaml.

    Returns:
        The pipeline.

    Raises:
        ValueError: If the row filter or quality method is unknown.
    """
    from grapevision.detect import SahiDetector

    det_cfg = cfg["detector"]
    detector = SahiDetector(
        det_cfg["weights"],
        det_cfg["tile_size"],
        det_cfg["tile_overlap"],
        det_cfg["conf_floor"],
        det_cfg["device"],
        det_cfg.get("postprocess_type", "NMM"),
        det_cfg.get("postprocess_match_threshold", 0.5),
    )

    rf_cfg = cfg["row_filter"]
    if rf_cfg["method"] == "depth":
        from grapevision.rowfilter.depth import DepthAnythingEstimator

        row_filter: Stage = DepthRowFilter(
            DepthAnythingEstimator(rf_cfg["depth_model"]),
            rf_cfg["min_separability"],
            rf_cfg["higher_is_closer"],
            rf_cfg["box_inner"],
        )
    elif rf_cfg["method"] == "none":
        row_filter = KeepAllRowFilter()
    else:
        raise ValueError(f"unknown row_filter.method {rf_cfg['method']!r}")

    q_cfg = cfg["quality"]
    if q_cfg["method"] == "accept_all":
        quality: Stage = AcceptAllQuality()
    elif q_cfg["method"] == "size":
        quality = SizeBaselineQuality(q_cfg["min_area_frac"])
    else:
        raise ValueError(f"unknown quality.method {q_cfg['method']!r}")

    return CountingPipeline(detector, row_filter, quality, det_cfg["conf"])


def aggregate(
    results: Iterable[ImageResult],
    records: Iterable[MediaRecord],
    level: str = "row",
) -> dict[str, dict[str, int]]:
    """Sums counts per group.

    Assumes shots within a group don't overlap; overlapping shots would count
    the same bunch twice.

    Args:
        results: Pipeline output per image.
        records: Catalog records covering every result's image.
        level: "row" or "section".

    Returns:
        Per group key: images, total, near and countable.

    Raises:
        KeyError: If a result's image is not in `records`.
    """
    by_path = {str(Path(r.path).resolve()): r for r in records}
    totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"images": 0, "total": 0, "near": 0, "countable": 0}
    )
    for res in results:
        record = by_path.get(str(Path(res.image).resolve()))
        if record is None:
            raise KeyError(f"{res.image} is not in the catalog")
        t = totals[record.group_key(level)]
        t["images"] += 1
        t["total"] += res.total
        t["near"] += res.near
        t["countable"] += res.countable
    return dict(totals)
