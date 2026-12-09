"""Bunch detection with an Ultralytics YOLO checkpoint, tiled or whole-image."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from grapevision.types import Box, Detection


class SahiDetector:
    """Detects bunches with SAHI tiled inference.

    Call the detector with a PIL image to get every detection scoring at
    least `conf_floor`. Keep `conf_floor` low and apply the real threshold
    afterwards (tuned on val with `eval.tune_threshold`), so one inference
    pass serves every threshold you want to try.

    `postprocess_type` and its match threshold decide how overlapping tile
    boxes are merged: NMM merges them; NMS, GREEDYNMM and LSNMS are the
    alternatives. They change how touching bunches are merged, so they move
    the count; tune them on val with the rest. SAHI silently replaces any
    merge with NMS/IOU when `conf_floor` is below 0.1, so a merge setting only
    takes effect at 0.1 or above. A warning is printed otherwise.
    """

    def __init__(
        self,
        weights: str,
        tile_size: int = 640,
        tile_overlap: float = 0.25,
        conf_floor: float = 0.05,
        device: str = "cuda:0",
        postprocess_type: str = "NMM",
        postprocess_match_threshold: float = 0.5,
        postprocess_match_metric: str = "IOS",
    ):
        """Loads the model.

        Args:
            weights: YOLO checkpoint.
            tile_size: Tile side in pixels.
            tile_overlap: Overlap between neighbouring tiles, 0-1.
            conf_floor: Detections scoring below this are dropped.
            device: Torch device, for example "cuda:0".
            postprocess_type: How tile boxes are merged: NMM, GREEDYNMM, NMS
                or LSNMS.
            postprocess_match_threshold: Overlap above which two tile boxes
                are treated as one bunch.
            postprocess_match_metric: IOS or IOU.
        """
        from sahi import AutoDetectionModel

        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.postprocess_type = postprocess_type
        self.postprocess_match_threshold = postprocess_match_threshold
        self.postprocess_match_metric = postprocess_match_metric
        if conf_floor < 0.1 and postprocess_type != "NMS":
            print(
                f"warning: conf_floor {conf_floor} < 0.1, so SAHI will use "
                f"NMS/IOU instead of {postprocess_type}"
            )
        self._model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=weights,
            confidence_threshold=conf_floor,
            device=device,
        )

    def __call__(self, image: Image.Image) -> list[Detection]:
        """Detects bunches in one image.

        Args:
            image: RGB image loaded with `grapevision.io.load_image`.

        Returns:
            Every detection scoring at least `conf_floor`.
        """
        from sahi.predict import get_sliced_prediction

        # Pass pixels, not a path: the image was already EXIF-rotated by
        # grapevision.io.load_image, so the boxes come back on the same grid
        # that the later stages and the annotations use.
        result = get_sliced_prediction(
            np.asarray(image),
            self._model,
            slice_height=self.tile_size,
            slice_width=self.tile_size,
            overlap_height_ratio=self.tile_overlap,
            overlap_width_ratio=self.tile_overlap,
            postprocess_type=self.postprocess_type,
            postprocess_match_threshold=self.postprocess_match_threshold,
            postprocess_match_metric=self.postprocess_match_metric,
            perform_standard_pred=True,
            verbose=0,
        )
        return [
            Detection(
                Box(p.bbox.minx, p.bbox.miny, p.bbox.maxx, p.bbox.maxy),
                float(p.score.value),
            )
            for p in result.object_prediction_list
        ]


class FullImageDetector:
    """Detects bunches with one forward pass on the whole image (no tiles).

    It has the same interface as `SahiDetector`, to compare tiled and
    untiled inference on the same weights.
    """

    def __init__(
        self,
        weights: str,
        imgsz: int = 640,
        conf_floor: float = 0.05,
        device: str = "cuda:0",
    ):
        """Loads the model.

        Args:
            weights: YOLO checkpoint.
            imgsz: Inference size in pixels (long side).
            conf_floor: Detections scoring below this are dropped.
            device: Torch device, for example "cuda:0".
        """
        from ultralytics import YOLO  # type: ignore[attr-defined]

        self.imgsz = imgsz
        self.conf_floor = conf_floor
        self.device = device
        self._model = YOLO(weights)

    def __call__(self, image: Image.Image) -> list[Detection]:
        """Detects bunches in one image.

        Args:
            image: RGB image loaded with `grapevision.io.load_image`.

        Returns:
            Every detection scoring at least `conf_floor`.
        """
        results: Any = self._model.predict(
            np.asarray(image),
            imgsz=self.imgsz,
            conf=self.conf_floor,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        return [
            Detection(Box(*map(float, xyxy)), float(score))
            for xyxy, score in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.conf.tolist(),
                strict=True,
            )
        ]
