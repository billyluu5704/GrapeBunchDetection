"""Monocular depth estimation.

Needs the optional dependencies: `pip install -e .[depth]`.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


class DepthAnythingEstimator:
    """Estimates relative depth from a single RGB photo.

    Uses a Depth Anything model through Hugging Face transformers. Depth
    Anything predicts relative *inverse* depth, so by default higher values
    mean closer. Values are only comparable within one image, which is all the
    near/far split needs. Check the direction on one photo (see the README)
    before trusting it.
    """

    def __init__(
        self,
        model: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: int | str | None = None,
    ):
        """Loads the model.

        Args:
            model: Hugging Face model id.
            device: Torch device; None lets transformers choose.
        """
        from transformers import pipeline

        self._pipe = pipeline("depth-estimation", model=model, device=device)

    def __call__(self, image: Image.Image) -> np.ndarray:
        """Estimates depth for one image.

        Args:
            image: RGB image.

        Returns:
            An H x W float32 array at the input image's size.
        """
        # A PIL image, normally already resized to the input size.
        depth = self._pipe(image)["depth"]
        if depth.size != image.size:
            depth = depth.resize(image.size, Image.Resampling.BILINEAR)
        return np.asarray(depth, dtype=np.float32)
