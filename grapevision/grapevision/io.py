"""Image loading shared by every stage.

All stages load images the same way, so box coordinates always refer to the
same pixel grid.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


def load_image(path: str | Path) -> Image.Image:
    """Loads an image as RGB with its EXIF orientation applied.

    Phone photos taken vertically are often stored sideways with an
    orientation tag. Skipping the rotation puts boxes on a grid that is
    rotated relative to what the annotators saw.

    Args:
        path: Image file.

    Returns:
        The upright RGB image.
    """
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")
