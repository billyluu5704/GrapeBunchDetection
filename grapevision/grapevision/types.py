"""Core value types and label vocabulary shared by every stage."""

from __future__ import annotations

from dataclasses import dataclass, field

# Row position of a bunch relative to the camera: the row being surveyed, or
# one seen behind it.
NEAR = "near"
FAR = "far"
ROW_VALUES = (NEAR, FAR)

# Bunch quality. FULL and OCCLUDED bunches count toward yield; SPARSE and
# DAMAGED do not. OCCLUDED means "can't judge fullness" (for example half
# hidden behind a leaf). It must not be lumped in with SPARSE, or the quality
# model learns that occlusion means sparse.
FULL = "full"
SPARSE = "sparse"
DAMAGED = "damaged"
OCCLUDED = "occluded"
QUALITY_VALUES = (FULL, SPARSE, DAMAGED, OCCLUDED)
COUNTED_QUALITIES = (FULL, OCCLUDED)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates.

    Attributes:
        x1: Left edge.
        y1: Top edge.
        x2: Right edge.
        y2: Bottom edge.
    """

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        """Width in pixels, never negative."""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """Height in pixels, never negative."""
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Area in square pixels."""
        return self.width * self.height

    def iou(self, other: Box) -> float:
        """Returns the intersection over union with `other`, from 0 to 1."""
        ix = max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1))
        iy = max(0.0, min(self.y2, other.y2) - max(self.y1, other.y1))
        inter = ix * iy
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def clip(self, width: float, height: float) -> Box:
        """Returns the box clipped to an image of the given size."""
        return Box(
            min(max(self.x1, 0.0), width),
            min(max(self.y1, 0.0), height),
            min(max(self.x2, 0.0), width),
            min(max(self.y2, 0.0), height),
        )

    def to_yolo(
        self, img_w: float, img_h: float
    ) -> tuple[float, float, float, float]:
        """Converts to YOLO format.

        Args:
            img_w: Image width in pixels.
            img_h: Image height in pixels.

        Returns:
            Center x, center y, width and height, each normalized to 0-1.
        """
        return (
            (self.x1 + self.x2) / 2 / img_w,
            (self.y1 + self.y2) / 2 / img_h,
            self.width / img_w,
            self.height / img_h,
        )

    @classmethod
    def from_yolo(
        cls,
        cx: float,
        cy: float,
        w: float,
        h: float,
        img_w: float,
        img_h: float,
    ) -> Box:
        """Builds a box from normalized YOLO coordinates.

        Args:
            cx: Center x, 0-1.
            cy: Center y, 0-1.
            w: Width, 0-1.
            h: Height, 0-1.
            img_w: Image width in pixels.
            img_h: Image height in pixels.

        Returns:
            The box in pixel coordinates.
        """
        return cls(
            (cx - w / 2) * img_w,
            (cy - h / 2) * img_h,
            (cx + w / 2) * img_w,
            (cy + h / 2) * img_h,
        )

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> Box:
        """Builds a box from COCO-style (top-left x, top-left y, w, h)."""
        return cls(x, y, x + w, y + h)


@dataclass
class Detection:
    """One predicted bunch.

    Attributes:
        box: Location in pixel coordinates.
        score: Detector confidence, 0-1.
        row: NEAR or FAR once the row filter has run, else None.
        quality: One of QUALITY_VALUES once the quality stage has run.
        fullness: Quality-model score, if any.
        features: Per-stage diagnostics, for example depth statistics.
    """

    box: Box
    score: float
    row: str | None = None
    quality: str | None = None
    fullness: float | None = None
    features: dict[str, float] = field(default_factory=dict)

    @property
    def near(self) -> bool:
        """True unless the row filter marked the bunch as far-row.

        With no row filter applied, every detection is treated as near-row.
        """
        return self.row != FAR

    @property
    def countable(self) -> bool:
        """True if the bunch is near-row and of a quality that counts."""
        return self.near and self.quality in COUNTED_QUALITIES
