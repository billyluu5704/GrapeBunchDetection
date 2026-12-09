"""Calibrates detected bunch counts against a weighed harvest.

The model is one factor: yield = bunches detected x pounds per detected
bunch. The factor is fitted on a row whose photos were counted by the
detector and whose bunches were then harvested and weighed. It absorbs both
the average bunch weight and the gap between what the photos show and what
is harvested (bunches hidden behind leaves, tiny bunches left on the vine,
one detection split across two boxes, and so on).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

G_PER_LB = 453.59237


def berry_weight_g(cups: Sequence[tuple[float, float, int]]) -> float:
    """Returns the mean weight of one berry from cup weighings.

    Args:
        cups: One (empty cup g, full cup g, berries in the cup) per trial.

    Returns:
        Total berry weight over total berries, in grams.

    Raises:
        ValueError: If there are no trials or no berries.
    """
    grams = sum(full - empty for empty, full, _ in cups)
    berries = sum(n for _, _, n in cups)
    if berries <= 0:
        raise ValueError("need at least one berry")
    return grams / berries


@dataclass(frozen=True)
class Calibration:
    """The fitted yield factor and the numbers it came from.

    Attributes:
        net_lb: Harvested weight without the container.
        harvested_bunches: Bunches picked and weighed.
        detected_bunches: Bunches the detector counted in the row's photos.
    """

    net_lb: float
    harvested_bunches: int
    detected_bunches: int

    @property
    def bunch_weight_g(self) -> float:
        """Average weight of one harvested bunch, in grams."""
        return self.net_lb * G_PER_LB / self.harvested_bunches

    @property
    def bunches_per_detection(self) -> float:
        """Harvested bunches per bunch detected in the photos."""
        return self.harvested_bunches / self.detected_bunches

    @property
    def lb_per_detection(self) -> float:
        """Harvested pounds per bunch detected in the photos."""
        return self.net_lb / self.detected_bunches

    def estimate_lb(self, detected: float) -> float:
        """Estimates a row's yield from its detected bunch count.

        Args:
            detected: Bunches the detector counted in the row's photos.

        Returns:
            The estimated harvest weight, in pounds.
        """
        return detected * self.lb_per_detection


def calibrate(
    gross_lb: float, container_lb: float, harvested: int, detected: int
) -> Calibration:
    """Fits the yield factor on one weighed row.

    Args:
        gross_lb: Weight of the full container.
        container_lb: Weight of the empty container.
        harvested: Bunches picked and weighed.
        detected: Bunches the detector counted in the same row's photos.

    Returns:
        The calibration.

    Raises:
        ValueError: If a count or the net weight is not positive.
    """
    net_lb = gross_lb - container_lb
    if net_lb <= 0 or harvested <= 0 or detected <= 0:
        raise ValueError(
            f"need positive net weight and counts, got net {net_lb} lb, "
            f"{harvested} harvested, {detected} detected"
        )
    return Calibration(net_lb, harvested, detected)


def relative_error_band(
    pairs: Sequence[tuple[int, int]],
    photos_per_row: int,
    reference_ratio: float,
    iterations: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Estimates how far a new row's estimate can drift from detector error.

    A new row is simulated by drawing photos_per_row photos, with
    replacement, from held-out (true, predicted) counts. Its detector ratio
    (sum predicted / sum true) is compared with the ratio on the
    calibration row. Only the detector's error is covered; how the photos
    relate to the harvest is assumed to be the same as on the calibration
    row.

    Args:
        pairs: (true count, predicted count) per held-out photo.
        photos_per_row: Photos taken of a typical row.
        reference_ratio: Sum predicted / sum true on the calibration row.
        iterations: Simulated rows.
        level: Coverage of the band, for example 0.95.
        seed: Seed for the simulation.

    Returns:
        The (low, high) relative error, for example (-0.08, 0.10) for
        8% under to 10% over.

    Raises:
        ValueError: If pairs is empty.
    """
    if not pairs:
        raise ValueError("need at least one held-out photo")
    rng = random.Random(seed)
    errors = []
    for _ in range(iterations):
        draw = rng.choices(pairs, k=photos_per_row)
        true = sum(t for t, _ in draw)
        pred = sum(p for _, p in draw)
        if true:
            errors.append(pred / true / reference_ratio - 1)
    errors.sort()
    tail = (1 - level) / 2
    low = errors[int(tail * (len(errors) - 1))]
    high = errors[int((1 - tail) * (len(errors) - 1))]
    return low, high
