"""Tests for the yield calibration in grapevision.harvest."""

import pytest

from grapevision.harvest import (
    G_PER_LB,
    berry_weight_g,
    calibrate,
    relative_error_band,
)


def test_berry_weight_pools_trials() -> None:
    cups = [(8.25, 48.38, 28), (8.22, 48.47, 28)]
    assert berry_weight_g(cups) == pytest.approx((40.13 + 40.25) / 56)


def test_berry_weight_needs_berries() -> None:
    with pytest.raises(ValueError, match="berry"):
        berry_weight_g([])


def test_calibration_row5() -> None:
    cal = calibrate(57.4, 4.5, 349, 514)
    assert cal.net_lb == pytest.approx(52.9)
    assert cal.bunch_weight_g == pytest.approx(52.9 * G_PER_LB / 349)
    assert cal.lb_per_detection == pytest.approx(52.9 / 514)
    assert cal.bunches_per_detection == pytest.approx(349 / 514)
    # The calibration row is reproduced exactly.
    assert cal.estimate_lb(514) == pytest.approx(52.9)
    assert cal.estimate_lb(257) == pytest.approx(52.9 / 2)


@pytest.mark.parametrize(
    ("gross", "container", "harvested", "detected"),
    [(4.0, 4.5, 10, 10), (10.0, 1.0, 0, 10), (10.0, 1.0, 10, 0)],
)
def test_calibrate_rejects_bad_input(
    gross: float, container: float, harvested: int, detected: int
) -> None:
    with pytest.raises(ValueError, match="positive"):
        calibrate(gross, container, harvested, detected)


def test_error_band_is_zero_for_a_constant_ratio() -> None:
    pairs = [(10, 11), (20, 22), (30, 33)]
    low, high = relative_error_band(pairs, 5, reference_ratio=1.1)
    assert low == pytest.approx(0)
    assert high == pytest.approx(0)


def test_error_band_brackets_zero_and_is_seeded() -> None:
    pairs = [(40, 30), (40, 50), (30, 33), (50, 45)]
    band = relative_error_band(pairs, 4, reference_ratio=158 / 160, seed=1)
    assert band[0] < 0 < band[1]
    assert band == relative_error_band(pairs, 4, 158 / 160, seed=1)


def test_error_band_needs_photos() -> None:
    with pytest.raises(ValueError, match="photo"):
        relative_error_band([], 4, 1.0)
