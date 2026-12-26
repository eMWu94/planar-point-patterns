"""Tests for the homogeneous Poisson point-process generator."""

import numpy as np
import pytest
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, Polygon, box

from planar_point_patterns import PointPattern
from planar_point_patterns.generators import homogeneous_poisson
from planar_point_patterns.generators.independent import (
    homogeneous_poisson as independent_homogeneous_poisson,
)


def test_homogeneous_poisson_export():
    """Verify that both generator namespaces expose the same function."""
    assert independent_homogeneous_poisson is homogeneous_poisson


def test_homogeneous_poisson_multipart_window_with_hole():
    """Use the observation area for the count and keep points inside the window."""
    shell = box(500_000, 500_000, 504_000, 504_000)
    hole = box(501_000, 501_000, 503_000, 503_000)
    window = MultiPolygon(
        [
            Polygon(shell.exterior.coords, [hole.exterior.coords]),
            box(505_000, 500_000, 508_000, 502_000),
        ]
    )
    intensity = np.float32(4e-6)
    seed = 42
    expected_count = np.random.default_rng(seed).poisson(float(intensity) * window.area)

    pattern = homogeneous_poisson(window, intensity, crs=2180, rng=seed)

    assert isinstance(pattern, PointPattern)
    assert pattern.window is window
    assert pattern.crs.to_epsg() == 2180
    assert len(pattern) == pattern.n_points == expected_count
    assert pattern.coordinates.shape == (expected_count, 2)
    assert pattern.coordinates.dtype == np.float64
    assert intersects_xy(window, pattern.coordinates).all()


@pytest.mark.parametrize("intensity", [0, np.int32(0), np.uint64(0), 0.0, 1e-8])
def test_homogeneous_poisson_empty(intensity):
    """Return an empty pattern for zero intensity or a zero Poisson draw."""
    window = box(500_000, 500_000, 501_000, 501_000)

    pattern = homogeneous_poisson(window, intensity, rng=42)

    assert pattern.window is window
    assert pattern.n_points == 0
    assert pattern.coordinates.shape == (0, 2)
    assert pattern.coordinates.dtype == np.float64


def test_homogeneous_poisson_reproducibility():
    """Reproduce realizations from a seed or a pair of existing generators."""
    window = box(500_000, 500_000, 501_000, 501_000)
    intensity = 5e-5
    seed = 42
    first_rng = np.random.default_rng(seed)
    second_rng = np.random.default_rng(seed)

    seeded = homogeneous_poisson(window, intensity, rng=seed)
    first = homogeneous_poisson(window, intensity, rng=first_rng)
    second = homogeneous_poisson(window, intensity, rng=second_rng)
    np.testing.assert_array_equal(seeded.coordinates, first.coordinates)
    np.testing.assert_array_equal(first.coordinates, second.coordinates)

    first_next = homogeneous_poisson(window, intensity, rng=first_rng)
    second_next = homogeneous_poisson(window, intensity, rng=second_rng)
    np.testing.assert_array_equal(first_next.coordinates, second_next.coordinates)
    assert not np.array_equal(first.coordinates, first_next.coordinates)


@pytest.mark.parametrize(
    "intensity",
    [True, np.bool_(False), np.timedelta64(1, "s"), "1", None, np.array(1.0), 1j],
)
def test_homogeneous_poisson_invalid_intensity_type(intensity):
    """Reject nonnumeric and unsupported scalar types before drawing."""
    window = box(500_000, 500_000, 501_000, 501_000)
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(TypeError, match="intensity"):
        homogeneous_poisson(window, intensity, rng=rng)

    np.testing.assert_equal(rng.bit_generator.state, initial_state)


@pytest.mark.parametrize("intensity", [-1, -0.5, np.nan, np.inf, -np.inf, 10**400])
def test_homogeneous_poisson_invalid_intensity_value(intensity):
    """Reject negative or unrepresentable intensities before drawing."""
    window = box(500_000, 500_000, 501_000, 501_000)
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(ValueError, match="intensity"):
        homogeneous_poisson(window, intensity, rng=rng)

    np.testing.assert_equal(rng.bit_generator.state, initial_state)


@pytest.mark.parametrize("intensity", [1e308, 1e13], ids=["nonfinite", "numpy-limit"])
def test_homogeneous_poisson_unsupported_expected_count(intensity):
    """Reject overflow and means outside NumPy's Poisson range before drawing."""
    window = box(500_000, 500_000, 501_000, 501_000)
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(ValueError):
        homogeneous_poisson(window, intensity, rng=rng)

    np.testing.assert_equal(rng.bit_generator.state, initial_state)


@pytest.mark.parametrize(
    ("window", "crs", "message"),
    [
        (Polygon(), None, "window must not be empty"),
        (box(500_000, 500_000, 501_000, 501_000), 4326, "projected or engineering"),
    ],
    ids=["empty-window", "geographic-crs"],
)
def test_homogeneous_poisson_invalid_spatial_input(window, crs, message):
    """Validate the observation window and CRS before drawing."""
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(ValueError, match=message):
        homogeneous_poisson(window, 5e-5, crs=crs, rng=rng)

    np.testing.assert_equal(rng.bit_generator.state, initial_state)
