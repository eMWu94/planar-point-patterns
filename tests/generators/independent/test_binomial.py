"""Tests for the uniform binomial point-process generator."""

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Point, box

from planar_point_patterns import PointPattern
from planar_point_patterns.generators import binomial
from planar_point_patterns.generators.independent.binomial import _binomial


def test_internal_binomial_output():
    """Verify that the internal model returns a NumPy coordinate array."""
    window = box(0, 0, 10, 10)
    rng = np.random.default_rng(42)

    coordinates = _binomial(window, 100, rng)

    assert isinstance(coordinates, np.ndarray)
    assert coordinates.shape == (100, 2)
    assert coordinates.dtype == np.float64


def test_binomial_output():
    """Verify that the public generator returns a valid PointPattern."""
    window = box(500_000, 500_000, 501_000, 501_000)

    pattern = binomial(window, 100, crs=2180, rng=42)

    assert isinstance(pattern, PointPattern)
    assert pattern.window is window
    assert pattern.crs.to_epsg() == 2180
    assert len(pattern) == pattern.n_points == 100
    assert pattern.coordinates.shape == (100, 2)
    assert pattern.coordinates.dtype == np.float64
    assert all(window.covers(Point(point)) for point in pattern.coordinates)


def test_binomial_multipart_window():
    """Verify that the generator supports multipart observation windows."""
    window = MultiPolygon(
        [
            box(0, 0, 4, 4),
            box(6, 6, 10, 10),
        ]
    )

    pattern = binomial(window, 100, rng=42)

    assert pattern.window is window
    assert len(pattern) == 100
    assert all(window.covers(Point(point)) for point in pattern.coordinates)


def test_binomial_empty():
    """Verify that zero points produce an empty PointPattern."""
    window = box(0, 0, 10, 10)

    pattern = binomial(window, 0, rng=42)

    assert len(pattern) == 0
    assert pattern.coordinates.shape == (0, 2)


def test_binomial_reproducibility():
    """Verify that identical seeds produce identical point coordinates."""
    window = box(0, 0, 10, 10)

    pattern_1 = binomial(window, 100, rng=42)
    pattern_2 = binomial(window, 100, rng=42)

    np.testing.assert_array_equal(
        pattern_1.coordinates,
        pattern_2.coordinates,
    )


def test_binomial_existing_rng():
    """Verify reproducible sequences of realizations using existing generators."""
    window = box(0, 0, 10, 10)
    rng_1 = np.random.default_rng(42)
    rng_2 = np.random.default_rng(42)

    pattern_1a = binomial(window, 100, rng=rng_1)
    pattern_1b = binomial(window, 100, rng=rng_1)

    pattern_2a = binomial(window, 100, rng=rng_2)
    pattern_2b = binomial(window, 100, rng=rng_2)

    np.testing.assert_array_equal(
        pattern_1a.coordinates,
        pattern_2a.coordinates,
    )
    np.testing.assert_array_equal(
        pattern_1b.coordinates,
        pattern_2b.coordinates,
    )

    assert not np.array_equal(
        pattern_1a.coordinates,
        pattern_1b.coordinates,
    )


def test_binomial_invalid_crs_preserves_rng_state():
    """Reject a geographic CRS before sampling from an existing generator."""
    window = box(500_000, 500_000, 501_000, 501_000)
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(ValueError, match="projected or engineering"):
        binomial(window, 100, crs=4326, rng=rng)

    np.testing.assert_equal(rng.bit_generator.state, initial_state)


@pytest.mark.parametrize(
    "n",
    [10, np.int32(10), np.int64(10), np.uint64(10)],
)
def test_binomial_integer_count(n):
    """Verify support for Python and NumPy integer point counts."""
    window = box(0, 0, 10, 10)

    pattern = binomial(window, n, rng=42)

    assert len(pattern) == 10


@pytest.mark.parametrize("n", [-1, -10, np.int64(-1)])
def test_binomial_negative_count(n):
    """Verify that negative point counts raise ValueError."""
    window = box(0, 0, 10, 10)

    with pytest.raises(ValueError):
        binomial(window, n, rng=42)


@pytest.mark.parametrize(
    "n",
    [True, False, np.bool_(True), np.bool_(False)],
)
def test_binomial_boolean_count(n):
    """Verify that boolean point counts raise TypeError."""
    window = box(0, 0, 10, 10)

    with pytest.raises(TypeError):
        binomial(window, n, rng=42)


@pytest.mark.parametrize("n", [10.0, "10", None, [10], np.timedelta64(3, "ns")])
def test_binomial_invalid_count_type(n):
    """Verify that unsupported point-count types raise TypeError."""
    window = box(0, 0, 10, 10)

    with pytest.raises(TypeError):
        binomial(window, n, rng=42)
