"""Tests for reusable spatial sampling primitives."""

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon, box

from planar_point_patterns.generators._sampling_primitives import (
    sample_uniform_rectangle,
    sample_uniform_window,
)


def test_sample_uniform_rectangle_output():
    """Verify the shape, data type and bounds of sampled coordinates."""
    bounds = (10.0, -20.0, 20.0, -10.0)
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_rectangle(bounds, 1000, rng)

    assert coordinates.shape == (1000, 2)
    assert coordinates.dtype == np.float64
    assert np.all(coordinates[:, 0] >= bounds[0])
    assert np.all(coordinates[:, 0] < bounds[2])
    assert np.all(coordinates[:, 1] >= bounds[1])
    assert np.all(coordinates[:, 1] < bounds[3])


def test_sample_uniform_rectangle_empty():
    """Verify that requesting zero points returns an empty coordinate array."""
    bounds = (0.0, 0.0, 10.0, 10.0)
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_rectangle(bounds, 0, rng)

    assert coordinates.shape == (0, 2)
    assert coordinates.dtype == np.float64


def test_sample_uniform_rectangle_reproducibility():
    """Verify that equally seeded generators produce identical samples."""
    bounds = (0.0, 0.0, 10.0, 10.0)

    coordinates_1 = sample_uniform_rectangle(bounds, 100, np.random.default_rng(42))
    coordinates_2 = sample_uniform_rectangle(bounds, 100, np.random.default_rng(42))

    np.testing.assert_array_equal(coordinates_1, coordinates_2)


def test_sample_uniform_rectangle_distribution():
    """Verify approximately uniform point counts across four quadrants."""
    bounds = (0.0, 0.0, 10.0, 10.0)
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_rectangle(bounds, 10_000, rng)

    counts, _, _ = np.histogram2d(
        coordinates[:, 0],
        coordinates[:, 1],
        bins=[2, 2],
        range=[[0, 10], [0, 10]],
    )

    proportions = counts / len(coordinates)

    np.testing.assert_allclose(
        proportions,
        np.full((2, 2), 0.25),
        atol=0.02,
        rtol=0,
    )


@pytest.mark.parametrize(
    "window",
    [
        box(0, 0, 10, 10),
        Polygon(
            [
                (0, 0),
                (10, 0),
                (10, 4),
                (4, 4),
                (4, 10),
                (0, 10),
            ]
        ),
        Polygon(
            shell=[(0, 0), (10, 0), (10, 10), (0, 10)],
            holes=[[(2, 2), (8, 2), (8, 8), (2, 8)]],
        ),
        MultiPolygon(
            [
                box(0, 0, 4, 4),
                box(10, 10, 14, 14),
            ]
        ),
    ],
    ids=[
        "rectangle",
        "concave_polygon",
        "polygon_with_hole",
        "multipart_polygon",
    ],
)
def test_sample_uniform_window_output(window):
    """Verify that exactly n points are sampled inside different windows."""
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_window(window, 1000, rng)

    assert coordinates.shape == (1000, 2)
    assert coordinates.dtype == np.float64
    assert all(window.contains(Point(point)) for point in coordinates)


def test_sample_uniform_window_single_point():
    """Verify that a single point can be sampled within a window."""
    window = box(0, 0, 10, 10)
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_window(window, 1, rng)

    assert coordinates.shape == (1, 2)
    assert coordinates.dtype == np.float64
    assert window.contains(Point(coordinates[0]))


def test_sample_uniform_window_empty():
    """Verify that requesting zero points returns an empty coordinate array."""
    window = box(0, 0, 10, 10)
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_window(window, 0, rng)

    assert coordinates.shape == (0, 2)
    assert coordinates.dtype == np.float64


def test_sample_uniform_window_reproducibility():
    """Verify reproducibility of rejection sampling within a polygon."""
    window = Polygon(
        [
            (0, 0),
            (10, 0),
            (0, 10),
        ]
    )

    coordinates_1 = sample_uniform_window(window, 100, np.random.default_rng(42))
    coordinates_2 = sample_uniform_window(window, 100, np.random.default_rng(42))

    np.testing.assert_array_equal(coordinates_1, coordinates_2)


def test_sample_uniform_window_empty_preserves_rng_state():
    """Verify that requesting zero points does not consume random numbers."""
    window = box(0, 0, 10, 10)
    rng = np.random.default_rng(42)
    reference = np.random.default_rng(42)

    sample_uniform_window(window, 0, rng)

    np.testing.assert_array_equal(
        rng.random(100),
        reference.random(100),
    )


def test_sample_uniform_window_component_proportions():
    """Verify that point counts are proportional to polygon component areas."""
    polygon_1 = box(0, 0, 2, 2)
    polygon_2 = box(4, 0, 10, 2)

    window = MultiPolygon([polygon_1, polygon_2])
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_window(window, 10_000, rng)

    count_1 = np.count_nonzero(coordinates[:, 0] < 2)
    expected_proportion = polygon_1.area / window.area
    observed_proportion = count_1 / len(coordinates)

    assert observed_proportion == pytest.approx(expected_proportion, abs=0.02)
