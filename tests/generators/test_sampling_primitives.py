"""Tests for reusable spatial sampling primitives."""

import numpy as np
import pytest
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, Point, Polygon, box

from planar_point_patterns.generators import _sampling_primitives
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
    """Verify that exactly n points are covered by different windows."""
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_window(window, 1000, rng)

    assert coordinates.shape == (1000, 2)
    assert coordinates.dtype == np.float64
    assert all(window.covers(Point(point)) for point in coordinates)


def test_sample_uniform_window_single_point():
    """Verify that a single point can be sampled within a window."""
    window = box(0, 0, 10, 10)
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_window(window, 1, rng)

    assert coordinates.shape == (1, 2)
    assert coordinates.dtype == np.float64
    assert window.covers(Point(coordinates[0]))


def test_sample_uniform_window_accepts_narrow_rectangle_edges(monkeypatch):
    """Fill a rectangle with adjacent float64 x bounds from one batch."""
    min_x = 500_000.0
    max_x = np.nextafter(min_x, np.inf)
    window = box(min_x, 5_500_000, max_x, 5_501_000)
    rng = np.random.default_rng(42)
    candidates = sample_uniform_rectangle(window.bounds, 32, rng)
    batches = iter((candidates,))
    monkeypatch.setattr(
        _sampling_primitives, "sample_uniform_rectangle", lambda *_: next(batches)
    )

    coordinates = sample_uniform_window(window, len(candidates), rng)

    np.testing.assert_array_equal(coordinates, candidates)
    boundary = window.boundary
    assert all(boundary.covers(Point(point)) for point in coordinates)


def test_sample_uniform_window_accepts_hole_boundary(monkeypatch):
    """Keep shell and hole edges while rejecting exterior and hole interiors."""
    shell = Polygon(
        [
            (500_000, 5_500_000),
            (507_000, 5_500_000),
            (507_000, 5_501_000),
            (504_000, 5_501_000),
            (504_000, 5_504_000),
            (500_000, 5_504_000),
        ]
    )
    hole = box(501_000, 5_501_000, 503_000, 5_503_000)
    polygon_with_hole = Polygon(shell.exterior.coords, [hole.exterior.coords])
    second_component = box(506_000, 5_501_500, 507_000, 5_504_000)
    window = MultiPolygon([polygon_with_hole, second_component])
    boundary_points = np.array([[500_000, 5_502_000], [501_000, 5_502_000]])
    rejected_points = np.array([[502_000, 5_502_000], [505_000, 5_502_000]])
    interior_points = np.array([[500_500, 5_502_000], [506_500, 5_502_000]])
    batches = iter((np.vstack((boundary_points, rejected_points)), interior_points))
    monkeypatch.setattr(
        _sampling_primitives, "sample_uniform_rectangle", lambda *_: next(batches)
    )

    coordinates = sample_uniform_window(window, 4, np.random.default_rng(42))

    np.testing.assert_array_equal(
        coordinates, np.vstack((boundary_points, interior_points))
    )


def test_sample_uniform_window_raises_when_sampling_stalls(monkeypatch):
    """Raise after empty batches reach the proposal limit."""
    window = Polygon([(500_000, 5_500_000), (504_000, 5_500_000), (500_000, 5_504_000)])
    misses = np.array([[503_000, 5_503_000], [503_500, 5_503_500]])
    batches = iter((misses, misses))
    monkeypatch.setattr(_sampling_primitives, "_MAX_STALLED_PROPOSALS", 4)
    monkeypatch.setattr(
        _sampling_primitives, "sample_uniform_rectangle", lambda *_: next(batches)
    )

    with pytest.raises(RuntimeError, match=r"stalled after 4 proposals.*2 points"):
        sample_uniform_window(window, 2, np.random.default_rng(42))


def test_sample_uniform_window_resets_proposal_limit_on_progress(monkeypatch):
    """Allow separate stretches of rejected proposals around an acceptance."""
    window = Polygon([(500_000, 5_500_000), (504_000, 5_500_000), (500_000, 5_504_000)])
    misses = np.array([[503_000, 5_503_000], [503_500, 5_503_500]])
    interior = np.array([[500_500, 5_500_500], [501_000, 5_501_000]])
    partial_batch = np.vstack((interior[0], misses[0]))
    batches = iter((misses, partial_batch, misses[:1], misses[1:], interior[1:]))
    monkeypatch.setattr(_sampling_primitives, "_MAX_STALLED_PROPOSALS", 4)
    monkeypatch.setattr(
        _sampling_primitives, "sample_uniform_rectangle", lambda *_: next(batches)
    )

    coordinates = sample_uniform_window(window, 2, np.random.default_rng(42))

    np.testing.assert_array_equal(coordinates, interior)


def test_sample_uniform_window_empty():
    """Verify that requesting zero points returns an empty coordinate array."""
    window = box(0, 0, 10, 10)
    rng = np.random.default_rng(42)

    coordinates = sample_uniform_window(window, 0, rng)

    assert coordinates.shape == (0, 2)
    assert coordinates.dtype == np.float64


@pytest.mark.parametrize(
    "sampling_strategy", ["auto", "single_bbox", "component_bboxes"]
)
def test_sample_uniform_window_reproducibility(sampling_strategy):
    """Use the same seeded sample for a single polygon under every strategy."""
    window = Polygon(
        [
            (0, 0),
            (10, 0),
            (0, 10),
        ]
    )

    coordinates_1 = sample_uniform_window(window, 100, np.random.default_rng(42))
    coordinates_2 = sample_uniform_window(
        window, 100, np.random.default_rng(42), sampling_strategy=sampling_strategy
    )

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


def test_use_component_boxes_counts_overlapping_box_area_separately():
    """Choose the single box when overlapping boxes have a larger summed area."""
    first = Polygon([(500_000, 5_500_000), (503_000, 5_500_000), (500_000, 5_503_000)])
    second = Polygon([(504_000, 5_504_000), (501_000, 5_504_000), (504_000, 5_501_000)])
    window = MultiPolygon([first, second])

    assert not _sampling_primitives._use_component_boxes(window)


def test_use_component_boxes_prefers_single_box_on_tie():
    """Choose the single box when the two estimated acceptance rates match."""
    first = Polygon([(500_000, 5_500_000), (501_000, 5_500_000), (500_000, 5_501_000)])
    second = Polygon([(501_000, 5_501_000), (502_000, 5_500_000), (502_000, 5_501_000)])
    window = MultiPolygon([first, second])

    assert not _sampling_primitives._use_component_boxes(window)


def test_sample_uniform_window_preserves_component_assignments(monkeypatch):
    """Use net polygon areas for row assignments and sample in each assigned box."""
    shell = box(500_000, 5_500_000, 502_000, 5_502_000)
    hole = box(500_500, 5_500_500, 501_500, 5_501_500)
    first = Polygon(shell.exterior.coords, [hole.exterior.coords])
    second = box(1_000_000, 6_000_000, 1_001_000, 6_001_000)
    window = MultiPolygon([first, second])
    component_bounds = {first.bounds, second.bounds}
    n = 64
    reference = np.random.default_rng(42)
    expected_assignments = reference.choice(2, size=n, p=[0.75, 0.25])

    def draw_from_component(bounds, count, rng):
        assert bounds in component_bounds
        return sample_uniform_rectangle(bounds, count, rng)

    monkeypatch.setattr(
        _sampling_primitives, "sample_uniform_rectangle", draw_from_component
    )
    coordinates = sample_uniform_window(window, n, np.random.default_rng(42))

    np.testing.assert_array_equal(
        intersects_xy(first, coordinates), expected_assignments == 0
    )
    np.testing.assert_array_equal(
        intersects_xy(second, coordinates), expected_assignments == 1
    )
