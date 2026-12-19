"""Unit tests for observation-window and coordinate validation."""

import numpy as np
import pytest
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from planar_point_patterns._validation import validate_coordinates, validate_window

# Coordinate validation


def test_validate_coordinates_converts_to_float64():
    """Convert integer x/y pairs to float64 while preserving their values."""
    coordinates = validate_coordinates([[1, 2], [3, 4]])
    assert coordinates.dtype == np.float64
    np.testing.assert_array_equal(coordinates, [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize(
    ("coordinates", "error", "message"),
    [
        ([[1, 2], [3]], ValueError, "shape"),
        ([[1, 2, 3]], ValueError, "shape"),
        (np.array([[1 + 2j, 3 + 4j]]), TypeError, "integers or floating-point values"),
        ([["1", "2"]], TypeError, "integers or floating-point values"),
        ([[True, False]], TypeError, "integers or floating-point values"),
        ([[np.inf, 2]], ValueError, "finite"),
        (np.ma.array([[1, 2]], mask=[[False, True]]), ValueError, "masked"),
    ],
)
def test_validate_coordinates_rejects_invalid_input(coordinates, error, message):
    """Reject invalid shapes, unsupported dtypes, masks, and nonfinite values."""
    with pytest.raises(error, match=message):
        validate_coordinates(coordinates)


# Observation window validation


@pytest.mark.parametrize(
    "window",
    [box(0, 0, 4, 4), MultiPolygon([box(0, 0, 4, 4), box(6, 6, 8, 8)])],
    ids=["polygon", "multipolygon"],
)
def test_validate_window_returns_original_geometry(window):
    """Accept valid single-part and multipart windows and return the input."""
    assert validate_window(window) is window


@pytest.mark.parametrize(
    ("window", "error", "message"),
    [
        (Point(1, 1), TypeError, "Polygon or MultiPolygon"),
        (LineString([(0, 0), (1, 1)]), TypeError, "Polygon or MultiPolygon"),
        (
            MultiLineString([[(0, 0), (1, 1)], [(2, 0), (3, 1)]]),
            TypeError,
            "Polygon or MultiPolygon",
        ),
        (Polygon(), ValueError, "empty"),
        (MultiPolygon(), ValueError, "empty"),
        (Polygon([(0, 0), (1, 1), (0, 1), (1, 0)]), ValueError, "valid"),
        (MultiPolygon([box(0, 0, 2, 2), box(1, 1, 3, 3)]), ValueError, "valid"),
        (Polygon([(0, 0, 1), (2, 0, 1), (0, 2, 1)]), ValueError, "two-dimensional"),
        (
            MultiPolygon([Polygon([(0, 0, 1), (2, 0, 1), (0, 2, 1)])]),
            ValueError,
            "two-dimensional",
        ),
        pytest.param(
            Polygon(
                [
                    (500_000, 500_000),
                    (np.inf, 500_000),
                    (501_000, 501_000),
                ]
            ),
            ValueError,
            "window coordinates must be finite",
            id="nonfinite-vertex",
        ),
        pytest.param(
            box(0.0, 0.0, 1e155, 1e155),
            ValueError,
            "window must have finite, positive area",
            id="overflowing-area",
        ),
    ],
)
def test_validate_window_rejects_invalid_input(window, error, message):
    """Reject windows with unsupported types, invalid geometry, or nonfinite area."""
    with pytest.raises(error, match=message):
        validate_window(window)
