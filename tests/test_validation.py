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


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([[1, 2], [3, 4]], id="list-rows"),
        pytest.param([(1, 2), (3, 4)], id="tuple-rows"),
        pytest.param(np.array([[1, 2], [3, 4]]), id="numeric-array"),
    ],
)
def test_validate_coordinates_converts_to_float64(values):
    """Convert supported pairs to float64 while preserving their values."""
    coordinates = validate_coordinates(values)
    assert coordinates.dtype == np.float64
    np.testing.assert_array_equal(coordinates, [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize(
    ("coordinates", "error", "message"),
    [
        pytest.param([], ValueError, "shape", id="empty-list"),
        ([[1, 2], [3]], ValueError, "shape"),
        ([[1, 2, 3]], ValueError, "shape"),
        pytest.param(((1, 2),), TypeError, "NumPy array or a list", id="tuple-input"),
        pytest.param(
            [np.array([1, 2])], ValueError, "list or tuple rows", id="array-row"
        ),
        (np.array([[1 + 2j, 3 + 4j]]), TypeError, "integers or floating-point values"),
        ([["1", "2"]], TypeError, "integers or floating-point values"),
        ([[True, False]], TypeError, "integers or floating-point values"),
        pytest.param(
            [[True, 2]], TypeError, "integers or floating-point", id="mixed-bool"
        ),
        ([[np.inf, 2]], ValueError, "finite"),
        pytest.param(np.array([[np.nan, 2]]), ValueError, "finite", id="nan-array"),
        pytest.param([[None, 2]], ValueError, "missing", id="missing-coordinate"),
        (np.ma.array([[1, 2]], mask=[[False, True]]), ValueError, "masked"),
        pytest.param(
            np.ma.array([[1, 2]], mask=False), ValueError, "masked", id="all-false-mask"
        ),
        pytest.param(
            [np.ma.array([1, 2], mask=[False, True])],
            ValueError,
            "masked",
            id="masked-row",
        ),
        pytest.param([[1, np.ma.masked]], ValueError, "masked", id="masked-coordinate"),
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
