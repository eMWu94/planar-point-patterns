"""Tests for PointPattern and its input validation."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from pyproj import CRS
from shapely.geometry import MultiPolygon, Polygon, box

from planar_point_patterns import PointPattern, point_pattern


@pytest.fixture
def projected_data():
    """Provide point coordinates and a 1 km² observation window."""
    coordinates = np.array(
        [
            [500_200.0, 500_300.0],
            [500_700.0, 500_800.0],
        ]
    )

    window = box(
        500_000.0,
        500_000.0,
        501_000.0,
        501_000.0,
    )

    return coordinates, window


def test_pattern_owns_independent_read_only_coordinates(projected_data):
    """Verify identity-based equality and independent, read-only coordinates."""
    source, window = projected_data
    expected = source.copy()
    pattern = PointPattern(source, window)

    assert pattern != PointPattern(source, window)
    assert pattern.window is window

    source[0] = [500_400.0, 500_500.0]
    writable_copy = pattern.to_numpy(copy=True)
    writable_copy[1] = [500_600.0, 500_900.0]

    assert len(pattern) == pattern.n_points == 2
    assert pattern.coordinates.dtype == np.float64
    np.testing.assert_array_equal(pattern.coordinates, expected)

    with pytest.raises(ValueError, match="WRITEABLE"):
        pattern.coordinates.setflags(write=True)


def test_window_cannot_be_reassigned(projected_data):
    """Verify that assigning a new window raises FrozenInstanceError."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window)

    with pytest.raises(FrozenInstanceError):
        pattern.window = box(
            500_000.0,
            500_000.0,
            502_000.0,
            502_000.0,
        )


def test_multipart_window_is_supported():
    """Allow a pattern to retain a window with disjoint polygons."""
    window = MultiPolygon(
        [
            box(500_000.0, 500_000.0, 501_000.0, 501_000.0),
            box(502_000.0, 502_000.0, 503_000.0, 503_000.0),
        ]
    )

    coordinates = np.array(
        [
            [500_200.0, 500_300.0],
            [502_700.0, 502_800.0],
        ]
    )

    pattern = PointPattern(coordinates, window)

    assert len(pattern) == 2
    assert pattern.window is window
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


def test_empty_pattern(projected_data):
    """Allow zero points while preserving the (0, 2) coordinate shape."""
    _, window = projected_data
    pattern = PointPattern(np.empty((0, 2)), window)

    assert len(pattern) == 0
    assert pattern.coordinates.shape == (0, 2)
    assert pattern.coordinates.dtype == np.float64


def test_pattern_negative_coordinates():
    """Verify support for large negative and mixed-sign coordinates."""
    coordinates = np.array(
        [
            [-500_800.0, -500_700.0],
            [-500_200.0, 500_300.0],
            [500_200.0, -500_300.0],
            [500_700.0, 500_800.0],
            [0.0, 0.0],
        ]
    )

    window = box(
        -501_000.0,
        -501_000.0,
        501_000.0,
        501_000.0,
    )

    pattern = PointPattern(coordinates, window)

    assert len(pattern) == 5
    assert pattern.window is window
    assert pattern.crs is None
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


def test_constructor_validates_coordinates(projected_data):
    """Reject malformed coordinates through the public constructor."""
    _, window = projected_data

    coordinates = np.array(
        [
            [500_200.0, 500_300.0, 1_000.0],
        ]
    )

    with pytest.raises(ValueError, match="shape"):
        PointPattern(coordinates, window)


def test_constructor_validates_window(projected_data):
    """Reject an empty window through the public constructor."""
    coordinates, _ = projected_data

    with pytest.raises(ValueError, match="empty"):
        PointPattern(coordinates, Polygon())


def test_from_validated_reuses_window_and_checks_coordinates(
    projected_data, monkeypatch
):
    """Reuse the validated window while still rejecting invalid coordinates."""
    coordinates, window = projected_data
    window = PointPattern(coordinates, window).window

    def repeat_validation(*args, **kwargs):
        pytest.fail("The window has already been validated")

    monkeypatch.setattr(point_pattern, "validate_window", repeat_validation)
    pattern = PointPattern._from_validated(coordinates, window)

    assert pattern.window is window
    assert not pattern.coordinates.flags.writeable
    np.testing.assert_array_equal(pattern.coordinates, coordinates)

    with pytest.raises(ValueError, match="shape"):
        PointPattern._from_validated([500_200.0, 500_300.0], window)


def test_pattern_without_crs(projected_data):
    """Verify that a point pattern can be created without a CRS."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window)

    assert pattern.crs is None


@pytest.mark.parametrize(
    "crs",
    [
        2180,
        np.int32(2180),
        np.int64(2180),
        "EPSG:2180",
        CRS.from_epsg(2180),
    ],
)
def test_pattern_crs_normalization(projected_data, crs):
    """Normalize supported CRS inputs without modifying spatial data."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window, crs=crs)

    assert isinstance(pattern.crs, CRS)
    assert pattern.crs == CRS.from_epsg(2180)
    assert pattern.window is window
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


def test_pattern_crs_none(projected_data):
    """Verify that None is accepted as an explicit CRS input."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window, crs=None)

    assert pattern.crs is None


def test_pattern_crs_cannot_be_reassigned(projected_data):
    """Verify that assigning a new CRS raises FrozenInstanceError."""
    coordinates, window = projected_data
    pattern = PointPattern(coordinates, window, crs=2180)

    with pytest.raises(FrozenInstanceError):
        pattern.crs = CRS.from_epsg(3857)


@pytest.mark.parametrize(
    "crs",
    [
        "EPSG:4326",
        "EPSG:4978",
        "EPSG:5703",
        "EPSG:7405",
    ],
    ids=[
        "geographic",
        "geocentric",
        "vertical",
        "compound",
    ],
)
def test_pattern_unsupported_crs(projected_data, crs):
    """Reject coordinate reference systems unsuitable for planar patterns."""
    coordinates, window = projected_data

    with pytest.raises(ValueError):
        PointPattern(coordinates, window, crs=crs)


@pytest.mark.parametrize("crs", ["invalid-crs", "EPSG:999999"])
def test_pattern_invalid_crs(projected_data, crs):
    """Verify that invalid CRS definitions raise ValueError."""
    coordinates, window = projected_data

    with pytest.raises(ValueError):
        PointPattern(coordinates, window, crs=crs)


@pytest.mark.parametrize(
    "crs",
    [
        True,
        False,
        np.bool_(True),
        2180.0,
        [2180],
    ],
)
def test_pattern_invalid_crs_type(projected_data, crs):
    """Verify that unsupported CRS input types raise TypeError."""
    coordinates, window = projected_data

    with pytest.raises(TypeError):
        PointPattern(coordinates, window, crs=crs)


def test_from_validated_with_crs(projected_data):
    """Verify CRS normalization when using the internal constructor."""
    coordinates, window = projected_data

    pattern = PointPattern._from_validated(
        coordinates,
        window,
        crs=2180,
    )

    assert isinstance(pattern.crs, CRS)
    assert pattern.crs == CRS.from_epsg(2180)
    assert pattern.window is window
    np.testing.assert_array_equal(pattern.coordinates, coordinates)


def test_from_validated_rejects_geographic_crs(projected_data):
    """Verify that the internal constructor still validates the CRS."""
    coordinates, window = projected_data

    with pytest.raises(ValueError):
        PointPattern._from_validated(
            coordinates,
            window,
            crs=4326,
        )
