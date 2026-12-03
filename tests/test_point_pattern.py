"""Tests for PointPattern and its input validation."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

from planar_point_patterns import PointPattern, point_pattern


def test_pattern_owns_independent_read_only_coordinates():
    """Verify identity-based equality and independent, read-only coordinates."""
    source = np.array([[1.0, 1.0], [2.0, 2.0]])
    window = box(0, 0, 4, 4)
    pattern = PointPattern(source, window)
    assert pattern != PointPattern(source, window)
    assert pattern.window is window

    source[0] = 0
    writable_copy = pattern.to_numpy(copy=True)
    writable_copy[1] = 0

    assert len(pattern) == pattern.n_points == 2
    assert pattern.coordinates.dtype == np.float64
    np.testing.assert_array_equal(pattern.coordinates, [[1.0, 1.0], [2.0, 2.0]])
    with pytest.raises(ValueError, match="WRITEABLE"):
        pattern.coordinates.setflags(write=True)


def test_window_cannot_be_reassigned():
    """Verify that assigning a new window raises FrozenInstanceError."""
    pattern = PointPattern([[1, 1]], box(0, 0, 4, 4))
    with pytest.raises(FrozenInstanceError):
        pattern.window = box(0, 0, 5, 5)


def test_multipart_window_is_supported():
    """Allow a pattern to retain a window with disjoint polygons."""
    window = MultiPolygon([box(0, 0, 4, 4), box(6, 6, 8, 8)])
    pattern = PointPattern([[1, 1], [7, 7]], window)
    assert len(pattern) == 2
    assert pattern.window is window


def test_empty_pattern():
    """Allow zero points while preserving the (0, 2) coordinate shape."""
    pattern = PointPattern(np.empty((0, 2)), box(0, 0, 4, 4))
    assert len(pattern) == 0
    assert pattern.coordinates.shape == (0, 2)


def test_constructor_validates_coordinates():
    """Reject malformed coordinates through the public constructor."""
    with pytest.raises(ValueError, match="shape"):
        PointPattern([[1, 2, 3]], box(0, 0, 4, 4))


def test_constructor_validates_window():
    """Reject an empty window through the public constructor."""
    with pytest.raises(ValueError, match="empty"):
        PointPattern([[1, 1]], Polygon())


def test_from_validated_reuses_window_and_checks_coordinates(monkeypatch):
    """Reuse the validated window while still rejecting invalid coordinates."""
    window = PointPattern([[1, 1]], box(0, 0, 4, 4)).window

    def repeat_validation(*args, **kwargs):
        pytest.fail("The window has already been validated")

    monkeypatch.setattr(point_pattern, "validate_window", repeat_validation)
    pattern = PointPattern._from_validated([[1, 1]], window)

    assert pattern.window is window
    assert not pattern.coordinates.flags.writeable
    np.testing.assert_array_equal(pattern.coordinates, [[1.0, 1.0]])
    with pytest.raises(ValueError, match="shape"):
        PointPattern._from_validated([1, 1], window)
