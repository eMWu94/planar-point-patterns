"""Homogeneous Poisson point-process generator."""

from __future__ import annotations

from math import isfinite

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon

from ..._random import RNGInput, normalize_rng
from ..._validation import CRSInput, validate_coordinates, validate_crs, validate_window
from ...point_pattern import PointPattern
from .._sampling_primitives import sample_uniform_window


def _homogeneous_poisson(
    window: Polygon | MultiPolygon,
    mean_count: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw a Poisson count and sample that many points uniformly in the window."""
    n = rng.poisson(mean_count)
    return sample_uniform_window(window, n, rng)


def homogeneous_poisson(
    window: Polygon | MultiPolygon,
    intensity: float | int | np.floating | np.integer,
    *,
    crs: CRSInput = None,
    rng: RNGInput = None,
) -> PointPattern:
    """Generate a realization of a homogeneous Poisson point process.

    The point count is Poisson distributed with mean ``intensity * window.area``.
    Given the count, point locations are independent and uniform in the window.

    Parameters
    ----------
    window : Polygon or MultiPolygon
        Planar observation window.
    intensity : float or int
        Finite, nonnegative expected number of points per square coordinate
        unit. Zero produces an empty pattern.
    crs : CRSInput, optional
        Two-dimensional Cartesian coordinate reference system shared by the
        window and generated coordinates.
    rng : RNGInput, optional
        Random-number configuration.

    Returns
    -------
    PointPattern
        Generated realization with the observation window and optional CRS.

    Raises
    ------
    TypeError
        If an input has an unsupported type.
    ValueError
        If an input is invalid, the expected count is nonfinite, or the
        expected count exceeds NumPy's supported Poisson range.
    """
    if isinstance(intensity, (bool, np.bool_, np.timedelta64)) or not isinstance(
        intensity, (float, int, np.floating, np.integer)
    ):
        raise TypeError("intensity must be a real integer or floating-point value.")

    if intensity < 0:
        raise ValueError("intensity must be finite and nonnegative.")

    try:
        rate = float(intensity)
    except OverflowError as exc:
        raise ValueError("intensity must be finite as a float.") from exc
    if not isfinite(rate):
        raise ValueError("intensity must be finite and nonnegative.")

    validated_crs = validate_crs(crs)
    validated_window = validate_window(window)
    mean_count = rate * validated_window.area
    if not isfinite(mean_count):
        raise ValueError("intensity * window.area must be finite.")

    generator = normalize_rng(rng)
    coordinates = _homogeneous_poisson(validated_window, mean_count, generator)
    validated_coordinates = validate_coordinates(coordinates)
    return PointPattern._from_validated(
        validated_coordinates,
        validated_window,
        crs=validated_crs,
    )
