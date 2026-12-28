"""Shared validation for generators and point-pattern results."""

from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pyproj import CRS
from pyproj.exceptions import CRSError
from shapely import (
    get_coordinate_dimension,
    get_coordinates,
    intersects_xy,
    is_valid_reason,
)
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

type SupportedWindow = Polygon | MultiPolygon
type CRSInput = CRS | str | int | np.integer | None
type RealScalar = float | int | np.floating | np.integer


def validate_nonnegative_real(value: RealScalar, *, name: str) -> float:
    """Normalize a finite, nonnegative real scalar to a Python float."""
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (float, int, np.floating, np.integer)
    ):
        raise TypeError(f"{name} must be a real integer or floating-point value.")
    if value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")

    try:
        normalized = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite as a float.") from exc
    if not isfinite(normalized):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return normalized


def validate_window(window: BaseGeometry) -> SupportedWindow:
    """Validate a planar observation window.

    Require a nonempty Shapely ``Polygon`` or ``MultiPolygon`` with finite
    two-dimensional vertices, valid topology, and finite, positive area.

    Parameters
    ----------
    window : BaseGeometry
        Shapely geometry defining the area in which the points are observed
        or simulated.

    Returns
    -------
    Polygon or MultiPolygon
        The original window geometry after validation.
    """
    if not isinstance(window, (Polygon, MultiPolygon)):
        raise TypeError("window must be a Shapely Polygon or MultiPolygon")
    if window.is_empty:
        raise ValueError("window must not be empty")
    if get_coordinate_dimension(window) != 2:
        raise ValueError("window must have two-dimensional coordinates")
    if not np.isfinite(get_coordinates(window)).all():
        raise ValueError("window coordinates must be finite")
    if not window.is_valid:
        raise ValueError(f"window must be valid: {is_valid_reason(window)}")

    area = window.area
    if not isfinite(area) or area <= 0:
        raise ValueError("window must have finite, positive area")
    return window


def validate_coordinates(coordinates: ArrayLike) -> NDArray[np.float64]:
    """Validate and normalize planar point coordinates.

    Require an array of shape ``(n, 2)`` with a signed integer, unsigned
    integer, or floating-point dtype. Reject masked values and require all
    coordinates to be finite after conversion to ``float64``. Shape
    ``(0, 2)`` is valid for an empty pattern.

    Parameters
    ----------
    coordinates : ArrayLike
        Point locations supplied as a NumPy array or a sequence of x/y pairs,
        for example ``[(1.0, 2.0), (3.0, 4.0)]``. Each row represents one point.

    Returns
    -------
    numpy.ndarray
        A ``float64`` array of shape ``(n, 2)``. The returned array may share
        memory with the input.
    """
    if np.ma.is_masked(coordinates):
        raise ValueError("coordinates must not contain masked values")
    try:
        array = np.asarray(coordinates)
    except ValueError as error:
        raise ValueError("coordinates must have shape (n, 2)") from error

    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("coordinates must have shape (n, 2)")
    if array.dtype.kind not in {"i", "u", "f"}:
        raise TypeError("coordinates must be real integers or floating-point values")
    with np.errstate(over="ignore"):
        array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("coordinates must be finite in float64")
    return array


def validate_coordinates_in_window(
    coordinates: NDArray[np.float64],
    window: SupportedWindow,
) -> None:
    """Check that prevalidated coordinates are covered by a validated window.

    Exterior and hole boundaries are included.

    Raises
    ------
    ValueError
        If any point is outside the window or strictly inside a hole.
    """
    covered = intersects_xy(window, coordinates[:, 0], coordinates[:, 1])
    if not covered.all():
        raise ValueError("All points must lie within or on the boundary of the window.")


def validate_crs(crs: CRSInput = None) -> CRS | None:
    """
    Validate and normalize a coordinate reference system.

    Parameters
    ----------
    crs : CRSInput, optional
        Coordinate reference system specified as a pyproj CRS object,
        a string, an integer EPSG code, or None.

    Returns
    -------
    pyproj.CRS or None
        Normalized two-dimensional Cartesian coordinate reference
        system, or None if no CRS is specified.

    Raises
    ------
    TypeError
        If crs has an unsupported input type.
    ValueError
        If crs is invalid or does not represent a supported
        two-dimensional Cartesian coordinate reference system.

    Notes
    -----
    For a bound CRS, validate the source coordinate system and retain
    the binding in the returned CRS.
    """
    if crs is None:
        return None

    if isinstance(crs, (bool, np.bool_)):
        raise TypeError("crs must not be a boolean.")

    if not isinstance(crs, (CRS, str, int, np.integer)):
        raise TypeError("crs must be None, a string, an integer, or a pyproj CRS.")

    if isinstance(crs, np.integer):
        crs = int(crs)

    try:
        normalized = CRS.from_user_input(crs)
    except CRSError as exc:
        raise ValueError("Invalid coordinate reference system.") from exc

    spatial_crs = normalized.source_crs if normalized.is_bound else normalized
    if spatial_crs is None or not (
        spatial_crs.is_projected or spatial_crs.is_engineering
    ):
        raise ValueError(
            "crs must be a projected or engineering coordinate reference system."
        )

    coordinate_system = spatial_crs.coordinate_system

    if (
        coordinate_system is None
        or coordinate_system.name.lower() != "cartesian"
        or len(spatial_crs.axis_info) != 2
    ):
        raise ValueError("crs must have a two-dimensional Cartesian coordinate system.")

    return normalized
