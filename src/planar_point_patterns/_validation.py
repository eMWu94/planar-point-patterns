"""Shared validation for generators and point-pattern results."""

from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray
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
type SamplingStrategy = Literal["auto", "single_bbox", "component_bboxes"]


def validate_sampling_strategy(sampling_strategy: SamplingStrategy) -> None:
    """Check that the requested sampling strategy is supported."""
    if not isinstance(sampling_strategy, str):
        raise TypeError("sampling_strategy must be a string.")
    if sampling_strategy not in ("auto", "single_bbox", "component_bboxes"):
        raise ValueError(
            "sampling_strategy must be 'auto', 'single_bbox', or 'component_bboxes'."
        )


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


def validate_coordinates(coordinates: np.ndarray | list) -> NDArray[np.float64]:
    """Validate and normalize planar point coordinates.

    Require complete coordinates of shape ``(n, 2)``. Array dtypes must
    be signed integer, unsigned integer, or floating-point. All coordinates
    must be finite after conversion to ``float64``. An array of shape
    ``(0, 2)`` represents an empty pattern.

    Parameters
    ----------
    coordinates : numpy.ndarray or list
        Unmasked NumPy array or list of two-item lists or tuples giving x/y
        coordinates.

    Returns
    -------
    numpy.ndarray
        A ``float64`` array of shape ``(n, 2)``. The returned array may share
        memory with the input.
    """
    if isinstance(coordinates, np.ma.MaskedArray):
        raise ValueError("coordinates must not contain masked values")
    if isinstance(coordinates, list):
        _validate_coordinate_rows(coordinates)
    elif not isinstance(coordinates, np.ndarray):
        raise TypeError(
            "coordinates must be a NumPy array or a list of coordinate pairs"
        )

    array = np.asarray(coordinates)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("coordinates must have shape (n, 2)")
    if array.dtype.kind not in {"i", "u", "f"}:
        raise TypeError("coordinates must be real integers or floating-point values")
    with np.errstate(over="ignore"):
        array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("coordinates must be finite in float64")
    return array


def _validate_coordinate_rows(coordinates: list) -> None:
    """Validate list rows and their values before conversion to an array."""
    for row in coordinates:
        if isinstance(row, np.ma.MaskedArray):
            raise ValueError("coordinates must not contain masked values")
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError(
                "coordinates must have shape (n, 2) with list or tuple rows"
            )

        for value in row:
            if value is None or isinstance(value, np.ma.MaskedArray):
                raise ValueError(
                    "coordinates must not contain missing or masked values"
                )
            if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    "coordinates must be real integers or floating-point values"
                )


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

    if isinstance(crs, np.timedelta64) or not isinstance(
        crs, (CRS, str, int, np.integer)
    ):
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
