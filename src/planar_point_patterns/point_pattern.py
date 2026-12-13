"""Common data container for planar point patterns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from ._validation import (
    CRSInput,
    SupportedWindow,
    validate_coordinates,
    validate_crs,
    validate_window,
)


# Use a frozen dataclass to prevent attribute reassignment.
# Disable generated equality to preserve identity-based equality.
@dataclass(frozen=True, eq=False)
class PointPattern:
    """
    Representation of a planar point pattern within an observation window.

    Parameters
    ----------
    coordinates : array-like
        Point coordinates of shape (n, 2).
    window : Polygon or MultiPolygon
        Planar observation window.
    crs : CRSInput, optional
        Coordinate reference system shared by the point coordinates
        and observation window. If None, the coordinates are treated
        as belonging to an unspecified Cartesian coordinate system.

    Attributes
    ----------
    coordinates : numpy.ndarray
        Read-only Float64 array of shape (n, 2).
    window : Polygon or MultiPolygon
        Planar observation window.
    crs : pyproj.CRS or None
        Coordinate reference system of the point pattern.
    n_points : int
        Number of points in the pattern.

    Notes
    -----
    Coordinates are stored independently of the input array in an
    immutable byte representation. PointPattern instances use
    identity-based equality.
    """

    _coordinate_data: bytes = field(repr=False)
    window: SupportedWindow
    crs: CRS | None

    def __init__(
        self,
        coordinates: ArrayLike,
        window: BaseGeometry,
        *,
        crs: CRSInput = None,
    ) -> None:
        """Initialize a point pattern from user-provided data."""
        window = validate_window(window)

        self._initialize(coordinates, window, crs=crs)

    @classmethod
    def _from_validated(
        cls,
        coordinates: ArrayLike,
        window: SupportedWindow,
        *,
        crs: CRSInput = None,
    ) -> Self:
        """
        Construct a point pattern using an already validated window.

        Coordinates and coordinate reference system are still validated.
        """
        pattern = cls.__new__(cls)

        pattern._initialize(coordinates, window, crs=crs)

        return pattern

    def _initialize(
        self,
        coordinates: ArrayLike,
        window: SupportedWindow,
        *,
        crs: CRSInput = None,
    ) -> None:
        """Validate and store the internal point-pattern data."""
        coordinates = validate_coordinates(coordinates)
        crs = validate_crs(crs)

        object.__setattr__(self, "_coordinate_data", coordinates.tobytes())
        object.__setattr__(self, "window", window)
        object.__setattr__(self, "crs", crs)

    @property
    def coordinates(self) -> NDArray[np.float64]:
        """Return the point coordinates as a read-only NumPy array."""
        return np.frombuffer(self._coordinate_data, dtype=np.float64).reshape(-1, 2)

    @property
    def n_points(self) -> int:
        """Return the number of points in the pattern."""
        return self.coordinates.shape[0]

    def __len__(self) -> int:
        """Return the number of points in the pattern."""
        return self.n_points

    def to_numpy(
        self,
        *,
        copy: bool = False,
    ) -> NDArray[np.float64]:
        """
        Return point coordinates as a NumPy array.

        Parameters
        ----------
        copy : bool, default False
            If True, return an independent, writable copy.
            Otherwise, return a read-only array.

        Returns
        -------
        numpy.ndarray
            Float64 array of shape (n, 2).
        """
        if copy:
            return self.coordinates.copy()

        return self.coordinates
