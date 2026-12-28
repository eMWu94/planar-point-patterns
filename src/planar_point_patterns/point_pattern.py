"""Common data container for planar point patterns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

import geopandas as gpd
import numpy as np
import pointpats
from numpy.typing import NDArray
from pyproj import CRS
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from ._validation import (
    CRSInput,
    SupportedWindow,
    validate_coordinates,
    validate_coordinates_in_window,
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
    coordinates : numpy.ndarray, list, or None
        Unmasked numeric array of shape (n, 2) or a list of two-item
        lists or tuples. Coordinates must be finite real numbers. Each
        point must lie in the window or on its exterior or hole boundaries.
        Pass None or an array of shape (0, 2) for an empty pattern.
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
        coordinates: np.ndarray | list | None,
        window: BaseGeometry,
        *,
        crs: CRSInput = None,
    ) -> None:
        """Initialize a point pattern from user-provided data."""
        validated_crs = validate_crs(crs)
        validated_window = validate_window(window)

        if coordinates is None:
            coordinates = np.empty((0, 2), dtype=np.float64)

        validated_coordinates = validate_coordinates(coordinates)
        validate_coordinates_in_window(validated_coordinates, validated_window)

        self._initialize(
            validated_coordinates,
            validated_window,
            crs=validated_crs,
        )

    @classmethod
    def _from_validated(
        cls,
        coordinates: NDArray[np.float64],
        window: SupportedWindow,
        *,
        crs: CRS | None = None,
    ) -> Self:
        """Construct a point pattern from fully validated inputs."""
        pattern = cls.__new__(cls)
        pattern._initialize(coordinates, window, crs=crs)
        return pattern

    def _initialize(
        self,
        coordinates: NDArray[np.float64],
        window: SupportedWindow,
        *,
        crs: CRS | None,
    ) -> None:
        """Store the validated point-pattern data."""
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

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """
        Export the point pattern to a GeoPandas GeoDataFrame.

        Returns
        -------
        geopandas.GeoDataFrame
            GeoDataFrame containing point geometries and the coordinate
            reference system of the point pattern.

        Notes
        -----
        The observation window is not included in the exported object.
        """
        coordinates = self.coordinates

        return gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(
                coordinates[:, 0],
                coordinates[:, 1],
            ),
            crs=self.crs,
        )

    def to_pointpats(self) -> pointpats.PointPattern:
        """
        Export the point pattern to a PySAL PointPattern.

        Returns
        -------
        pointpats.PointPattern
            Point pattern containing independent point coordinates
            and the observation window.

        Raises
        ------
        ValueError
            If the observation window contains polygon components
            located within holes of other components.

        Notes
        -----
        The window's geometry interface preserves each polygon's holes.

        The coordinate reference system is not retained because
        pointpats.PointPattern does not provide native CRS support.
        """
        if isinstance(self.window, MultiPolygon):
            polygons = list(self.window.geoms)
        else:
            polygons = [self.window]

        parts = []
        holes = []

        for polygon in polygons:
            parts.append(list(polygon.exterior.coords))

            for interior in polygon.interiors:
                hole = Polygon(interior)

                if any(
                    hole.intersection(other).area > 0
                    for other in polygons
                    if other is not polygon
                ):
                    raise ValueError(
                        "PySAL export does not support polygon components "
                        "located within holes of other components."
                    )

                holes.append(list(interior.coords))

        window = _PointpatsWindow(parts=parts, holes=holes, geometry=self.window)

        return pointpats.PointPattern(
            self.to_numpy(copy=True),
            window=window,
        )


class _PointpatsWindow(pointpats.Window):
    """Keep hole ownership in the geometry interface for a PySAL window."""

    def __init__(
        self,
        parts: list[list[tuple[float, float]]],
        holes: list[list[tuple[float, float]]],
        *,
        geometry: SupportedWindow,
    ) -> None:
        super().__init__(parts, holes=holes)
        self._source_window = geometry

    @property
    def __geo_interface__(self) -> dict:
        """Return the original geometry's polygon and hole structure."""
        return self._source_window.__geo_interface__
