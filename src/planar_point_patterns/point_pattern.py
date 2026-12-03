"""The common result of a planar point pattern generator."""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from shapely.geometry.base import BaseGeometry

from ._validation import SupportedWindow, validate_coordinates, validate_window


@dataclass(frozen=True, eq=False)
class PointPattern:
    """Store planar point coordinates and their observation window.

    The constructor validates the coordinates and window, then stores an
    independent snapshot of the coordinates.

    Parameters
    ----------
    coordinates : ArrayLike
        Point locations as x/y pairs with shape ``(n, 2)``. Use an array
        of shape ``(0, 2)`` for an empty pattern.
    window : BaseGeometry
        Shapely ``Polygon`` or ``MultiPolygon`` defining the observation area.

    Attributes
    ----------
    coordinates : numpy.ndarray
        Read-only ``float64`` array with one x/y pair per row.
    window : Polygon or MultiPolygon
        The validated observation window.
    n_points : int
        Number of points in the pattern.
    """

    _coordinate_data: bytes = field(repr=False)
    window: SupportedWindow

    def __init__(self, coordinates: ArrayLike, window: BaseGeometry) -> None:
        """Validate the inputs and initialize the pattern."""
        self._initialize(coordinates, validate_window(window))

    @classmethod
    def _from_validated(cls, coordinates: ArrayLike, window: SupportedWindow) -> Self:
        """Construct a pattern from a window that has already been validated.

        Validate the coordinates before storing them.

        Parameters
        ----------
        coordinates : ArrayLike
            Point locations as x/y pairs with shape ``(n, 2)``.
        window : Polygon or MultiPolygon
            Observation window previously checked by ``validate_window()``.

        Returns
        -------
        PointPattern
            A new pattern with an independent, read-only coordinate snapshot.
        """
        pattern = object.__new__(cls)
        pattern._initialize(coordinates, window)
        return pattern

    def _initialize(self, coordinates: ArrayLike, window: SupportedWindow) -> None:
        """Validate the coordinates and store the data on a new instance."""
        points = validate_coordinates(coordinates)

        object.__setattr__(self, "_coordinate_data", points.tobytes())
        object.__setattr__(self, "window", window)

    @property
    def coordinates(self) -> NDArray[np.float64]:
        """Return a read-only float64 view with shape (n, 2)."""
        return np.frombuffer(self._coordinate_data, dtype=np.float64).reshape(-1, 2)

    @property
    def n_points(self) -> int:
        """Return the number of points in the pattern."""
        return self.coordinates.shape[0]

    def __len__(self) -> int:
        """Return the number of points in the pattern."""
        return self.n_points

    def to_numpy(self, *, copy: bool = False) -> NDArray[np.float64]:
        """Return the point coordinates as a NumPy array.

        Parameters
        ----------
        copy : bool, default=False
            If ``True``, return an independent, writable copy.

        Returns
        -------
        numpy.ndarray
            A ``float64`` array of shape ``(n, 2)``. With ``copy=False``,
            the result is a read-only view.
        """
        coordinates = self.coordinates
        return coordinates.copy() if copy else coordinates
