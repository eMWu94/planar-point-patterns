"""Inhomogeneous Poisson point-process generator."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray
from shapely.geometry import MultiPolygon, Polygon

from ..._random import RNGInput, normalize_rng
from ..._validation import (
    CRSInput,
    RealScalar,
    SamplingStrategy,
    validate_coordinates,
    validate_crs,
    validate_nonnegative_real,
    validate_sampling_strategy,
    validate_window,
)
from ...point_pattern import PointPattern
from .homogeneous_poisson import _homogeneous_poisson

type _IntensityFunction = Callable[
    [NDArray[np.float64], NDArray[np.float64]], ArrayLike
]


def _inhomogeneous_poisson(
    window: Polygon | MultiPolygon,
    intensity: _IntensityFunction,
    max_intensity: float,
    mean_count: float,
    rng: np.random.Generator,
    *,
    sampling_strategy: SamplingStrategy = "auto",
) -> NDArray[np.float64]:
    """Independently thin homogeneous Poisson candidates by local intensity."""
    candidates = _homogeneous_poisson(
        window, mean_count, rng, sampling_strategy=sampling_strategy
    )
    if len(candidates) == 0:
        return candidates

    candidates.setflags(write=False)
    values = intensity(candidates[:, 0], candidates[:, 1])

    if np.ma.is_masked(values):
        raise ValueError("intensity must not return masked values.")

    rates = np.asarray(values)
    if rates.shape != (len(candidates),):
        raise ValueError("intensity must return one value per candidate.")
    if rates.dtype.kind not in {"i", "u", "f"}:
        raise TypeError("intensity must return real integer or floating-point values.")
    if (rates < 0).any():
        raise ValueError("intensity must return nonnegative values.")

    with np.errstate(over="ignore"):
        rates = rates.astype(np.float64, copy=False)
    if not np.isfinite(rates).all():
        raise ValueError("intensity must return values that are finite in float64.")

    observed_max = rates.max()
    if observed_max > max_intensity:
        raise ValueError(
            f"Sampled intensity {observed_max} exceeds max_intensity {max_intensity}."
        )

    keep = rng.random(len(candidates)) < rates / max_intensity
    return candidates[keep]


def inhomogeneous_poisson(
    window: Polygon | MultiPolygon,
    intensity: _IntensityFunction,
    *,
    max_intensity: RealScalar,
    crs: CRSInput = None,
    rng: RNGInput = None,
    sampling_strategy: SamplingStrategy = "auto",
) -> PointPattern:
    """Generate an inhomogeneous Poisson point pattern by thinning.

    Parameters
    ----------
    window : Polygon or MultiPolygon
        Planar observation window, including its boundary.
    intensity : callable
        Deterministic vectorized function ``intensity(x, y)``. It receives
        two read-only, one-dimensional coordinate arrays and returns one
        finite, nonnegative rate per point in points per square coordinate
        unit. Rates are normalized to float64.
    max_intensity : float or int
        Finite, nonnegative upper bound valid throughout the window, in
        the same units as ``intensity``. Zero declares an identically
        zero intensity and produces an empty pattern.
    crs : CRSInput, optional
        Two-dimensional Cartesian coordinate reference system shared by the
        window and generated coordinates.
    rng : RNGInput, optional
        Random-number configuration.
    sampling_strategy : {"auto", "single_bbox", "component_bboxes"}, optional
        For uniform candidates in multipart windows, choose by estimated
        acceptance rate, use one box for the entire window, or use one box
        per polygon, respectively. A single polygon uses its own bounding box.

    Returns
    -------
    PointPattern
        Generated realization with the observation window and optional CRS.

    Raises
    ------
    TypeError
        If an input or a returned intensity has an unsupported type.
    ValueError
        If an input or returned intensity is invalid, an evaluated rate
        exceeds the bound, or the candidate mean is outside NumPy's
        supported Poisson range.
    RuntimeError
        If the window sampler reaches its proposal limit without progress.

    Notes
    -----
    The upper bound is checked at sampled locations only. The intensity
    function is called only when there are candidates to evaluate.
    """
    if not callable(intensity):
        raise TypeError("intensity must be callable.")
    maximum = validate_nonnegative_real(max_intensity, name="max_intensity")
    validate_sampling_strategy(sampling_strategy)
    validated_crs = validate_crs(crs)
    validated_window = validate_window(window)
    mean_count = maximum * validated_window.area
    if not isfinite(mean_count):
        raise ValueError("max_intensity * window.area must be finite.")

    generator = normalize_rng(rng)
    coordinates = _inhomogeneous_poisson(
        validated_window,
        intensity,
        maximum,
        mean_count,
        generator,
        sampling_strategy=sampling_strategy,
    )
    validated_coordinates = validate_coordinates(coordinates)
    return PointPattern._from_validated(
        validated_coordinates,
        validated_window,
        crs=validated_crs,
    )
