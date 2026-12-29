"""Uniform binomial point-process generator."""

from __future__ import annotations

import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from ..._random import RNGInput, normalize_rng
from ..._validation import (
    CRSInput,
    SamplingStrategy,
    validate_coordinates,
    validate_crs,
    validate_sampling_strategy,
    validate_window,
)
from ...point_pattern import PointPattern
from .._sampling_primitives import sample_uniform_window


def _binomial(
    window: Polygon | MultiPolygon,
    n: int,
    rng: np.random.Generator,
    *,
    sampling_strategy: SamplingStrategy = "auto",
) -> np.ndarray:
    """
    Simulate a uniform binomial point process.

    Parameters
    ----------
    window : Polygon or MultiPolygon
        Valid planar sampling window.
    n : int
        Number of points in the realization.
    rng : numpy.random.Generator
        Initialized random-number generator.
    sampling_strategy : SamplingStrategy, optional
        Strategy used to sample uniform points in the window.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n, 2) containing sampled coordinates.

    Notes
    -----
    Input parameters are assumed to have been validated by the caller.
    """
    return sample_uniform_window(window, n, rng, sampling_strategy=sampling_strategy)


def binomial(
    window: Polygon | MultiPolygon,
    n: int | np.integer,
    *,
    crs: CRSInput = None,
    rng: RNGInput = None,
    sampling_strategy: SamplingStrategy = "auto",
) -> PointPattern:
    """
    Generate a realization of a uniform binomial point process.

    The process consists of a fixed number of independent points
    uniformly distributed within the specified observation window.

    Parameters
    ----------
    window : Polygon or MultiPolygon
        Planar observation window, including its boundary.
    n : int
        Non-negative number of points to generate.
    crs : CRSInput, optional
        Two-dimensional Cartesian coordinate reference system shared by
        the window and generated coordinates.
    rng : RNGInput, optional
        Random-number configuration.
    sampling_strategy : {"auto", "single_bbox", "component_bboxes"}, optional
        For multipart windows, choose by estimated acceptance rate, use one
        box for the entire window, or use one box per polygon, respectively.
        A single polygon always uses its own bounding box.

    Returns
    -------
    PointPattern
        Generated realization of the uniform binomial point process.

    Raises
    ------
    TypeError
        If an input has an unsupported type.
    ValueError
        If n is negative or a supplied window, CRS, seed, or strategy is invalid.
    RuntimeError
        If the window sampler reaches its proposal limit without progress.
    """
    if isinstance(n, (bool, np.bool_)):
        raise TypeError("n must not be a boolean.")

    if isinstance(n, np.timedelta64) or not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer.")

    if n < 0:
        raise ValueError("n must be non-negative.")

    validate_sampling_strategy(sampling_strategy)
    validated_crs = validate_crs(crs)
    validated_window = validate_window(window)
    generator = normalize_rng(rng)

    coordinates = _binomial(
        validated_window, int(n), generator, sampling_strategy=sampling_strategy
    )
    validated_coordinates = validate_coordinates(coordinates)

    return PointPattern._from_validated(
        validated_coordinates,
        validated_window,
        crs=validated_crs,
    )
