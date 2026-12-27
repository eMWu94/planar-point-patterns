"""Reusable sampling primitives for spatial point-process simulation."""

from __future__ import annotations

import numpy as np
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, Polygon

_MAX_STALLED_PROPOSALS = 1_000_000


def sample_uniform_rectangle(
    bounds: tuple[float, float, float, float],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample independent, uniformly distributed points within an
    axis-aligned rectangle.

    Parameters
    ----------
    bounds : tuple of float
        Rectangle bounds in the order (minx, miny, maxx, maxy).
    n : int
        Number of points to generate.
    rng : numpy.random.Generator
        Initialized random-number generator.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n, 2) containing sampled coordinates.

    Notes
    -----
    Input parameters are assumed to have been validated by the caller.
    """
    minx, miny, maxx, maxy = bounds

    return rng.uniform(
        low=(minx, miny),
        high=(maxx, maxy),
        size=(n, 2),
    )


def sample_uniform_window(
    window: Polygon | MultiPolygon,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample independent, uniformly distributed points within a window.

    Points are generated using rejection sampling within the
    axis-aligned bounding box of the entire window. Candidates on
    exterior and hole boundaries are accepted.

    Parameters
    ----------
    window : Polygon or MultiPolygon
        Valid planar sampling window with positive area.
    n : int
        Number of points to generate.
    rng : numpy.random.Generator
        Initialized random-number generator.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n, 2) containing sampled coordinates.

    Raises
    ------
    RuntimeError
        If consecutive batches accept no points and together reach the
        proposal limit.

    Notes
    -----
    Input parameters are assumed to have been validated by the caller.
    """
    coordinates = np.empty((n, 2), dtype=np.float64)

    if n == 0:
        return coordinates

    bounds = window.bounds
    filled = 0
    stalled_proposals = 0

    while filled < n:
        remaining = n - filled

        candidates = sample_uniform_rectangle(bounds, remaining, rng)

        mask = intersects_xy(
            window,
            candidates[:, 0],
            candidates[:, 1],
        )

        accepted = candidates[mask]
        count = len(accepted)

        if count == 0:
            stalled_proposals += len(candidates)
            if stalled_proposals >= _MAX_STALLED_PROPOSALS:
                raise RuntimeError(
                    f"Window sampling stalled after {stalled_proposals:,} proposals "
                    f"without an acceptance. {remaining:,} points still needed."
                )
            continue

        coordinates[filled : filled + count] = accepted
        filled += count
        stalled_proposals = 0

    return coordinates
