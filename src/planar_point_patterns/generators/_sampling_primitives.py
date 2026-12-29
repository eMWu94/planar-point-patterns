"""Reusable sampling primitives for spatial point-process simulation."""

from __future__ import annotations

import numpy as np
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, Polygon

from .._validation import SamplingStrategy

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
    *,
    sampling_strategy: SamplingStrategy = "auto",
) -> np.ndarray:
    """
    Sample independent, uniformly distributed points within a window.

    Points are generated using axis-aligned bounding-box rejection sampling.
    When using component boxes, each requested point is assigned to a
    component with probability proportional to its area. Candidates on
    exterior and hole boundaries are accepted.

    Parameters
    ----------
    window : Polygon or MultiPolygon
        Valid planar sampling window with positive area.
    n : int
        Number of points to generate.
    rng : numpy.random.Generator
        Initialized random-number generator.
    sampling_strategy : {"auto", "single_bbox", "component_bboxes"}, optional
        For multipart windows, choose by estimated acceptance rate, use one
        box for the entire window, or use one box per polygon, respectively.
        A single polygon always uses its own bounding box.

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
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)

    if isinstance(window, MultiPolygon) and (
        sampling_strategy == "component_bboxes"
        or (sampling_strategy == "auto" and _use_component_boxes(window))
    ):
        return _sample_uniform_components(window, n, rng)

    return _sample_uniform_in_box(window, n, rng)


def _bbox_area(bounds: tuple[float, float, float, float]) -> float:
    """Return the area of an axis-aligned bounding box."""
    min_x, min_y, max_x, max_y = bounds
    return (max_x - min_x) * (max_y - min_y)


def _use_component_boxes(window: MultiPolygon) -> bool:
    """Choose component boxes when they have a higher estimated acceptance rate."""
    polygon_area = window.area
    single_box_area = _bbox_area(window.bounds)
    component_boxes_area = sum(_bbox_area(polygon.bounds) for polygon in window.geoms)

    single_efficiency = polygon_area / single_box_area
    component_efficiency = polygon_area / component_boxes_area
    return component_efficiency > single_efficiency


def _sample_uniform_components(
    window: MultiPolygon,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Assign output rows by polygon area and sample within each assigned polygon."""
    polygons = list(window.geoms)
    areas = np.array([polygon.area for polygon in polygons], dtype=np.float64)
    assignments = rng.choice(len(polygons), size=n, p=areas / areas.sum())

    rows_by_polygon = np.argsort(assignments, kind="stable")
    counts = np.bincount(assignments, minlength=len(polygons))
    coordinates = np.empty((n, 2), dtype=np.float64)

    start = 0
    for polygon, count in zip(polygons, counts, strict=True):
        end = start + count
        if count:
            rows = rows_by_polygon[start:end]
            coordinates[rows] = _sample_uniform_in_box(polygon, int(count), rng)
        start = end

    return coordinates


def _sample_uniform_in_box(
    window: Polygon | MultiPolygon,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw candidates from one bounding box until n points are accepted."""
    coordinates = np.empty((n, 2), dtype=np.float64)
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
