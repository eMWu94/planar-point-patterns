"""Statistical checks for counts in multipart windows."""

from collections.abc import Callable
from math import log, sqrt

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import binom, poisson
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, box

from planar_point_patterns.generators import binomial, homogeneous_poisson

pytestmark = pytest.mark.parametrize(
    "sampling_strategy", ["auto", "single_bbox", "component_bboxes"]
)


@pytest.fixture
def multipart_window() -> MultiPolygon:
    """Provide disjoint polygons with areas of 1 km² and 3 km²."""
    first = box(500_000, 5_500_000, 501_000, 5_501_000)
    second = box(502_000, 5_500_000, 505_000, 5_501_000)
    return MultiPolygon([first, second])


def _assert_count_cdf(
    counts: NDArray[np.int64],
    theoretical_cdf: Callable[[NDArray[np.int64]], NDArray[np.float64]],
    *,
    label: str,
) -> None:
    """Bound the maximum CDF gap using the Dvoretzky–Kiefer–Wolfowitz inequality."""
    frequencies = np.bincount(counts)
    values = np.arange(frequencies.size, dtype=np.int64)
    empirical_cdf = np.cumsum(frequencies) / counts.size

    distance = np.max(np.abs(empirical_cdf - theoretical_cdf(values)))
    alpha = 1e-6
    cutoff = sqrt(log(2 / alpha) / (2 * counts.size))
    assert distance <= cutoff, (
        f"{label}: CDF distance {distance:.4f} exceeds {cutoff:.4f}"
    )


@pytest.mark.parametrize(
    ("n_points", "n_runs", "seed"),
    [(100, 1_000, 42)],
)
def test_binomial_multipart_count_distributions(
    multipart_window, n_points, n_runs, seed, sampling_strategy
):
    """Check the fixed total and the allocation across both polygons."""
    first, second = multipart_window.geoms
    rng = np.random.default_rng(seed)
    counts = np.empty((n_runs, 2), dtype=np.int64)

    for row in counts:
        pattern = binomial(
            multipart_window, n_points, rng=rng, sampling_strategy=sampling_strategy
        )
        coordinates = pattern.coordinates
        row[0] = np.count_nonzero(intersects_xy(first, coordinates))
        row[1] = np.count_nonzero(intersects_xy(second, coordinates))
        assert row.sum() == pattern.n_points == n_points

    p_first = first.area / multipart_window.area
    p_second = second.area / multipart_window.area
    _assert_count_cdf(counts[:, 0], binom(n_points, p_first).cdf, label="First polygon")
    _assert_count_cdf(
        counts[:, 1], binom(n_points, p_second).cdf, label="Second polygon"
    )


@pytest.mark.parametrize(
    ("expected_total", "n_runs", "seed"),
    [(100.0, 1_000, 42)],
)
def test_homogeneous_poisson_multipart_count_distributions(
    multipart_window, expected_total, n_runs, seed, sampling_strategy
):
    """Check the total and component Poisson count distributions."""
    first, second = multipart_window.geoms
    intensity = expected_total / multipart_window.area
    rng = np.random.default_rng(seed)
    counts = np.empty((n_runs, 2), dtype=np.int64)

    for row in counts:
        pattern = homogeneous_poisson(
            multipart_window, intensity, rng=rng, sampling_strategy=sampling_strategy
        )
        coordinates = pattern.coordinates
        row[0] = np.count_nonzero(intersects_xy(first, coordinates))
        row[1] = np.count_nonzero(intersects_xy(second, coordinates))
        assert row.sum() == pattern.n_points

    _assert_count_cdf(counts.sum(axis=1), poisson(expected_total).cdf, label="Total")
    _assert_count_cdf(
        counts[:, 0], poisson(intensity * first.area).cdf, label="First polygon"
    )
    _assert_count_cdf(
        counts[:, 1], poisson(intensity * second.area).cdf, label="Second polygon"
    )
