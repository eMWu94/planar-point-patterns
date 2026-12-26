"""Tests for the inhomogeneous Poisson point-process generator."""

import numpy as np
import pytest
from shapely import intersects_xy
from shapely.geometry import MultiPolygon, Polygon, box

from planar_point_patterns import PointPattern
from planar_point_patterns.generators import homogeneous_poisson, inhomogeneous_poisson
from planar_point_patterns.generators.independent import (
    inhomogeneous_poisson as independent_inhomogeneous_poisson,
)


@pytest.fixture
def window():
    """Provide a rectangular window in projected coordinates."""
    return box(500_000, 500_000, 503_000, 501_000)


def test_inhomogeneous_poisson_export():
    """Verify that both generator namespaces expose the same function."""
    assert independent_inhomogeneous_poisson is inhomogeneous_poisson


def test_constant_intensity_matches_homogeneous_in_multipart_window():
    """Retain all candidates and preserve a multipart window with a hole."""
    shell = box(500_000, 500_000, 504_000, 504_000)
    hole = box(501_000, 501_000, 503_000, 503_000)
    second_component = box(505_000, 500_000, 508_000, 502_000)
    window = MultiPolygon(
        [Polygon(shell.exterior.coords, [hole.exterior.coords]), second_component]
    )
    maximum = np.float32(8e-6)
    expected = homogeneous_poisson(window, maximum, rng=42)

    pattern = inhomogeneous_poisson(
        window,
        lambda x, y: np.full_like(x, maximum),
        max_intensity=maximum,
        crs=2180,
        rng=42,
    )

    assert isinstance(pattern, PointPattern)
    assert pattern.window is window
    assert pattern.crs.to_epsg() == 2180
    np.testing.assert_array_equal(pattern.coordinates, expected.coordinates)
    assert intersects_xy(window, pattern.coordinates).all()
    assert intersects_xy(shell, pattern.coordinates).any()
    assert intersects_xy(second_component, pattern.coordinates).any()


def test_thinning_uses_location_specific_probabilities(window):
    """Verify exact retention for zones with zero, partial, and full intensity."""
    maximum = 4e-5
    reference_rng = np.random.default_rng(42)
    candidates = homogeneous_poisson(window, maximum, rng=reference_rng).coordinates
    x = candidates[:, 0]
    probability = np.select([x < 501_000, x < 502_000], [0.0, 0.5], default=1.0)
    expected = candidates[reference_rng.random(len(candidates)) < probability]

    def intensity(x, y):
        return np.select(
            [x < 501_000, x < 502_000], [0.0, maximum / 2], default=maximum
        )

    pattern = inhomogeneous_poisson(window, intensity, max_intensity=maximum, rng=42)

    np.testing.assert_array_equal(pattern.coordinates, expected)


def test_intensity_receives_read_only_coordinate_arrays(window):
    """Evaluate the callback once and protect the candidate coordinates."""
    maximum = 4e-5
    calls = 0

    def intensity(x, y):
        nonlocal calls
        calls += 1
        assert x.ndim == 1 and x.shape == y.shape
        assert not x.flags.writeable and not y.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            x[0] = 0.0
        return np.full_like(x, maximum)

    pattern = inhomogeneous_poisson(window, intensity, max_intensity=maximum, rng=42)

    assert calls == 1
    assert pattern.n_points > 0


def test_inhomogeneous_poisson_reproducibility(window):
    """Reproduce thinning from a seed or equivalent generator states."""
    maximum = 4e-5
    first_rng = np.random.default_rng(42)
    second_rng = np.random.default_rng(42)

    def intensity(x, y):
        return np.full_like(x, maximum / 2)

    seeded = inhomogeneous_poisson(window, intensity, max_intensity=maximum, rng=42)
    first = inhomogeneous_poisson(
        window, intensity, max_intensity=maximum, rng=first_rng
    )
    second = inhomogeneous_poisson(
        window, intensity, max_intensity=maximum, rng=second_rng
    )
    np.testing.assert_array_equal(first.coordinates, seeded.coordinates)
    np.testing.assert_array_equal(second.coordinates, seeded.coordinates)

    first_next = inhomogeneous_poisson(
        window, intensity, max_intensity=maximum, rng=first_rng
    )
    second_next = inhomogeneous_poisson(
        window, intensity, max_intensity=maximum, rng=second_rng
    )
    np.testing.assert_array_equal(first_next.coordinates, second_next.coordinates)
    assert not np.array_equal(first_next.coordinates, seeded.coordinates)


@pytest.mark.parametrize("maximum", [0.0, 1e-8], ids=["zero-bound", "zero-draw"])
def test_empty_without_candidates(window, maximum):
    """Return an empty pattern without evaluating intensity when no points are drawn."""

    def intensity(x, y):
        pytest.fail("intensity was called without candidates")

    pattern = inhomogeneous_poisson(window, intensity, max_intensity=maximum, rng=42)

    assert pattern.window is window
    assert pattern.coordinates.shape == (0, 2)
    assert pattern.coordinates.dtype == np.float64


def test_empty_after_thinning(window):
    """Discard every candidate when the evaluated intensity is zero everywhere."""
    pattern = inhomogeneous_poisson(
        window, lambda x, y: np.zeros_like(x), max_intensity=4e-5, rng=42
    )

    assert pattern.coordinates.shape == (0, 2)
    assert pattern.coordinates.dtype == np.float64


@pytest.mark.parametrize(
    ("maximum", "error"),
    [(True, TypeError), (-1, ValueError), (np.nan, ValueError), (1e308, ValueError)],
    ids=["boolean", "negative", "nonfinite", "mean-overflow"],
)
def test_invalid_max_intensity(window, maximum, error):
    """Reject invalid bounds and nonfinite means before drawing candidates."""
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(error, match="max_intensity"):
        inhomogeneous_poisson(
            window, lambda x, y: np.zeros_like(x), max_intensity=maximum, rng=rng
        )

    np.testing.assert_equal(rng.bit_generator.state, initial_state)


def test_intensity_must_be_callable(window):
    """Reject a noncallable intensity before drawing candidates."""
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(TypeError, match="intensity must be callable"):
        inhomogeneous_poisson(window, 1e-5, max_intensity=4e-5, rng=rng)

    np.testing.assert_equal(rng.bit_generator.state, initial_state)


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        pytest.param(lambda x: 1e-5, ValueError, "one value", id="scalar"),
        pytest.param(lambda x: x[:, None], ValueError, "one value", id="column"),
        pytest.param(lambda x: x[:-1], ValueError, "one value", id="wrong-length"),
        pytest.param(lambda x: x > 0, TypeError, "real integer", id="boolean"),
        pytest.param(lambda x: x + 1j, TypeError, "real integer", id="complex"),
        pytest.param(
            lambda x: np.ma.masked_all(x.shape), ValueError, "masked", id="masked"
        ),
        pytest.param(
            lambda x: np.full_like(x, -1), ValueError, "nonnegative", id="negative"
        ),
        pytest.param(
            lambda x: np.full_like(x, np.inf), ValueError, "finite", id="infinite"
        ),
        pytest.param(lambda x: np.full_like(x, np.nan), ValueError, "finite", id="nan"),
    ],
)
def test_invalid_intensity_output(window, values, error, message):
    """Reject callback output with invalid shape, type, or rate values."""
    with pytest.raises(error, match=message):
        inhomogeneous_poisson(
            window, lambda x, y: values(x), max_intensity=4e-5, rng=42
        )


def test_sampled_intensity_exceeds_bound(window):
    """Raise when an evaluated rate exceeds the supplied upper bound."""
    with pytest.raises(ValueError, match="exceeds max_intensity"):
        inhomogeneous_poisson(
            window, lambda x, y: np.full_like(x, 8e-5), max_intensity=4e-5, rng=42
        )
