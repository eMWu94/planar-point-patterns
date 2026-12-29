"""Verify sampling strategy handling through the public generators."""

from functools import partial

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, box

from planar_point_patterns.generators import (
    _sampling_primitives,
    binomial,
    homogeneous_poisson,
    inhomogeneous_poisson,
)

_INTENSITY = 2.5e-5


def _constant_intensity(x, y):
    """Keep all homogeneous candidates in the thinning step."""
    return np.full_like(x, _INTENSITY)


@pytest.fixture
def multipart_window():
    """Provide an observation window where auto selects component boxes."""
    first = box(500_000, 5_500_000, 501_000, 5_501_000)
    second = box(502_000, 5_500_000, 505_000, 5_501_000)
    return MultiPolygon([first, second])


@pytest.fixture(
    params=[
        pytest.param(partial(binomial, n=100), id="binomial"),
        pytest.param(
            partial(homogeneous_poisson, intensity=_INTENSITY),
            id="homogeneous-poisson",
        ),
        pytest.param(
            partial(
                inhomogeneous_poisson,
                intensity=_constant_intensity,
                max_intensity=_INTENSITY,
            ),
            id="inhomogeneous-poisson",
        ),
    ],
)
def generate(request):
    """Provide each generator with the process parameters already supplied."""
    return request.param


@pytest.mark.parametrize(
    ("sampling_strategy", "uses_components"),
    [("auto", True), ("single_bbox", False), ("component_bboxes", True)],
)
def test_generator_uses_requested_sampling_strategy(
    generate, multipart_window, sampling_strategy, uses_components, monkeypatch
):
    """Draw from the expected boxes and bypass selection for explicit overrides."""
    sampled_bounds = set()
    sample_rectangle = _sampling_primitives.sample_uniform_rectangle

    def record_bounds(bounds, n, rng):
        sampled_bounds.add(bounds)
        return sample_rectangle(bounds, n, rng)

    def unexpected_selector(window):
        pytest.fail("Explicit sampling strategies must bypass the area selector.")

    monkeypatch.setattr(_sampling_primitives, "sample_uniform_rectangle", record_bounds)
    if sampling_strategy != "auto":
        monkeypatch.setattr(
            _sampling_primitives, "_use_component_boxes", unexpected_selector
        )

    pattern = generate(multipart_window, sampling_strategy=sampling_strategy, rng=42)

    assert pattern.n_points > 0
    assert sampled_bounds
    if uses_components:
        assert sampled_bounds <= {polygon.bounds for polygon in multipart_window.geoms}
    else:
        assert sampled_bounds == {multipart_window.bounds}


@pytest.mark.parametrize(
    ("sampling_strategy", "error"),
    [
        pytest.param("component_bbox", ValueError, id="unknown-value"),
        pytest.param(None, TypeError, id="non-string"),
    ],
)
def test_invalid_sampling_strategy_preserves_rng_state(
    generate, multipart_window, sampling_strategy, error
):
    """Reject invalid strategies before drawing from the supplied generator."""
    rng = np.random.default_rng(42)
    initial_state = rng.bit_generator.state

    with pytest.raises(error, match="sampling_strategy"):
        generate(multipart_window, sampling_strategy=sampling_strategy, rng=rng)

    np.testing.assert_equal(rng.bit_generator.state, initial_state)
