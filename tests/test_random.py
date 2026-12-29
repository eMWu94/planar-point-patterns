"""Tests for internal random-number generator utilities."""

import numpy as np
import pytest

from planar_point_patterns._random import normalize_rng


def test_normalize_rng_default():
    """Verify that the default argument creates a NumPy Generator."""
    rng = normalize_rng()

    assert isinstance(rng, np.random.Generator)


def test_normalize_rng_none():
    """Verify that None creates a new, independent generator each time."""
    rng_1 = normalize_rng(None)
    rng_2 = normalize_rng(None)

    assert isinstance(rng_1, np.random.Generator)
    assert isinstance(rng_2, np.random.Generator)
    assert rng_1 is not rng_2
    assert rng_1.bit_generator is not rng_2.bit_generator


@pytest.mark.parametrize("seed", [0, 42, 123456])
def test_normalize_rng_integer_seed(seed):
    """Verify that integer seeds reproduce NumPy's random sequences."""
    rng_1 = normalize_rng(seed)
    rng_2 = np.random.default_rng(seed)

    assert isinstance(rng_1, np.random.Generator)

    np.testing.assert_array_equal(
        rng_1.random(100),
        rng_2.random(100),
    )


@pytest.mark.parametrize(
    "seed",
    [
        np.int32(42),
        np.int64(42),
        np.uint32(42),
        np.uint64(42),
    ],
)
def test_normalize_rng_numpy_integer_seed(seed):
    """Verify that NumPy and Python integer seeds produce identical sequences."""
    rng_1 = normalize_rng(seed)
    rng_2 = normalize_rng(int(seed))

    np.testing.assert_array_equal(
        rng_1.random(100),
        rng_2.random(100),
    )


def test_normalize_rng_existing_generator():
    """Verify that an existing generator is returned without replacement."""
    rng = np.random.default_rng(42)

    assert normalize_rng(rng) is rng


def test_normalize_rng_preserves_generator_state():
    """Verify that normalization does not reset or advance generator state."""
    rng = np.random.default_rng(42)
    reference = np.random.default_rng(42)

    rng.random(10)
    reference.random(10)

    normalized = normalize_rng(rng)

    np.testing.assert_array_equal(
        normalized.random(100),
        reference.random(100),
    )


@pytest.mark.parametrize("seed", [-1, -42, np.int32(-1), np.int64(-42)])
def test_normalize_rng_negative_seed(seed):
    """Verify that negative integer seeds raise ValueError."""
    with pytest.raises(ValueError):
        normalize_rng(seed)


@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
def test_normalize_rng_boolean(value):
    """Verify that Python and NumPy boolean values raise TypeError."""
    with pytest.raises(TypeError):
        normalize_rng(value)


@pytest.mark.parametrize(
    "value",
    [
        42.0,
        np.float64(42.0),
        np.timedelta64(42, "ns"),
        "42",
        [42],
        (42,),
        np.array([42]),
        np.random.SeedSequence(42),
        np.random.PCG64(42),
        np.random.RandomState(42),
    ],
)
def test_normalize_rng_invalid_type(value):
    """Verify that unsupported random-number input types raise TypeError."""
    with pytest.raises(TypeError):
        normalize_rng(value)
