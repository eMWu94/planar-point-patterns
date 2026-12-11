"""Internal random-number generator utilities."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np

RNGInput: TypeAlias = int | np.integer | np.random.Generator | None


def normalize_rng(rng: RNGInput = None) -> np.random.Generator:
    """
    Normalize random-number input to a NumPy random generator.

    Parameters
    ----------
    rng : RNGInput, optional
        Random-number configuration. Accepted values are:

        - ``None``: create a new generator initialized using system entropy;
        - non-negative integer: create a generator initialized from that seed;
        - ``numpy.random.Generator``: return the generator unchanged.

    Returns
    -------
    numpy.random.Generator
        Random-number generator used by point-process simulation functions.

    Raises
    ------
    TypeError
        If rng is not None, an integer, or a NumPy Generator,
        or if rng is a boolean.
    ValueError
        If the integer seed is negative.
    """
    if isinstance(rng, np.random.Generator):
        return rng

    if rng is None:
        return np.random.default_rng()

    if isinstance(rng, (bool, np.bool_)):
        raise TypeError("rng must not be a boolean.")

    if not isinstance(rng, (int, np.integer)):
        raise TypeError("rng must be None, an integer, or a NumPy Generator.")

    if rng < 0:
        raise ValueError("rng seed must be non-negative.")

    return np.random.default_rng(int(rng))
