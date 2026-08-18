import numpy as np
import pytest

from alife_scaling.metrics import (
    finite_time_lyapunov,
    pareto_front,
    spatial_descriptor,
    trajectory_compression,
)


def test_spatial_descriptor_is_translation_invariant() -> None:
    positions = np.array([[0.1, 0.1], [0.2, 0.1], [0.8, 0.9]])
    velocities = np.zeros_like(positions)
    species = np.array([0, 1, 0])
    shifted = (positions + np.array([0.31, 0.47])) % 1.0
    original = spatial_descriptor(positions, velocities, species, 0.2, 2)
    translated = spatial_descriptor(shifted, velocities, species, 0.2, 2)
    np.testing.assert_allclose(original, translated)


def test_lyapunov_recovers_exponential_growth() -> None:
    times = np.arange(8)
    separation = 1e-4 * np.exp(0.5 * times)
    reference = np.zeros((8, 2, 1))
    perturbed = np.broadcast_to(separation[:, None, None], reference.shape)
    exponent, measured = finite_time_lyapunov(reference, perturbed, 1.0, 1e-4)
    assert exponent == pytest.approx(0.5)
    np.testing.assert_allclose(measured, separation)


def test_pareto_front() -> None:
    values = np.array([[1, 1], [2, 2], [3, 1], [1, 3]])
    np.testing.assert_array_equal(pareto_front(values), [False, True, True, True])


def test_smooth_trajectory_compresses_better_than_noise() -> None:
    rng = np.random.default_rng(4)
    initial = rng.uniform(size=(1, 32, 2))
    smooth = (initial + np.arange(20)[:, None, None] * 0.002) % 1.0
    noisy = np.concatenate([initial, rng.uniform(size=(19, 32, 2))])
    assert trajectory_compression(smooth) > trajectory_compression(noisy)
