import numpy as np
import pytest

from alife_scaling.metrics import (
    asal_open_endedness,
    finite_time_lyapunov,
    pareto_front,
    pps_density_metrics,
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


def test_pps_density_entropy_uses_time_averaged_state_distribution() -> None:
    sparse = np.column_stack([np.linspace(0.05, 0.95, 14), np.full(14, 0.2)])
    angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    dense = 0.5 + 0.001 * np.column_stack([np.cos(angles), np.sin(angles)])
    metrics = pps_density_metrics(np.stack([sparse, dense]), radius=0.01)
    assert metrics["density_state_entropy"] == pytest.approx(np.log(2))


def test_asal_open_endedness_rewards_historical_novelty() -> None:
    static = np.ones((4, 4))
    historically_distinct = np.eye(4)
    assert asal_open_endedness(static) == pytest.approx(0.25)
    assert asal_open_endedness(historically_distinct) == pytest.approx(1.0)
