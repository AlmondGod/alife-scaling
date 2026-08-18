import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alife_scaling.pps import (
    PPSConfig,
    PPSParameters,
    PPSState,
    neighbor_counts,
    rollout_from_state,
    step,
)


def test_canonical_density() -> None:
    config = PPSConfig(particles=5_000, world_size=250).validate()
    assert config.density == pytest.approx(0.08)
    assert config.radius == pytest.approx(0.02)
    assert config.normalized_speed == pytest.approx(0.00268)


def test_neighbor_counts_wrap_periodic_boundary() -> None:
    positions = jnp.array([[0.01, 0.5], [0.99, 0.5], [0.5, 0.5]])
    np.testing.assert_array_equal(neighbor_counts(positions, 0.05, block_size=2), [1, 1, 0])


def test_isolated_particle_returns_after_two_canonical_steps() -> None:
    config = PPSConfig(particles=1, steps=2, sample_every=1).validate()
    initial = PPSState(jnp.array([[0.5, 0.5]]), jnp.array([0.0]))
    parameters = PPSParameters(jnp.array(180.0), jnp.array(17.0))
    trajectory = rollout_from_state(jax.random.PRNGKey(0), initial, parameters, config)
    np.testing.assert_allclose(trajectory.positions[-1], initial.positions, atol=1e-7)


def test_particle_moves_before_new_heading_takes_effect() -> None:
    config = PPSConfig(
        particles=1,
        world_size=100,
        speed=1,
        alpha_degrees=90,
        beta_degrees=0,
    ).validate()
    initial = PPSState(jnp.array([[0.5, 0.5]]), jnp.array([0.0]))
    parameters = PPSParameters(jnp.array(90.0), jnp.array(0.0))
    changed = step(initial, parameters, config)
    np.testing.assert_allclose(changed.positions, [[0.51, 0.5]], atol=1e-7)
    np.testing.assert_allclose(changed.headings, [np.pi / 2], atol=1e-7)


def test_left_neighbor_causes_negative_turn() -> None:
    config = PPSConfig(
        particles=2,
        world_size=100,
        interaction_radius=10,
        speed=0,
        alpha_degrees=0,
        beta_degrees=10,
    ).validate()
    state = PPSState(jnp.array([[0.5, 0.5], [0.5, 0.45]]), jnp.array([0.0, 0.0]))
    parameters = PPSParameters(jnp.array(0.0), jnp.array(10.0))
    changed = step(state, parameters, config)
    assert float(changed.headings[0]) == pytest.approx(-np.deg2rad(10))
