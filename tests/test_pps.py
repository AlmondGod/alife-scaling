import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alife_scaling.pps import (
    PPSConfig,
    PPSParameters,
    PPSState,
    default_parameters,
    neighbor_counts,
    rollout_from_state,
    step,
)


def single_type(alpha: float, beta: float) -> PPSParameters:
    return PPSParameters(jnp.array([alpha]), jnp.array([beta]), jnp.ones((1, 1)))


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
    initial = PPSState(jnp.array([[0.5, 0.5]]), jnp.array([0.0]), jnp.array([0]))
    parameters = single_type(180.0, 17.0)
    trajectory = rollout_from_state(jax.random.PRNGKey(0), initial, parameters, config)
    np.testing.assert_allclose(trajectory.positions[-1], initial.positions, atol=1e-7)


def test_particle_turns_before_moving() -> None:
    config = PPSConfig(
        particles=1,
        world_size=100,
        speed=1,
        alpha_degrees=90,
        beta_degrees=0,
    ).validate()
    initial = PPSState(jnp.array([[0.5, 0.5]]), jnp.array([0.0]), jnp.array([0]))
    parameters = single_type(90.0, 0.0)
    changed = step(initial, parameters, config)
    np.testing.assert_allclose(changed.positions, [[0.5, 0.49]], atol=1e-7)
    np.testing.assert_allclose(changed.headings, [-np.pi / 2], atol=1e-7)


def test_right_neighbor_causes_clockwise_turn() -> None:
    config = PPSConfig(
        particles=2,
        world_size=100,
        interaction_radius=10,
        speed=0,
        alpha_degrees=0,
        beta_degrees=10,
    ).validate()
    state = PPSState(jnp.array([[0.5, 0.5], [0.5, 0.45]]), jnp.array([0.0, 0.0]), jnp.array([0, 0]))
    parameters = single_type(0.0, 10.0)
    changed = step(state, parameters, config)
    assert float(changed.headings[0]) == pytest.approx(-np.deg2rad(10))


def test_uniform_coupling_matches_single_type_dynamics() -> None:
    """Six types with all-ones coupling must reproduce the homogeneous published law."""
    homogeneous = PPSConfig(
        particles=60, world_size=30, interaction_radius=5, steps=20, sample_every=5
    ).validate()
    multi_type = homogeneous.with_changes(types=6)
    key = jax.random.PRNGKey(3)
    positions = jax.random.uniform(key, (60, 2))
    headings = jax.random.uniform(key, (60,), minval=-jnp.pi, maxval=jnp.pi)
    types = jax.random.randint(key, (60,), 0, 6)

    single = rollout_from_state(
        jax.random.PRNGKey(1),
        PPSState(positions, headings, jnp.zeros(60, dtype=jnp.int32)),
        default_parameters(homogeneous),
        homogeneous,
    )
    mixed = rollout_from_state(
        jax.random.PRNGKey(1),
        PPSState(positions, headings, types),
        default_parameters(multi_type),
        multi_type,
    )
    np.testing.assert_allclose(single.positions, mixed.positions, atol=1e-6)


def test_negative_coupling_reverses_turn_direction() -> None:
    config = PPSConfig(
        particles=2, world_size=100, interaction_radius=10, speed=0, types=2
    ).validate()
    state = PPSState(jnp.array([[0.5, 0.5], [0.5, 0.45]]), jnp.array([0.0, 0.0]), jnp.array([0, 1]))
    attract = PPSParameters(jnp.zeros(2), jnp.full((2,), 10.0), jnp.ones((2, 2)))
    repel = PPSParameters(jnp.zeros(2), jnp.full((2,), 10.0), -jnp.ones((2, 2)))
    assert float(step(state, attract, config).headings[0]) == pytest.approx(-np.deg2rad(10))
    assert float(step(state, repel, config).headings[0]) == pytest.approx(np.deg2rad(10))
