import jax
import jax.numpy as jnp
import numpy as np

from alife_scaling.config import SimulationConfig
from alife_scaling.simulator import periodic_displacement, rollout


def test_periodic_displacement_uses_shortest_path() -> None:
    source = jnp.array([0.95, 0.05])
    target = jnp.array([0.05, 0.95])
    np.testing.assert_allclose(periodic_displacement(source, target), [0.1, -0.1], atol=1e-7)


def test_rollout_is_bounded_and_deterministic() -> None:
    config = SimulationConfig(
        particles=24,
        species=3,
        expected_neighbors=4,
        steps=12,
        sample_every=3,
        force_block_size=8,
    ).validate()
    interaction = jnp.array(
        [[0.2, -0.5, 0.8], [0.7, 0.1, -0.4], [-0.3, 0.9, 0.4]], dtype=jnp.float32
    )
    first = rollout(jax.random.PRNGKey(7), interaction, config)
    second = rollout(jax.random.PRNGKey(7), interaction, config)
    assert first.positions.shape == (5, 24, 2)
    assert first.velocities.shape == (5, 24, 2)
    assert np.all((np.asarray(first.positions) >= 0) & (np.asarray(first.positions) < 1))
    np.testing.assert_array_equal(first.positions, second.positions)
