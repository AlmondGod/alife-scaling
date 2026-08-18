from typing import NamedTuple

import jax
import jax.numpy as jnp

from alife_scaling.config import SimulationConfig


class ParticleState(NamedTuple):
    positions: jax.Array
    velocities: jax.Array
    species: jax.Array


def initialize(key: jax.Array, config: SimulationConfig) -> ParticleState:
    config.validate()
    position_key, species_key = jax.random.split(key)
    positions = jax.random.uniform(
        position_key, (config.particles, config.dimension), dtype=jnp.float32
    )
    species = jax.random.randint(
        species_key, (config.particles,), 0, config.species, dtype=jnp.int32
    )
    velocities = jnp.zeros_like(positions)
    return ParticleState(positions, velocities, species)


def periodic_displacement(source: jax.Array, target: jax.Array) -> jax.Array:
    delta = target - source
    return delta - jnp.round(delta)


def _accelerations(
    state: ParticleState, interaction: jax.Array, config: SimulationConfig
) -> jax.Array:
    positions, _, particle_species = state
    particle_count = config.particles
    block_size = config.force_block_size
    block_count = (particle_count + block_size - 1) // block_size
    padded_count = block_count * block_size
    receiver_ids = jnp.arange(padded_count).reshape(block_count, block_size)
    sender_ids = jnp.arange(particle_count)
    radius = config.radius
    core = config.repulsion_core

    def calculate_block(ids: jax.Array) -> jax.Array:
        valid = ids < particle_count
        safe_ids = jnp.minimum(ids, particle_count - 1)
        receiver_positions = positions[safe_ids]
        receiver_species = particle_species[safe_ids]
        delta = periodic_displacement(receiver_positions[:, None, :], positions[None, :, :])
        distance = jnp.linalg.norm(delta, axis=-1)
        scaled_distance = distance / radius
        direction = delta / jnp.maximum(distance[..., None], 1e-7)

        repulsion = scaled_distance / core - 1.0
        attraction = 1.0 - jnp.abs(2.0 * scaled_distance - 1.0 - core) / (1.0 - core)
        strengths = interaction[receiver_species[:, None], particle_species[None, :]]
        magnitude = jnp.where(
            scaled_distance < core,
            repulsion,
            jnp.where(scaled_distance < 1.0, strengths * attraction, 0.0),
        )
        neighbors = (distance < radius) & (ids[:, None] != sender_ids[None, :]) & valid[:, None]
        force = jnp.sum(direction * magnitude[..., None] * neighbors[..., None], axis=1)
        degree = jnp.maximum(jnp.sum(neighbors, axis=1, keepdims=True), 1)
        return jnp.where(valid[:, None], config.force_scale * force / degree, 0.0)

    return jax.lax.map(calculate_block, receiver_ids).reshape(padded_count, config.dimension)[
        :particle_count
    ]


def step(
    state: ParticleState,
    interaction: jax.Array,
    noise_key: jax.Array,
    config: SimulationConfig,
) -> ParticleState:
    acceleration = _accelerations(state, interaction, config)
    if config.noise:
        acceleration += config.noise * jax.random.normal(noise_key, state.velocities.shape)
    velocities = jnp.exp(-config.drag * config.dt) * state.velocities
    velocities = velocities + config.dt * acceleration
    speed = jnp.linalg.norm(velocities, axis=-1, keepdims=True)
    velocities = velocities * jnp.minimum(1.0, config.max_speed / jnp.maximum(speed, 1e-7))
    positions = (state.positions + config.dt * velocities) % 1.0
    return ParticleState(positions, velocities, state.species)


def rollout_from_state(
    key: jax.Array,
    initial_state: ParticleState,
    interaction: jax.Array,
    config: SimulationConfig,
) -> ParticleState:
    config.validate()
    if interaction.shape != (config.species, config.species):
        raise ValueError(f"interaction must have shape {(config.species, config.species)}")
    keys = jax.random.split(key, config.steps)

    def scan_step(state: ParticleState, step_key: jax.Array):
        next_state = step(state, interaction, step_key, config)
        return next_state, next_state

    _, history = jax.lax.scan(scan_step, initial_state, keys)
    sample_indices = jnp.arange(config.sample_every - 1, config.steps, config.sample_every)
    return ParticleState(
        jnp.concatenate([initial_state.positions[None], history.positions[sample_indices]], axis=0),
        jnp.concatenate(
            [initial_state.velocities[None], history.velocities[sample_indices]], axis=0
        ),
        initial_state.species,
    )


def rollout(key: jax.Array, interaction: jax.Array, config: SimulationConfig) -> ParticleState:
    init_key, rollout_key = jax.random.split(key)
    return rollout_from_state(rollout_key, initialize(init_key, config), interaction, config)
