from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class PPSConfig:
    particles: int = 800
    world_size: float = 100.0
    interaction_radius: float = 5.0
    speed: float = 0.67
    alpha_degrees: float = 180.0
    beta_degrees: float = 17.0
    types: int = 1
    steps: int = 1_000
    sample_every: int = 10
    force_block_size: int = 32
    asynchronous: bool = True

    def validate(self) -> "PPSConfig":
        if self.particles < 1:
            raise ValueError("particles must be positive")
        if self.world_size <= 0 or self.interaction_radius <= 0 or self.speed < 0:
            raise ValueError("world size and radius must be positive; speed cannot be negative")
        if self.radius >= 0.5:
            raise ValueError("interaction radius must be less than half the periodic world")
        if self.steps < 1 or self.sample_every < 1 or self.force_block_size < 1:
            raise ValueError("steps, sample_every, and force_block_size must be positive")
        if not 1 <= self.types <= self.particles:
            raise ValueError("types must be between 1 and particles")
        return self

    @property
    def radius(self) -> float:
        return self.interaction_radius / self.world_size

    @property
    def normalized_speed(self) -> float:
        return self.speed / self.world_size

    @property
    def density(self) -> float:
        return self.particles / self.world_size**2

    def with_changes(self, **changes: object) -> "PPSConfig":
        return replace(self, **changes).validate()


class PPSState(NamedTuple):
    positions: jax.Array
    headings: jax.Array
    types: jax.Array


class PPSParameters(NamedTuple):
    """Per-type rotations and a signed type-pair coupling on neighbor counts."""

    alpha_degrees: jax.Array
    beta_degrees: jax.Array
    coupling: jax.Array


class PPSTrajectory(NamedTuple):
    positions: jax.Array
    velocities: jax.Array
    headings: jax.Array
    types: jax.Array


def default_parameters(config: PPSConfig) -> PPSParameters:
    return PPSParameters(
        jnp.full((config.types,), config.alpha_degrees),
        jnp.full((config.types,), config.beta_degrees),
        jnp.ones((config.types, config.types)),
    )


def initialize(key: jax.Array, config: PPSConfig) -> PPSState:
    config.validate()
    position_key, heading_key, type_key = jax.random.split(key, 3)
    return PPSState(
        positions=jax.random.uniform(position_key, (config.particles, 2), dtype=jnp.float32),
        headings=jax.random.uniform(
            heading_key, (config.particles,), minval=-jnp.pi, maxval=jnp.pi
        ),
        types=jax.random.randint(type_key, (config.particles,), 0, config.types, dtype=jnp.int32),
    )


def periodic_displacement(source: jax.Array, target: jax.Array) -> jax.Array:
    delta = target - source
    return delta - jnp.round(delta)


def neighbor_counts(positions: jax.Array, radius: float, block_size: int = 32) -> jax.Array:
    particle_count = len(positions)
    block_count = (particle_count + block_size - 1) // block_size
    padded_count = block_count * block_size
    receiver_ids = jnp.arange(padded_count).reshape(block_count, block_size)
    sender_ids = jnp.arange(particle_count)

    def calculate_block(ids: jax.Array) -> jax.Array:
        valid = ids < particle_count
        safe_ids = jnp.minimum(ids, particle_count - 1)
        delta = periodic_displacement(positions[safe_ids, None, :], positions[None, :, :])
        distance_squared = jnp.sum(delta**2, axis=-1)
        neighbors = (
            (distance_squared < radius**2) & (ids[:, None] != sender_ids[None, :]) & valid[:, None]
        )
        return jnp.where(valid, jnp.sum(neighbors, axis=1), 0)

    return jax.lax.map(calculate_block, receiver_ids).reshape(padded_count)[:particle_count]


def _turn_for_particle(
    state: PPSState, particle_id: jax.Array, parameters: PPSParameters, config: PPSConfig
) -> jax.Array:
    delta = periodic_displacement(state.positions[particle_id], state.positions)
    distance_squared = jnp.sum(delta**2, axis=-1)
    neighbors = (distance_squared < config.radius**2) & (
        jnp.arange(config.particles) != particle_id
    )
    own_type = state.types[particle_id]
    weights = jnp.where(neighbors, parameters.coupling[own_type][state.types], 0.0)
    heading = state.headings[particle_id]
    forward = jnp.array([jnp.cos(heading), jnp.sin(heading)])
    cross = forward[0] * delta[:, 1] - forward[1] * delta[:, 0]
    right = jnp.sum(jnp.where(cross < 0, weights, 0.0))
    left = jnp.sum(weights) - right
    crowding = jnp.sum(jnp.abs(weights))
    return jnp.deg2rad(
        parameters.alpha_degrees[own_type]
        + parameters.beta_degrees[own_type] * crowding * jnp.sign(right - left)
    )


def step(
    state: PPSState,
    parameters: PPSParameters,
    config: PPSConfig,
    order: jax.Array | None = None,
) -> PPSState:
    if config.asynchronous:
        if order is None:
            order = jnp.arange(config.particles)

        def update_particle(current: PPSState, particle_id: jax.Array):
            heading = current.headings[particle_id] - _turn_for_particle(
                current, particle_id, parameters, config
            )
            heading = (heading + jnp.pi) % (2 * jnp.pi) - jnp.pi
            direction = jnp.array([jnp.cos(heading), jnp.sin(heading)])
            position = (current.positions[particle_id] + config.normalized_speed * direction) % 1.0
            next_state = PPSState(
                current.positions.at[particle_id].set(position),
                current.headings.at[particle_id].set(heading),
                current.types,
            )
            return next_state, None

        return jax.lax.scan(update_particle, state, order)[0]

    particle_count = config.particles
    block_size = config.force_block_size
    block_count = (particle_count + block_size - 1) // block_size
    padded_count = block_count * block_size
    receiver_ids = jnp.arange(padded_count).reshape(block_count, block_size)
    sender_ids = jnp.arange(particle_count)

    def calculate_turn_block(ids: jax.Array) -> jax.Array:
        valid = ids < particle_count
        safe_ids = jnp.minimum(ids, particle_count - 1)
        receiver_positions = state.positions[safe_ids]
        receiver_headings = state.headings[safe_ids]
        receiver_types = state.types[safe_ids]
        delta = periodic_displacement(receiver_positions[:, None, :], state.positions[None, :, :])
        distance_squared = jnp.sum(delta**2, axis=-1)
        neighbors = (
            (distance_squared < config.radius**2)
            & (ids[:, None] != sender_ids[None, :])
            & valid[:, None]
        )
        weights = jnp.where(neighbors, parameters.coupling[receiver_types][:, state.types], 0.0)
        forward = jnp.stack([jnp.cos(receiver_headings), jnp.sin(receiver_headings)], axis=-1)
        cross = forward[:, None, 0] * delta[..., 1] - forward[:, None, 1] * delta[..., 0]
        right = jnp.sum(jnp.where(cross < 0, weights, 0.0), axis=1)
        left = jnp.sum(weights, axis=1) - right
        crowding = jnp.sum(jnp.abs(weights), axis=1)
        turn = parameters.alpha_degrees[receiver_types] + parameters.beta_degrees[
            receiver_types
        ] * crowding * jnp.sign(right - left)
        return jnp.where(valid, jnp.deg2rad(turn), 0.0)

    turn = jax.lax.map(calculate_turn_block, receiver_ids).reshape(padded_count)[:particle_count]
    headings = (state.headings - turn + jnp.pi) % (2 * jnp.pi) - jnp.pi
    direction = jnp.stack([jnp.cos(headings), jnp.sin(headings)], axis=-1)
    positions = (state.positions + config.normalized_speed * direction) % 1.0
    return PPSState(positions, headings, state.types)


def rollout_from_state(
    key: jax.Array, initial_state: PPSState, parameters: PPSParameters, config: PPSConfig
) -> PPSTrajectory:
    config.validate()

    def scan_step(state: PPSState, step_key: jax.Array):
        order = jax.random.permutation(step_key, config.particles)
        next_state = step(state, parameters, config, order)
        direction = jnp.stack([jnp.cos(next_state.headings), jnp.sin(next_state.headings)], axis=-1)
        return next_state, (
            next_state.positions,
            config.normalized_speed * direction,
            next_state.headings,
        )

    initial_direction = jnp.stack(
        [jnp.cos(initial_state.headings), jnp.sin(initial_state.headings)], axis=-1
    )
    _, history = jax.lax.scan(
        scan_step, initial_state, jax.random.split(key, config.steps), length=config.steps
    )
    positions, velocities, headings = history
    sample_indices = jnp.arange(config.sample_every - 1, config.steps, config.sample_every)
    return PPSTrajectory(
        jnp.concatenate([initial_state.positions[None], positions[sample_indices]], axis=0),
        jnp.concatenate(
            [(config.normalized_speed * initial_direction)[None], velocities[sample_indices]],
            axis=0,
        ),
        jnp.concatenate([initial_state.headings[None], headings[sample_indices]], axis=0),
        initial_state.types,
    )


def rollout(
    key: jax.Array, config: PPSConfig, parameters: PPSParameters | None = None
) -> PPSTrajectory:
    init_key, rollout_key = jax.random.split(key)
    if parameters is None:
        parameters = default_parameters(config)
    return rollout_from_state(rollout_key, initialize(init_key, config), parameters, config)
