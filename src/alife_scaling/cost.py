"""Compute-cost accounting for particle rollouts.

XLA's own `cost_analysis` counts a loop body once instead of once per iteration, so it
under-reports scanned rollouts: doubling `steps` moved its reported flops from 6946 to 7886
rather than doubling. These analytic models therefore drive the reported cost, and the XLA
numbers are kept only as a per-step cross-check.
"""

from dataclasses import dataclass
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp

from alife_scaling.config import SimulationConfig
from alife_scaling.pps import PPSConfig, default_parameters, initialize, rollout_from_state

PAIR_FLOPS = 20
"""Displacement, minimum-image wrap, squared distance, radius test, cross product, and the
weighted left/right accumulation for one ordered particle pair."""

PARTICLE_FLOPS = 12
"""Per-particle turn assembly, heading wrap, direction sine and cosine, and position update."""


@dataclass(frozen=True)
class RolloutCost:
    analytic_flops: float
    xla_step_flops: float
    peak_temp_bytes: int
    trajectory_bytes: int
    seconds: float

    def as_dict(self) -> dict[str, float]:
        return {
            "analytic_flops": float(self.analytic_flops),
            "xla_step_flops": float(self.xla_step_flops),
            "peak_temp_bytes": float(self.peak_temp_bytes),
            "trajectory_bytes": float(self.trajectory_bytes),
            "seconds": float(self.seconds),
        }


def analytic_pps_flops(config: PPSConfig) -> float:
    particles = config.particles
    return config.steps * particles * (particles * PAIR_FLOPS + PARTICLE_FLOPS)


def analytic_particle_flops(config: SimulationConfig) -> float:
    particles = config.particles
    pair_flops = PAIR_FLOPS + 4 * config.dimension
    return config.steps * particles * (particles * pair_flops + PARTICLE_FLOPS * config.dimension)


def measure_pps_rollout(config: PPSConfig, seed: int = 0) -> RolloutCost:
    config.validate()
    simulate = jax.jit(partial(rollout_from_state, config=config))
    initial = initialize(jax.random.PRNGKey(seed), config)
    parameters = default_parameters(config)
    rollout_key = jax.random.PRNGKey(seed + 1)
    compiled = simulate.lower(rollout_key, initial, parameters).compile()
    analysis = compiled.cost_analysis()
    memory = compiled.memory_analysis()

    trajectory = simulate(rollout_key, initial, parameters)
    jax.block_until_ready(trajectory)
    start = perf_counter()
    jax.block_until_ready(simulate(rollout_key, initial, parameters))
    seconds = perf_counter() - start

    trajectory_bytes = sum(
        int(jnp.size(leaf) * leaf.dtype.itemsize) for leaf in jax.tree.leaves(trajectory)
    )
    return RolloutCost(
        analytic_flops=analytic_pps_flops(config),
        xla_step_flops=float(analysis["flops"]),
        peak_temp_bytes=int(memory.temp_size_in_bytes),
        trajectory_bytes=trajectory_bytes,
        seconds=seconds,
    )
