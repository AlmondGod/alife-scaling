"""Particle-world experiments for studying artificial-life scaling."""

from alife_scaling.config import SimulationConfig, interaction_radius
from alife_scaling.simulator import ParticleState, initialize, rollout

__all__ = [
    "ParticleState",
    "SimulationConfig",
    "initialize",
    "interaction_radius",
    "rollout",
]
