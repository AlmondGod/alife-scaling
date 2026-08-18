from dataclasses import dataclass, replace
from math import gamma, pi


def unit_ball_volume(dimension: int) -> float:
    if dimension < 1:
        raise ValueError("dimension must be positive")
    return pi ** (dimension / 2) / gamma(dimension / 2 + 1)


def interaction_radius(particles: int, dimension: int, expected_neighbors: float) -> float:
    if particles < 2:
        raise ValueError("particles must be at least 2")
    if expected_neighbors <= 0:
        raise ValueError("expected_neighbors must be positive")
    radius = (expected_neighbors / ((particles - 1) * unit_ball_volume(dimension))) ** (
        1 / dimension
    )
    if radius >= 0.5:
        raise ValueError(
            "requested connectivity needs radius >= 0.5, where the torus ball approximation fails"
        )
    return radius


@dataclass(frozen=True)
class SimulationConfig:
    particles: int = 192
    dimension: int = 2
    species: int = 4
    expected_neighbors: float = 16.0
    steps: int = 512
    sample_every: int = 8
    dt: float = 0.025
    drag: float = 2.0
    repulsion_core: float = 0.25
    force_scale: float = 5.0
    max_speed: float = 1.0
    noise: float = 0.0
    force_block_size: int = 32

    def validate(self) -> "SimulationConfig":
        if self.species < 1 or self.species > self.particles:
            raise ValueError("species must be between 1 and particles")
        if self.steps < 1 or self.sample_every < 1:
            raise ValueError("steps and sample_every must be positive")
        if not 0 < self.repulsion_core < 1:
            raise ValueError("repulsion_core must be between 0 and 1")
        if self.dt <= 0 or self.drag < 0 or self.max_speed <= 0:
            raise ValueError("dt and max_speed must be positive; drag cannot be negative")
        if self.force_block_size < 1:
            raise ValueError("force_block_size must be positive")
        interaction_radius(self.particles, self.dimension, self.expected_neighbors)
        return self

    @property
    def radius(self) -> float:
        return interaction_radius(self.particles, self.dimension, self.expected_neighbors)

    @property
    def samples(self) -> int:
        return self.steps // self.sample_every + 1

    def with_changes(self, **changes: object) -> "SimulationConfig":
        return replace(self, **changes).validate()
