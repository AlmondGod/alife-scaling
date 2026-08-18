import csv
import json
from collections.abc import Iterable
from dataclasses import asdict, fields
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from alife_scaling.config import SimulationConfig
from alife_scaling.metrics import EmergenceMetrics, evaluate_trajectory, pareto_front
from alife_scaling.simulator import ParticleState, initialize, rollout_from_state
from alife_scaling.visualize import render_gif


def _paired_rollout(
    seed: int,
    interaction: np.ndarray,
    config: SimulationConfig,
    perturbation: float,
) -> tuple[ParticleState, ParticleState]:
    init_key, perturb_key, rollout_key = jax.random.split(jax.random.PRNGKey(seed), 3)
    initial = initialize(init_key, config)
    noise = jax.random.normal(perturb_key, initial.positions.shape)
    noise = noise * (perturbation / jnp.sqrt(jnp.mean(noise**2)))
    perturbed = ParticleState(
        (initial.positions + noise) % 1.0,
        initial.velocities,
        initial.species,
    )
    simulate = jax.jit(partial(rollout_from_state, config=config))
    reference = simulate(rollout_key, initial, jnp.asarray(interaction, dtype=jnp.float32))
    changed = simulate(rollout_key, perturbed, jnp.asarray(interaction, dtype=jnp.float32))
    return reference, changed


def evaluate(
    seed: int,
    interaction: np.ndarray,
    config: SimulationConfig,
    perturbation: float = 1e-4,
) -> tuple[EmergenceMetrics, ParticleState]:
    reference, changed = _paired_rollout(seed, interaction, config, perturbation)
    reference_np = jax.tree.map(np.asarray, reference)
    changed_np = jax.tree.map(np.asarray, changed)
    metrics = evaluate_trajectory(
        reference_np.positions,
        reference_np.velocities,
        reference_np.species,
        changed_np.positions,
        changed_np.velocities,
        config.radius,
        config.species,
        config.dt * config.sample_every,
        perturbation,
    )
    return metrics, reference_np


def random_interaction(rng: np.random.Generator, species: int) -> np.ndarray:
    interaction = rng.uniform(-1.0, 1.0, (species, species))
    diagonal = rng.uniform(-0.2, 1.0, species)
    np.fill_diagonal(interaction, diagonal)
    return interaction.astype(np.float32)


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(
    output: Path,
    base_config: SimulationConfig,
    dimensions: list[int],
    neighbor_counts: list[float],
    replicates: int,
    seed: int,
    perturbation: float,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    interaction = random_interaction(rng, base_config.species)
    rows: list[dict[str, object]] = []
    for dimension in dimensions:
        for neighbors in neighbor_counts:
            config = base_config.with_changes(dimension=dimension, expected_neighbors=neighbors)
            for replicate in range(replicates):
                run_seed = seed + 10_000 * dimension + 100 * int(neighbors) + replicate
                metrics, _ = evaluate(run_seed, interaction, config, perturbation)
                rows.append(
                    {
                        "dimension": dimension,
                        "expected_neighbors": neighbors,
                        "radius": config.radius,
                        "replicate": replicate,
                        "seed": run_seed,
                        **metrics.as_dict(),
                    }
                )
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "sweep.csv", rows)
    metric_names = [field.name for field in fields(EmergenceMetrics)]
    summary = []
    for dimension in dimensions:
        for neighbors in neighbor_counts:
            matching = [
                row
                for row in rows
                if row["dimension"] == dimension and row["expected_neighbors"] == neighbors
            ]
            summary_row: dict[str, object] = {
                "dimension": dimension,
                "expected_neighbors": neighbors,
                "runs": len(matching),
            }
            for metric_name in metric_names:
                values = np.array([row[metric_name] for row in matching], dtype=float)
                summary_row[f"{metric_name}_mean"] = float(values.mean())
                summary_row[f"{metric_name}_std"] = float(values.std())
            summary.append(summary_row)
    _write_csv(output / "summary.csv", summary)
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "experiment": "dimension-connectivity-sweep",
                "config": asdict(base_config),
                "dimensions": dimensions,
                "neighbor_counts": neighbor_counts,
                "replicates": replicates,
                "perturbation": perturbation,
                "interaction": interaction.tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    return rows


def _percentile_scores(values: np.ndarray) -> np.ndarray:
    scores = np.zeros_like(values, dtype=np.float64)
    for column in range(values.shape[1]):
        unique_values, inverse, counts = np.unique(
            values[:, column], return_inverse=True, return_counts=True
        )
        del unique_values
        cumulative = np.cumsum(counts) - counts
        ranks = cumulative + (counts - 1) / 2
        scores[:, column] = ranks[inverse] / max(len(values) - 1, 1)
    return scores


def run_search(
    output: Path,
    config: SimulationConfig,
    candidates: int,
    replicates: int,
    seed: int,
    perturbation: float,
) -> list[dict[str, object]]:
    if candidates < 2:
        raise ValueError("candidates must be at least 2")
    rng = np.random.default_rng(seed)
    interactions = [random_interaction(rng, config.species) for _ in range(candidates)]
    rows: list[dict[str, object]] = []
    aggregates: list[dict[str, float]] = []
    for candidate, interaction in enumerate(interactions):
        candidate_metrics = []
        for replicate in range(replicates):
            run_seed = seed + 10_000 * candidate + replicate
            metrics, _ = evaluate(run_seed, interaction, config, perturbation)
            metric_values = metrics.as_dict()
            candidate_metrics.append(metric_values)
            rows.append(
                {"candidate": candidate, "replicate": replicate, "seed": run_seed, **metric_values}
            )
        aggregates.append(
            {
                name: float(np.mean([metrics[name] for metrics in candidate_metrics]))
                for name in candidate_metrics[0]
            }
        )

    pareto_objectives = [
        "historical_novelty",
        "macro_predictability",
        "micro_macro_separation",
    ]
    screening_metrics = [*pareto_objectives, "compression", "activity"]
    objective_values = np.array(
        [[aggregate[name] for name in pareto_objectives] for aggregate in aggregates]
    )
    finite_values = np.nan_to_num(objective_values, nan=0.0, posinf=1e6, neginf=-1e6)
    screening_values = np.array(
        [[aggregate[name] for name in screening_metrics] for aggregate in aggregates]
    )
    screening_values = np.nan_to_num(screening_values, nan=0.0, posinf=1e6, neginf=-1e6)
    screening_scores = _percentile_scores(screening_values).mean(axis=1)
    pareto = pareto_front(finite_values)
    for candidate, aggregate in enumerate(aggregates):
        aggregate["screening_score"] = float(screening_scores[candidate])
        aggregate["pareto"] = bool(pareto[candidate])

    best = int(np.argmax(screening_scores))
    _, best_trajectory = evaluate(seed + 10_000 * best, interactions[best], config, perturbation)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "runs.csv", rows)
    _write_csv(
        output / "candidates.csv",
        [{"candidate": candidate, **aggregate} for candidate, aggregate in enumerate(aggregates)],
    )
    render_gif(
        best_trajectory.positions,
        best_trajectory.species,
        output / "best.gif",
    )
    (output / "search.json").write_text(
        json.dumps(
            {
                "experiment": "random-multi-objective-search",
                "config": asdict(config),
                "replicates": replicates,
                "perturbation": perturbation,
                "pareto_objectives": pareto_objectives,
                "screening_metrics": screening_metrics,
                "best_candidate": best,
                "interactions": [interaction.tolist() for interaction in interactions],
            },
            indent=2,
        )
        + "\n"
    )
    return [{"candidate": index, **aggregate} for index, aggregate in enumerate(aggregates)]
