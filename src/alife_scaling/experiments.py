import csv
import json
from collections.abc import Iterable
from dataclasses import asdict, fields
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from alife_scaling.asal_metrics import calc_supervised_target_score
from alife_scaling.clip_observer import CLIPObserver
from alife_scaling.config import SimulationConfig
from alife_scaling.metrics import (
    EmergenceMetrics,
    asal_open_endedness_from_embeddings,
    evaluate_trajectory,
    pareto_front,
    pps_density_metrics,
)
from alife_scaling.pps import (
    PPSConfig,
    PPSParameters,
    PPSState,
    PPSTrajectory,
)
from alife_scaling.pps import (
    initialize as initialize_pps,
)
from alife_scaling.pps import (
    rollout_from_state as rollout_pps_from_state,
)
from alife_scaling.simulator import ParticleState, initialize, rollout_from_state
from alife_scaling.visualize import (
    render_contact_sheet,
    render_density_frames,
    render_density_gif,
    render_gif,
    render_type_frames,
    render_type_gif,
)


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
        if np.ptp(values[:, column]) < 1e-4:
            scores[:, column] = 0.5
            continue
        unique_values, inverse, counts = np.unique(
            values[:, column], return_inverse=True, return_counts=True
        )
        del unique_values
        cumulative = np.cumsum(counts) - counts
        ranks = cumulative + (counts - 1) / 2
        scores[:, column] = ranks[inverse] / max(len(values) - 1, 1)
    return scores


def _stabilize_objectives(values: np.ndarray) -> np.ndarray:
    stabilized = values.copy()
    for column in range(stabilized.shape[1]):
        if np.ptp(stabilized[:, column]) < 1e-4:
            stabilized[:, column] = stabilized[:, column].mean()
    return stabilized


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
        "asal_open_endedness",
        "macro_predictability",
        "micro_macro_separation",
    ]
    screening_metrics = [
        *pareto_objectives,
        "historical_novelty",
        "compression",
        "activity",
    ]
    objective_values = np.array(
        [[aggregate[name] for name in pareto_objectives] for aggregate in aggregates]
    )
    finite_values = np.nan_to_num(objective_values, nan=0.0, posinf=1e6, neginf=-1e6)
    finite_values = _stabilize_objectives(finite_values)
    screening_values = np.array(
        [[aggregate[name] for name in screening_metrics] for aggregate in aggregates]
    )
    screening_values = np.nan_to_num(screening_values, nan=0.0, posinf=1e6, neginf=-1e6)
    screening_values = _stabilize_objectives(screening_values)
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


def _build_pps_evaluator(
    config: PPSConfig,
    perturbation: float,
    clip_observer: CLIPObserver | None = None,
    clip_frames: int = 16,
    clip_prompt_embedding: np.ndarray | None = None,
):
    simulate = jax.jit(partial(rollout_pps_from_state, config=config))

    def evaluate_pps(
        seed: int, parameters: PPSParameters
    ) -> tuple[dict[str, float], PPSTrajectory]:
        init_key, perturb_key, rollout_key = jax.random.split(jax.random.PRNGKey(seed), 3)
        initial = initialize_pps(init_key, config)
        noise = jax.random.normal(perturb_key, initial.positions.shape)
        noise = noise * (perturbation / jnp.sqrt(jnp.mean(noise**2)))
        perturbed = PPSState((initial.positions + noise) % 1.0, initial.headings, initial.types)
        reference = simulate(rollout_key, initial, parameters)
        changed = simulate(rollout_key, perturbed, parameters)
        reference_np = jax.tree.map(np.asarray, reference)
        changed_np = jax.tree.map(np.asarray, changed)
        metrics = evaluate_trajectory(
            reference_np.positions,
            reference_np.velocities,
            reference_np.types,
            changed_np.positions,
            changed_np.velocities,
            config.radius,
            config.types,
            config.sample_every,
            perturbation,
        ).as_dict()
        metrics.update(pps_density_metrics(reference_np.positions, config.radius))
        if clip_observer is not None:
            frame_indices = np.linspace(
                0, len(reference_np.positions) - 1, min(clip_frames, len(reference_np.positions))
            ).astype(int)
            images = render_density_frames(
                reference_np.positions[frame_indices],
                config.radius,
                image_size=224,
                particle_radius=1,
            )
            embeddings = clip_observer.embed_images(images)
            metrics["clip_asal_open_endedness"] = asal_open_endedness_from_embeddings(embeddings)
            if clip_prompt_embedding is not None:
                metrics["clip_prompt_alignment"] = float(
                    -calc_supervised_target_score(embeddings, clip_prompt_embedding)
                )
        return metrics, reference_np

    return evaluate_pps


def run_pps_search(
    output: Path,
    config: PPSConfig,
    candidates: int,
    replicates: int,
    seed: int,
    perturbation: float,
    observer: str = "state",
    clip_model: str = "openai/clip-vit-base-patch32",
    clip_frames: int = 16,
    clip_batch_size: int = 16,
    clip_prompt: str | None = None,
) -> list[dict[str, object]]:
    if candidates < 2:
        raise ValueError("candidates must be at least 2")
    if observer not in {"state", "clip"}:
        raise ValueError("observer must be 'state' or 'clip'")
    if clip_frames < 2:
        raise ValueError("clip_frames must be at least 2")
    rng = np.random.default_rng(seed)
    parameter_values = [(config.alpha_degrees, config.beta_degrees)]
    parameter_values.extend(
        zip(
            rng.uniform(0.0, 360.0, candidates - 1),
            rng.uniform(0.0, 60.0, candidates - 1),
            strict=True,
        )
    )
    clip_observer = None
    clip_prompt_embedding = None
    if observer == "clip":
        clip_observer = CLIPObserver(clip_model, clip_batch_size)
        if clip_prompt:
            clip_prompt_embedding = clip_observer.embed_text([clip_prompt])
    evaluate_pps = _build_pps_evaluator(
        config,
        perturbation,
        clip_observer,
        clip_frames,
        clip_prompt_embedding,
    )
    rows: list[dict[str, object]] = []
    aggregates: list[dict[str, float]] = []
    trajectories: dict[int, PPSTrajectory] = {}
    for candidate, (alpha, beta) in enumerate(parameter_values):
        parameters = _uniform_pps_parameters(alpha, beta, config.types)
        candidate_metrics = []
        for replicate in range(replicates):
            run_seed = seed + 10_000 * candidate + replicate
            metrics, trajectory = evaluate_pps(run_seed, parameters)
            if replicate == 0:
                trajectories[candidate] = trajectory
            candidate_metrics.append(metrics)
            rows.append(
                {
                    "candidate": candidate,
                    "replicate": replicate,
                    "seed": run_seed,
                    "alpha_degrees": float(alpha),
                    "beta_degrees": float(beta),
                    **metrics,
                }
            )
        aggregates.append(
            {
                name: float(np.mean([metrics[name] for metrics in candidate_metrics]))
                for name in candidate_metrics[0]
            }
        )

    asal_objective = "clip_asal_open_endedness" if observer == "clip" else "asal_open_endedness"
    pareto_objectives = [
        asal_objective,
        "macro_predictability",
        "structured_fraction",
        "density_state_entropy",
    ]
    if clip_prompt:
        pareto_objectives.append("clip_prompt_alignment")
    screening_metrics = [
        *pareto_objectives,
        "historical_novelty",
        "compression",
        "activity",
        "micro_macro_separation",
    ]
    pareto_values = np.array(
        [[aggregate[name] for name in pareto_objectives] for aggregate in aggregates]
    )
    screening_values = np.array(
        [[aggregate[name] for name in screening_metrics] for aggregate in aggregates]
    )
    pareto_values = np.nan_to_num(pareto_values, nan=0.0, posinf=1e6, neginf=-1e6)
    pareto_values = _stabilize_objectives(pareto_values)
    screening_values = np.nan_to_num(screening_values, nan=0.0, posinf=1e6, neginf=-1e6)
    screening_values = _stabilize_objectives(screening_values)
    screening_scores = _percentile_scores(screening_values).mean(axis=1)
    pareto = pareto_front(pareto_values)
    for candidate, aggregate in enumerate(aggregates):
        aggregate["screening_score"] = float(screening_scores[candidate])
        aggregate["pareto"] = bool(pareto[candidate])

    best = int(np.argmax(screening_scores))
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "runs.csv", rows)
    _write_csv(
        output / "candidates.csv",
        [
            {
                "candidate": candidate,
                "alpha_degrees": float(parameter_values[candidate][0]),
                "beta_degrees": float(parameter_values[candidate][1]),
                **aggregate,
            }
            for candidate, aggregate in enumerate(aggregates)
        ],
    )
    render_density_gif(trajectories[best].positions, config.radius, output / "best.gif")
    render_density_gif(trajectories[0].positions, config.radius, output / "canonical.gif")
    (output / "search.json").write_text(
        json.dumps(
            {
                "experiment": "primordial-particle-system-search",
                "config": asdict(config),
                "replicates": replicates,
                "perturbation": perturbation,
                "observer": observer,
                "clip_model": clip_model if observer == "clip" else None,
                "clip_frames": clip_frames if observer == "clip" else None,
                "clip_prompt": clip_prompt,
                "pareto_objectives": pareto_objectives,
                "screening_metrics": screening_metrics,
                "best_candidate": best,
                "canonical_candidate": 0,
                "parameters": [
                    {"alpha_degrees": float(alpha), "beta_degrees": float(beta)}
                    for alpha, beta in parameter_values
                ],
            },
            indent=2,
        )
        + "\n"
    )
    return [
        {
            "candidate": candidate,
            "alpha_degrees": float(parameter_values[candidate][0]),
            "beta_degrees": float(parameter_values[candidate][1]),
            **aggregate,
        }
        for candidate, aggregate in enumerate(aggregates)
    ]


FITNESS_METRIC_SCALES = {"density_state_entropy": float(np.log(4.0))}


def _absolute_fitness(
    metrics_per_genome: list[dict[str, float]], fitness_metrics: list[str]
) -> np.ndarray:
    """Mean of bounded fitness metrics, comparable within and across generations."""
    values = np.array(
        [[metrics[name] for name in fitness_metrics] for metrics in metrics_per_genome]
    )
    values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0)
    scales = np.array([FITNESS_METRIC_SCALES.get(name, 1.0) for name in fitness_metrics])
    return np.clip(values / scales, 0.0, 1.0).mean(axis=1)


def _uniform_pps_parameters(alpha: float, beta: float, types: int) -> PPSParameters:
    return PPSParameters(
        jnp.full((types,), float(alpha)),
        jnp.full((types,), float(beta)),
        jnp.ones((types, types)),
    )


def _decode_genome(genome: np.ndarray, types: int) -> PPSParameters:
    """Genome layout: per-type alpha, per-type beta, then the flattened coupling matrix."""
    alpha = genome[:types]
    beta = genome[types : 2 * types]
    coupling = genome[2 * types :].reshape(types, types)
    return PPSParameters(jnp.asarray(alpha), jnp.asarray(beta), jnp.asarray(coupling))


def _clip_genome(genome: np.ndarray, types: int) -> np.ndarray:
    genome = genome.copy()
    genome[:types] %= 360.0
    genome[types : 2 * types] = np.clip(genome[types : 2 * types], 0.0, 60.0)
    genome[2 * types :] = np.clip(genome[2 * types :], -1.0, 1.0)
    return genome


def _mutate(
    rng: np.random.Generator,
    parents: np.ndarray,
    population: int,
    elites: int,
    alpha_sigma: float,
    beta_sigma: float,
    types: int = 1,
    coupling_sigma: float = 0.2,
) -> np.ndarray:
    sigmas = np.concatenate(
        [
            np.full(types, alpha_sigma),
            np.full(types, beta_sigma),
            np.full(types * types, coupling_sigma),
        ]
    )
    children = [parents[index] for index in range(min(elites, len(parents)))]
    while len(children) < population:
        parent = parents[rng.integers(len(parents))]
        children.append(_clip_genome(parent + rng.normal(0.0, sigmas), types))
    return np.stack(children)


def run_pps_evolution(
    output: Path,
    config: PPSConfig,
    generations: int,
    population: int,
    elites: int,
    seed: int,
    perturbation: float,
    alpha_sigma: float = 30.0,
    beta_sigma: float = 6.0,
    coupling_sigma: float = 0.2,
    observer: str = "state",
    clip_model: str = "openai/clip-vit-base-patch32",
    clip_frames: int = 16,
    clip_batch_size: int = 16,
    clip_prompt: str | None = None,
    contact_sheet_columns: int = 5,
) -> list[dict[str, object]]:
    if generations < 1:
        raise ValueError("generations must be at least 1")
    if population < 2:
        raise ValueError("population must be at least 2")
    if not 1 <= elites < population:
        raise ValueError("elites must be at least 1 and smaller than the population")
    if observer not in {"state", "clip"}:
        raise ValueError("observer must be 'state' or 'clip'")

    clip_observer = None
    clip_prompt_embedding = None
    if observer == "clip":
        clip_observer = CLIPObserver(clip_model, clip_batch_size)
        if clip_prompt:
            clip_prompt_embedding = clip_observer.embed_text([clip_prompt])
    evaluate_pps = _build_pps_evaluator(
        config, perturbation, clip_observer, clip_frames, clip_prompt_embedding
    )

    asal_objective = "clip_asal_open_endedness" if observer == "clip" else "asal_open_endedness"
    fitness_metrics = [
        asal_objective,
        "macro_predictability",
        "structured_fraction",
        "density_state_entropy",
    ]
    if clip_prompt:
        fitness_metrics.append("clip_prompt_alignment")

    types = config.types
    rng = np.random.default_rng(seed)
    reference_genome = np.concatenate(
        [
            np.full(types, config.alpha_degrees),
            np.full(types, config.beta_degrees),
            np.ones(types * types),
        ]
    )
    genomes = np.stack(
        [reference_genome]
        + [
            np.concatenate(
                [
                    rng.uniform(0.0, 360.0, types),
                    rng.uniform(0.0, 60.0, types),
                    rng.uniform(-1.0, 1.0, types * types),
                ]
            )
            for _ in range(population - 1)
        ]
    )

    rows: list[dict[str, object]] = []
    history: list[dict[str, object]] = []
    tiles = []
    labels = []
    best_overall: tuple[float, np.ndarray, PPSTrajectory] | None = None

    for generation in range(1, generations + 1):
        metrics_per_genome = []
        trajectories = []
        for individual, genome in enumerate(genomes):
            run_seed = seed + 1_000 * generation + individual
            metrics, trajectory = evaluate_pps(run_seed, _decode_genome(genome, types))
            metrics_per_genome.append(metrics)
            trajectories.append(trajectory)
            rows.append(
                {
                    "generation": generation,
                    "individual": individual,
                    "seed": run_seed,
                    "genome": json.dumps([round(value, 4) for value in genome.tolist()]),
                    "mean_alpha_degrees": float(np.mean(genome[:types])),
                    "mean_beta_degrees": float(np.mean(genome[types : 2 * types])),
                    "mean_coupling": float(np.mean(genome[2 * types :])),
                    **metrics,
                }
            )

        fitness = _absolute_fitness(metrics_per_genome, fitness_metrics)
        ranking = np.argsort(fitness)[::-1]
        best = int(ranking[0])
        best_metrics = metrics_per_genome[best]
        best_genome = genomes[best]
        history.append(
            {
                "generation": generation,
                "genome": json.dumps([round(value, 4) for value in best_genome.tolist()]),
                "mean_alpha_degrees": float(np.mean(best_genome[:types])),
                "mean_beta_degrees": float(np.mean(best_genome[types : 2 * types])),
                "mean_coupling": float(np.mean(best_genome[2 * types :])),
                "fitness": float(fitness[best]),
                **best_metrics,
            }
        )

        best_trajectory = trajectories[best]
        if types > 1:
            tile = render_type_frames(
                best_trajectory.positions[-1][None], best_trajectory.types, image_size=256
            )[0]
            label = (
                f"gen {generation:02d}  fit={fitness[best]:.3f} "
                f"oe={best_metrics[asal_objective]:.3f} "
                f"struct={best_metrics['structured_fraction']:.2f}"
            )
        else:
            tile = render_density_frames(
                best_trajectory.positions[-1][None], config.radius, image_size=256
            )[0]
            label = (
                f"gen {generation:02d}  a={best_genome[0]:.0f} b={best_genome[types]:.1f} "
                f"oe={best_metrics[asal_objective]:.3f}"
            )
        tiles.append(tile)
        labels.append(label)
        if best_overall is None or fitness[best] > best_overall[0]:
            best_overall = (float(fitness[best]), genomes[best].copy(), trajectories[best])

        if generation < generations:
            genomes = _mutate(
                rng,
                genomes[ranking],
                population,
                elites,
                alpha_sigma,
                beta_sigma,
                types,
                coupling_sigma,
            )

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "runs.csv", rows)
    _write_csv(output / "generations.csv", history)
    render_contact_sheet(tiles, labels, output / "contact_sheet.png", contact_sheet_columns)
    if types > 1:
        render_type_gif(best_overall[2].positions, best_overall[2].types, output / "best.gif")
    else:
        render_density_gif(best_overall[2].positions, config.radius, output / "best.gif")
    (output / "evolution.json").write_text(
        json.dumps(
            {
                "experiment": "primordial-particle-system-evolution",
                "config": asdict(config),
                "generations": generations,
                "population": population,
                "elites": elites,
                "alpha_sigma": alpha_sigma,
                "beta_sigma": beta_sigma,
                "coupling_sigma": coupling_sigma,
                "types": types,
                "perturbation": perturbation,
                "observer": observer,
                "clip_model": clip_model if observer == "clip" else None,
                "clip_frames": clip_frames if observer == "clip" else None,
                "clip_prompt": clip_prompt,
                "fitness_metrics": fitness_metrics,
                "best_genome": [round(value, 4) for value in best_overall[1].tolist()],
                "best_fitness": best_overall[0],
            },
            indent=2,
        )
        + "\n"
    )
    return history
