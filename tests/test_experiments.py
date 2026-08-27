import numpy as np
import pytest

from alife_scaling.experiments import (
    _absolute_fitness,
    _build_pps_evaluator,
    _mutate,
    _percentile_scores,
    _stabilize_objectives,
)
from alife_scaling.pps import PPSConfig, PPSParameters


def test_near_constant_objective_is_neutral() -> None:
    values = np.array([[0.01, 0.0], [0.010001, 1.0], [0.010002, 2.0]])
    stabilized = _stabilize_objectives(values)
    scores = _percentile_scores(stabilized)
    np.testing.assert_allclose(stabilized[:, 0], stabilized[0, 0])
    np.testing.assert_allclose(scores[:, 0], 0.5)
    np.testing.assert_allclose(scores[:, 1], [0.0, 0.5, 1.0])


def test_pps_evaluator_uses_clip_embeddings() -> None:
    class OrthogonalObserver:
        def embed_images(self, images):
            return np.eye(len(images))

    config = PPSConfig(
        particles=8,
        world_size=20,
        interaction_radius=2,
        steps=4,
        sample_every=1,
    ).validate()
    evaluator = _build_pps_evaluator(
        config,
        perturbation=1e-4,
        clip_observer=OrthogonalObserver(),
        clip_frames=3,
        clip_prompt_embedding=np.array([[1.0, 0.0, 0.0]]),
    )
    parameters = PPSParameters(np.array([180.0]), np.array([17.0]), np.ones((1, 1)))
    metrics, _ = evaluator(0, parameters)
    assert metrics["clip_asal_open_endedness"] == 1.0
    assert metrics["clip_prompt_alignment"] == pytest.approx(1 / 3)


def test_absolute_fitness_is_comparable_across_generations() -> None:
    weak = [{"macro_predictability": 0.2, "density_state_entropy": 0.0}]
    strong = [{"macro_predictability": 0.9, "density_state_entropy": np.log(4.0)}]
    names = ["macro_predictability", "density_state_entropy"]
    assert _absolute_fitness(weak, names)[0] == pytest.approx(0.1)
    assert _absolute_fitness(strong, names)[0] == pytest.approx(0.95)


def test_mutation_keeps_elites_and_respects_bounds() -> None:
    rng = np.random.default_rng(0)
    parents = np.array([[10.0, 5.0, 1.0], [350.0, 59.0, -1.0]])
    children = _mutate(rng, parents, population=6, elites=2, alpha_sigma=90.0, beta_sigma=30.0)
    assert children.shape == (6, 3)
    np.testing.assert_allclose(children[:2], parents)
    assert np.all((children[:, 0] >= 0) & (children[:, 0] < 360))
    assert np.all((children[:, 1] >= 0) & (children[:, 1] <= 60))
    assert np.all(np.abs(children[:, 2]) <= 1)


def test_mutation_bounds_every_block_of_a_multi_type_genome() -> None:
    rng = np.random.default_rng(1)
    types = 3
    parents = np.concatenate(
        [np.full(types, 359.0), np.full(types, 59.0), np.full(types * types, 0.9)]
    )[None]
    children = _mutate(
        rng,
        parents,
        population=8,
        elites=1,
        alpha_sigma=120.0,
        beta_sigma=40.0,
        types=types,
        coupling_sigma=1.5,
    )
    assert children.shape == (8, 2 * types + types * types)
    assert np.all((children[:, :types] >= 0) & (children[:, :types] < 360))
    assert np.all((children[:, types : 2 * types] >= 0) & (children[:, types : 2 * types] <= 60))
    assert np.all(np.abs(children[:, 2 * types :]) <= 1)


def test_plot_evolution_writes_figure(tmp_path) -> None:
    from alife_scaling.plots import plot_evolution, read_generations

    source = tmp_path / "generations.csv"
    source.write_text(
        "generation,genome,fitness,structured_fraction,macro_predictability\n"
        '1,"[1, 2]",0.4,0.30,0.90\n'
        '2,"[3, 4]",0.5,0.45,0.70\n'
    )
    data = read_generations(source)
    assert "genome" not in data
    assert data["fitness"] == [0.4, 0.5]

    output = plot_evolution({"run": source}, tmp_path / "evolution.png")
    assert output.exists() and output.stat().st_size > 0


def test_spearman_is_rank_based_and_monotone_invariant() -> None:
    from alife_scaling.analysis import spearman

    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman(values, values**3) == pytest.approx(1.0)
    assert spearman(values, -values) == pytest.approx(-1.0)


def test_correlate_skips_metrics_missing_from_rows(tmp_path) -> None:
    from alife_scaling.analysis import correlate, load_runs, shared_metrics

    source = tmp_path / "runs.csv"
    source.write_text(
        "compression,macro_predictability,lyapunov\n"
        + "\n".join(f"{i / 20},{1 - i / 20},{i}" for i in range(12))
        + "\n"
    )
    rows = load_runs([source])
    metrics = shared_metrics(rows)
    assert "clip_asal_open_endedness" not in metrics
    result = correlate(rows, metrics)
    first = metrics.index("compression")
    second = metrics.index("macro_predictability")
    assert result.matrix[first, second] == pytest.approx(-1.0)
    assert result.counts[first, second] == 12


def test_analytic_flops_scale_with_steps_and_particles() -> None:
    from alife_scaling.cost import analytic_pps_flops
    from alife_scaling.pps import PPSConfig

    base = PPSConfig(particles=100, world_size=50, steps=10).validate()
    assert analytic_pps_flops(base.with_changes(steps=20)) == pytest.approx(
        2 * analytic_pps_flops(base)
    )
    doubled = analytic_pps_flops(base.with_changes(particles=200))
    assert doubled / analytic_pps_flops(base) > 3.5
