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
    metrics, _ = evaluator(0, PPSParameters(np.array(180.0), np.array(17.0)))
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
    parents = np.array([[10.0, 5.0], [350.0, 59.0]])
    children = _mutate(rng, parents, population=6, elites=2, alpha_sigma=90.0, beta_sigma=30.0)
    assert children.shape == (6, 2)
    np.testing.assert_allclose(children[:2], parents)
    assert np.all((children[:, 0] >= 0) & (children[:, 0] < 360))
    assert np.all((children[:, 1] >= 0) & (children[:, 1] <= 60))
