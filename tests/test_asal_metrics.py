import jax.numpy as jnp
import numpy as np
import pytest

from alife_scaling.asal_metrics import (
    calc_illumination_score,
    calc_open_endedness_score,
    calc_supervised_target_score,
)


def test_open_endedness_matches_historical_cosine_similarity() -> None:
    embeddings = jnp.eye(3)
    assert float(calc_open_endedness_score(embeddings)) == 0.0


def test_illumination_uses_nearest_other_simulation() -> None:
    embeddings = jnp.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    expected = np.mean([0.8, 0.8, 0.6])
    assert float(calc_illumination_score(embeddings)) == pytest.approx(expected)


def test_supervised_target_score_aligns_matching_steps() -> None:
    embeddings = jnp.eye(2)
    assert float(calc_supervised_target_score(embeddings, embeddings)) == -1.0
