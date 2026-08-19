import numpy as np

from alife_scaling.experiments import _percentile_scores, _stabilize_objectives


def test_near_constant_objective_is_neutral() -> None:
    values = np.array([[0.01, 0.0], [0.010001, 1.0], [0.010002, 2.0]])
    stabilized = _stabilize_objectives(values)
    scores = _percentile_scores(stabilized)
    np.testing.assert_allclose(stabilized[:, 0], stabilized[0, 0])
    np.testing.assert_allclose(scores[:, 0], 0.5)
    np.testing.assert_allclose(scores[:, 1], [0.0, 0.5, 1.0])
