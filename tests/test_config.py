import pytest

from alife_scaling.config import interaction_radius, unit_ball_volume


def test_unit_ball_volumes() -> None:
    assert unit_ball_volume(1) == pytest.approx(2.0)
    assert unit_ball_volume(2) == pytest.approx(3.14159265)
    assert unit_ball_volume(3) == pytest.approx(4.1887902)


def test_radius_preserves_expected_neighbor_count() -> None:
    particles = 1000
    expected = 12
    for dimension in (2, 3, 4):
        radius = interaction_radius(particles, dimension, expected)
        recovered = (particles - 1) * unit_ball_volume(dimension) * radius**dimension
        assert recovered == pytest.approx(expected)


def test_radius_rejects_invalid_torus_regime() -> None:
    with pytest.raises(ValueError, match="radius >= 0.5"):
        interaction_radius(10, 3, 20)
