
import torch
import pytest

from aerotwin.data.collocation import generate_collocation_points


def test_collocation_output_shape():
    points = generate_collocation_points(n_points=1000)

    assert points.shape == (1000, 3)


def test_collocation_points_are_finite():
    points = generate_collocation_points(n_points=1000)

    assert torch.isfinite(points).all()


def test_collocation_points_within_bounds():
    points = generate_collocation_points(
        n_points=1000,
        x_bounds=(0, 2),
        y_bounds=(0, 3),
        t_bounds=(0, 5)
    )

    assert torch.all(points[:, 0] >= 0)
    assert torch.all(points[:, 0] <= 2)

    assert torch.all(points[:, 1] >= 0)
    assert torch.all(points[:, 1] <= 3)

    assert torch.all(points[:, 2] >= 0)
    assert torch.all(points[:, 2] <= 5)


def test_collocation_reproducibility():
    points1 = generate_collocation_points(100, seed=42)
    points2 = generate_collocation_points(100, seed=42)

    assert torch.equal(points1, points2)


def test_invalid_number_of_points():
    with pytest.raises(ValueError):
        generate_collocation_points(n_points=0)


def test_invalid_bounds():
    with pytest.raises(ValueError):
        generate_collocation_points(
            x_bounds=(1, 0)
        )
