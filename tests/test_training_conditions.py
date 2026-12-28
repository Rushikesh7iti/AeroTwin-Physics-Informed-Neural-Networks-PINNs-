import torch

from aerotwin.data.conditions import generate_training_conditions


def test_initial_and_edge_samples_follow_prescribed_conditions():
    initial, initial_values, boundary, boundary_values = generate_training_conditions(
        n_initial=20, n_each_boundary=8, seed=3
    )

    assert torch.all(initial[:, 2] == 0.0)
    assert torch.all((initial[:, 0] > 0.0) & (initial[:, 0] < 1.0))
    assert torch.all((initial[:, 1] > 0.0) & (initial[:, 1] < 1.0))
    assert torch.all(initial_values == 0.0)

    left = boundary[:8]
    left_at_zero = boundary[8:16]
    right = boundary[16:24]
    bottom = boundary[24:32]
    top = boundary[32:40]
    assert torch.all(left[:, 0] == 0.0)
    assert torch.all(left_at_zero[:, 0] == 0.0)
    assert torch.all(left_at_zero[:, 2] == 0.0)
    assert torch.all(right[:, 0] == 1.0)
    assert torch.all(bottom[:, 1] == 0.0)
    assert torch.all(top[:, 1] == 1.0)
    assert left[0, 2] == 0.0
    assert torch.all(boundary_values[:16] == 1.0)
    assert torch.all(boundary_values[16:] == 0.0)
