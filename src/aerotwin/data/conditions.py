"""Sampling helpers for the plate's initial and boundary conditions."""

import torch

from aerotwin.data.collocation import generate_collocation_points


def generate_training_conditions(
    n_initial=1000,
    n_each_boundary=250,
    device="cpu",
    seed=43,
):
    """Return initial and boundary samples for the unit square plate.

    The interior condition excludes every edge. Edge samples exclude corners,
    where the stated left-edge and horizontal-edge temperatures conflict.
    Every edge includes a sample at dimensionless time zero. The left edge
    receives a full spatial sweep at time zero in addition to its samples
    across the complete time interval.
    """
    initial_coords = generate_collocation_points(
        n_points=n_initial,
        x_bounds=(0.001, 0.999),
        y_bounds=(0.001, 0.999),
        t_bounds=(0.0, 1.0),
        device=device,
        seed=seed,
    )
    initial_coords[:, 2] = 0.0
    initial_temperature = torch.zeros(
        (n_initial, 1), device=device, dtype=initial_coords.dtype
    )

    edge = torch.linspace(
        0.001, 0.999, n_each_boundary, device=device
    ).reshape(-1, 1)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 1)
    time = torch.rand((n_each_boundary, 1), generator=generator).to(device)
    time[0, 0] = 0.0

    zeros = torch.zeros_like(edge)
    ones = torch.ones_like(edge)
    left = torch.cat((zeros, edge, time), dim=1)
    left_at_zero = torch.cat((zeros, edge, torch.zeros_like(edge)), dim=1)
    right = torch.cat((ones, edge, time), dim=1)
    bottom = torch.cat((edge, zeros, time), dim=1)
    top = torch.cat((edge, ones, time), dim=1)
    boundary_coords = torch.cat(
        (left, left_at_zero, right, bottom, top), dim=0
    )
    boundary_temperature = torch.cat(
        (
            torch.ones((2 * n_each_boundary, 1), device=device),
            torch.zeros((3 * n_each_boundary, 1), device=device),
        ),
        dim=0,
    )
    return (
        initial_coords,
        initial_temperature,
        boundary_coords,
        boundary_temperature,
    )
