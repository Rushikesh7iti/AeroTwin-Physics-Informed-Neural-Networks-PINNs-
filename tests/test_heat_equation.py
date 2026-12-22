
import torch
import pytest

from aerotwin.physics.heat_equation import heat_equation_residual


def test_heat_equation_residual():

    # Create sample spatial and time coordinates
    x = torch.linspace(0, 1, 10).reshape(-1, 1)
    y = torch.linspace(0, 1, 10).reshape(-1, 1)
    t = torch.linspace(0, 1, 10).reshape(-1, 1)

    # Enable gradient calculations
    x.requires_grad_(True)
    y.requires_grad_(True)
    t.requires_grad_(True)

    # Combine coordinates: (x, y, t)
    coords = torch.cat((x, y, t), dim=1)

    # Create PINN model
    from aerotwin.pinn.model import PINN

    model = PINN(
        input_dim=3,
        output_dim=1,
        hidden_layers=2,
        neurons=16
    )

    # Material properties
    rho = 1.0
    cp = 1000.0
    conductivity = 0.5

    # Calculate heat equation residual
    residual = heat_equation_residual(
        model,
        coords,
        rho,
        cp,
        conductivity
    )

    # Verify output type
    assert isinstance(residual, torch.Tensor)

    # Verify output shape
    assert residual.shape == (10, 1)

    # Verify finite values
    assert torch.isfinite(residual).all()

    # Verify non-empty output
    assert residual.numel() > 0
