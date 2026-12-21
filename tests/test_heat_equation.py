
import torch
import torch.nn as nn

from aerotwin.physics.heat_equation import heat_equation_residual


# Simple neural network for testing
class SimpleHeatModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, coords):
        return self.network(coords)


def test_heat_equation_residual():

    # Create sample coordinates: x, y, t
    coords = torch.rand(20, 3)

    # Create neural network
    model = SimpleHeatModel()

    # Material properties
    rho = 7800.0
    cp = 500.0
    conductivity = 45.0

    # Calculate heat equation residual
    residual = heat_equation_residual(
        model,
        coords,
        rho,
        cp,
        conductivity
    )

    # Verify output
    assert isinstance(residual, torch.Tensor)

    # Verify shape
    assert residual.shape == (20, 1)

    # Verify finite values
    assert torch.isfinite(residual).all()

    # Verify non-empty output
    assert residual.numel() > 0

import torch
import torch.nn as nn

from aerotwin.physics.heat_equation import heat_equation_residual


# Simple neural network for testing
class SimpleHeatModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, coords):
        return self.network(coords)


def test_heat_equation_residual():

    # Create sample coordinates: x, y, t
    coords = torch.rand(20, 3)

    # Create neural network
    model = SimpleHeatModel()

    # Material properties
    rho = 7800.0
    cp = 500.0
    conductivity = 45.0

    # Calculate heat equation residual
    residual = heat_equation_residual(
        model,
        coords,
        rho,
        cp,
        conductivity
    )

    # Verify output
    assert isinstance(residual, torch.Tensor)

    # Verify shape
    assert residual.shape == (20, 1)

    # Verify finite values
    assert torch.isfinite(residual).all()

    # Verify non-empty output
    assert residual.numel() > 0
