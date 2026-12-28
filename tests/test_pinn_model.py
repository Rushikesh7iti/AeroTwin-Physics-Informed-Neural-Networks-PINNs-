
import sys
from pathlib import Path

import torch
import pytest

# Configure project path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from aerotwin.pinn.model import PINN


def test_pinn_initialization():

    model = PINN()

    assert isinstance(model, PINN)


def test_pinn_output_shape():

    model = PINN()

    coords = torch.rand(10, 3)

    output = model(coords)

    assert output.shape == (10, 1)


def test_pinn_output_is_finite():

    model = PINN()

    coords = torch.rand(10, 3)

    output = model(coords)

    assert torch.isfinite(output).all()


def test_pinn_output_and_denormalized_temperature_are_bounded():
    model = PINN()
    normalized = model(torch.rand(32, 3))
    temperature = 25.0 + 75.0 * normalized

    assert torch.all((normalized >= 0.0) & (normalized <= 1.0))
    assert torch.all((temperature >= 25.0) & (temperature <= 100.0))


def test_pinn_gradient_calculation():

    model = PINN()

    coords = torch.rand(10, 3, requires_grad=True)

    output = model(coords)

    gradients = torch.autograd.grad(
        outputs=output,
        inputs=coords,
        grad_outputs=torch.ones_like(output),
        create_graph=True
    )[0]

    assert gradients.shape == (10, 3)

    assert torch.isfinite(gradients).all()


def test_pinn_parameter_count():

    model = PINN()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert total_parameters > 0
