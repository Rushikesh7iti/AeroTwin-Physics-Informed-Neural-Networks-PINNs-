
import sys
from pathlib import Path

import torch
import pytest

# Configure project path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

from aerotwin.pinn.model import PINN
from aerotwin.pinn.trainer import PINNTrainer


@pytest.fixture
def trainer():
    model = PINN(
        input_dim=3,
        output_dim=1,
        hidden_layers=2,
        neurons=16
    )

    return PINNTrainer(
        model=model,
        learning_rate=0.001,
        rho=1.0,
        cp=1000.0,
        conductivity=0.5
    )


def test_trainer_initialization(trainer):
    assert trainer.model is not None
    assert trainer.optimizer is not None
    assert trainer.loss_history == []


def test_physics_loss(trainer):
    coords = torch.rand(20, 3)

    loss = trainer.physics_loss(coords)

    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_training_step(trainer):
    coords = torch.rand(20, 3)

    loss = trainer.train_step(coords)

    assert isinstance(loss, float)
    assert loss >= 0


def test_loss_history(trainer):
    coords = torch.rand(20, 3)

    trainer.train(coords, epochs=5)

    assert len(trainer.loss_history) == 5


def test_multiple_training_epochs(trainer):
    coords = torch.rand(20, 3)

    history = trainer.train(coords, epochs=10)

    assert len(history) == 10
    assert all(torch.isfinite(torch.tensor(v)) for v in history)
    assert len(trainer.loss_components_history) == 10
    assert set(trainer.last_losses) == {"physics", "initial", "boundary", "total"}
