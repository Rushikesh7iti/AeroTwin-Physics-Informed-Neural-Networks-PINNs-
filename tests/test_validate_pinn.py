import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from aerotwin.pinn.model import PINN
from validate_pinn import load_model_checkpoint


def test_experiment_checkpoint_loader_restores_model(tmp_path):
    original = PINN(hidden_layers=2, neurons=16)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": original.state_dict(),
            "input_dim": 3,
            "output_dim": 1,
            "hidden_layers": 2,
            "neurons": 16,
        },
        checkpoint_path,
    )

    restored, checkpoint = load_model_checkpoint(checkpoint_path, "cpu")

    assert checkpoint["hidden_layers"] == 2
    assert not restored.training
    coords = torch.rand(4, 3)
    with torch.no_grad():
        assert torch.allclose(original(coords), restored(coords))
