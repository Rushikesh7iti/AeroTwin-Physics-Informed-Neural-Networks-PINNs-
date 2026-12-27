
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.data.collocation import generate_collocation_points
from aerotwin.pinn.model import PINN
from aerotwin.pinn.trainer import PINNTrainer


def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("AeroTwin - Dimensionless Heat Simulation")
    print("-----------------------------------------")
    print(f"Device: {device}")

    # Dimensionless time: tau = alpha * t / L^2
    # tau = 1 represents approximately 2000 seconds.

    # 1. Interior collocation points
    coords = generate_collocation_points(
        n_points=5000,
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 1.0),
        t_bounds=(0.0, 1.0),
        device=device,
        seed=42
    )

    # 2. Initial condition
    initial_coords = generate_collocation_points(
        n_points=1000,
        x_bounds=(0.001, 0.999),
        y_bounds=(0.001, 0.999),
        t_bounds=(0.0, 1.0),
        device=device,
        seed=43
    )

    initial_coords[:, 2] = 0.0

    initial_temperature = torch.zeros(
        (1000, 1), device=device
    )

    # 3. Boundary conditions
    n_each = 250

    edge = torch.linspace(
        0.001, 0.999, n_each, device=device
    ).reshape(-1, 1)

    time = torch.rand(
        (n_each, 1), device=device
    )

    left = torch.cat([
        torch.zeros_like(edge), edge, time
    ], dim=1)

    right = torch.cat([
        torch.ones_like(edge), edge, time
    ], dim=1)

    bottom = torch.cat([
        edge, torch.zeros_like(edge), time
    ], dim=1)

    top = torch.cat([
        edge, torch.ones_like(edge), time
    ], dim=1)

    boundary_coords = torch.cat(
        [left, right, bottom, top], dim=0
    )

    boundary_temperature = torch.cat([
        torch.ones((n_each, 1), device=device),
        torch.zeros((3 * n_each, 1), device=device)
    ], dim=0)

    print(f"Interior points: {len(coords)}")
    print(f"Initial points: {len(initial_coords)}")
    print(f"Boundary points: {len(boundary_coords)}")

    # 4. Model
    model = PINN(
        input_dim=3,
        output_dim=1,
        hidden_layers=4,
        neurons=64
    ).to(device)

    # 5. Trainer
    trainer = PINNTrainer(
        model=model,
        learning_rate=0.001,
        lambda_physics=1.0,
        lambda_initial=10.0,
        lambda_boundary=10.0
    )

    # 6. Training
    print("\nTraining started...\n")

    loss_history = trainer.train(
        coords=coords,
        epochs=2000,
        initial_coords=initial_coords,
        initial_temperature=initial_temperature,
        boundary_coords=boundary_coords,
        boundary_temperature=boundary_temperature
    )

    # 7. Save new checkpoint without overwriting old experiments
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "pinn_dimensionless.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "loss_history": loss_history,
        "temperature_min": 25.0,
        "temperature_max": 100.0,
        "rho": 1.0,
        "cp": 1000.0,
        "conductivity": 0.5,
        "characteristic_time_seconds": 2000.0
    }, model_path)

    print("\n-----------------------------------------")
    print("Training completed!")
    print(f"Initial loss: {loss_history[0]:.6f}")
    print(f"Final loss: {loss_history[-1]:.6f}")
    print(f"Checkpoint: {model_path}")


if __name__ == "__main__":
    main()
