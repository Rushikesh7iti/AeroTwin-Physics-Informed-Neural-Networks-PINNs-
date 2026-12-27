
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.pinn.model import PINN
from aerotwin.physics.heat_equation import (
    dimensionless_heat_equation_residual
)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = (
        PROJECT_ROOT / "outputs" / "pinn_dimensionless.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model = PINN(
        input_dim=3,
        output_dim=1,
        hidden_layers=4,
        neurons=64
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\nAEROTWIN - MODEL VALIDATION")
    print("=" * 45)

    # Temperature conversion
    def to_celsius(u):
        return 25.0 + 75.0 * u

    # Evaluate model predictions
    def predict(coords):
        with torch.no_grad():
            return to_celsius(model(coords))

    # 1. Initial condition validation
    n = 1000

    initial_coords = torch.rand(
        n, 3, device=device
    )

    initial_coords[:, 2] = 0.0

    initial_predictions = predict(initial_coords)

    initial_mae = torch.mean(
        torch.abs(initial_predictions - 25.0)
    ).item()

    print("\n1. INITIAL CONDITION")
    print(f"Expected temperature: 25°C")
    print(
        f"Mean predicted temperature: "
        f"{initial_predictions.mean().item():.2f}°C"
    )
    print(f"Mean absolute error: {initial_mae:.4f}°C")

    # 2. Boundary condition validation
    edge = torch.linspace(
        0.001, 0.999, n, device=device
    ).reshape(-1, 1)

    time = torch.rand(
        n, 1, device=device
    )

    boundaries = {
        "Left": (
            torch.cat([
                torch.zeros_like(edge), edge, time
            ], dim=1),
            100.0
        ),
        "Right": (
            torch.cat([
                torch.ones_like(edge), edge, time
            ], dim=1),
            25.0
        ),
        "Bottom": (
            torch.cat([
                edge, torch.zeros_like(edge), time
            ], dim=1),
            25.0
        ),
        "Top": (
            torch.cat([
                edge, torch.ones_like(edge), time
            ], dim=1),
            25.0
        )
    }

    print("\n2. BOUNDARY CONDITIONS")

    for name, (coords, expected) in boundaries.items():

        predictions = predict(coords)

        mae = torch.mean(
            torch.abs(predictions - expected)
        ).item()

        print(
            f"{name:8s} | "
            f"Expected: {expected:.1f}°C | "
            f"Predicted mean: {predictions.mean().item():.2f}°C | "
            f"MAE: {mae:.4f}°C"
        )

    # 3. Physics residual validation
    physics_coords = torch.rand(
        n, 3, device=device
    )

    residual = dimensionless_heat_equation_residual(
        model, physics_coords
    )

    physics_mse = torch.mean(
        residual ** 2
    ).item()

    print("\n3. PHYSICS VALIDATION")
    print(f"Mean squared PDE residual: {physics_mse:.8f}")

    print("\n" + "=" * 45)
    print("Validation completed.")


if __name__ == "__main__":
    main()
