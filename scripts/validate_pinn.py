
import sys
from pathlib import Path

import torch

# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.pinn.model import PINN
from aerotwin.physics.heat_equation import (
    dimensionless_heat_equation_residual
)


def load_model_checkpoint(checkpoint_path, device):
    """Load a bounded PINN and its training metadata from a checkpoint."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model = PINN(
        input_dim=checkpoint.get("input_dim", 3),
        output_dim=checkpoint.get("output_dim", 1),
        hidden_layers=checkpoint.get("hidden_layers", 4),
        neurons=checkpoint.get("neurons", 64),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def main():

    torch.manual_seed(123)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAEROTWIN - EXPERIMENT 5 VALIDATION")
    print("=" * 55)
    print(f"Device: {device}")

    # --------------------------------------------------
    # 1. Load Experiment 5 checkpoint
    # --------------------------------------------------

    checkpoint_path = (
        PROJECT_ROOT
        / "outputs"
        / "pinn_experiment5.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model, checkpoint = load_model_checkpoint(checkpoint_path, device)

    temperature_min = checkpoint["temperature_min"]
    temperature_max = checkpoint["temperature_max"]

    temperature_difference = (
        temperature_max - temperature_min
    )

    print(f"Checkpoint loaded: {checkpoint_path.name}")

    # Convert normalized temperature to Celsius
    def to_celsius(normalized_temperature):
        return (
            temperature_min
            + temperature_difference * normalized_temperature
        )

    # --------------------------------------------------
    # 2. Validate initial condition
    # --------------------------------------------------

    n_initial = 1000

    initial_coords = torch.rand(
        (n_initial, 3),
        device=device
    )

    # Avoid corners and set initial time to zero
    initial_coords[:, 0:2] = (
        0.001
        + 0.998 * initial_coords[:, 0:2]
    )

    initial_coords[:, 2] = 0.0

    expected_initial = torch.full(
        (n_initial, 1),
        temperature_min,
        device=device
    )

    with torch.no_grad():
        predicted_initial = to_celsius(
            model(initial_coords)
        )

    initial_mae = torch.mean(
        torch.abs(predicted_initial - expected_initial)
    ).item()

    initial_mean = predicted_initial.mean().item()

    print("\n1. INITIAL CONDITION")
    print(f"Expected temperature: {temperature_min:.1f}°C")
    print(f"Mean predicted temperature: {initial_mean:.4f}°C")
    print(f"Mean absolute error: {initial_mae:.6f}°C")

    # --------------------------------------------------
    # 3. Validate boundary conditions
    # --------------------------------------------------

    n_boundary = 1000

    edge = torch.linspace(
        0.001,
        0.999,
        n_boundary,
        device=device
    ).reshape(-1, 1)

    # Include both the initial instant and later boundary times.
    time = torch.linspace(0.0, 1.0, n_boundary, device=device).reshape(-1, 1)

    # Left boundary: x = 0, expected 100°C
    left_coords = torch.cat(
        [
            torch.zeros_like(edge),
            edge,
            time
        ],
        dim=1
    )

    # Right boundary: x = 1, expected 25°C
    right_coords = torch.cat(
        [
            torch.ones_like(edge),
            edge,
            time
        ],
        dim=1
    )

    # Bottom boundary: y = 0, expected 25°C
    bottom_coords = torch.cat(
        [
            edge,
            torch.zeros_like(edge),
            time
        ],
        dim=1
    )

    # Top boundary: y = 1, expected 25°C
    top_coords = torch.cat(
        [
            edge,
            torch.ones_like(edge),
            time
        ],
        dim=1
    )

    boundary_tests = {
        "Left": (left_coords, temperature_max),
        "Right": (right_coords, temperature_min),
        "Bottom": (bottom_coords, temperature_min),
        "Top": (top_coords, temperature_min)
    }

    # The left edge is prescribed at 100 C at the exact initial instant.
    left_at_zero = left_coords.clone()
    left_at_zero[:, 2] = 0.0
    boundary_tests["Left t=0"] = (left_at_zero, temperature_max)

    print("\n2. BOUNDARY CONDITIONS")

    boundary_results = {}

    with torch.no_grad():

        for name, (boundary_coords, expected) in (
            boundary_tests.items()
        ):

            predicted = to_celsius(
                model(boundary_coords)
            )

            expected_tensor = torch.full_like(
                predicted,
                expected
            )

            mae = torch.mean(
                torch.abs(predicted - expected_tensor)
            ).item()

            mean_prediction = predicted.mean().item()

            boundary_results[name] = mae

            print(
                f"{name:<8} | "
                f"Expected: {expected:.1f}°C | "
                f"Predicted mean: {mean_prediction:.4f}°C | "
                f"MAE: {mae:.6f}°C"
            )

    # --------------------------------------------------
    # 4. Validate physics equation
    # --------------------------------------------------

    physics_coords = torch.rand(
        (2000, 3),
        device=device
    )

    # Avoid evaluating the exact initial instant
    physics_coords[:, 2] = (
        0.001
        + 0.999 * physics_coords[:, 2]
    )

    # PDE residual requires automatic differentiation.
    # Do not place this calculation inside no_grad().
    residual = dimensionless_heat_equation_residual(
        model,
        physics_coords
    )

    physics_mse = torch.mean(
        residual ** 2
    ).item()

    print("\n3. PHYSICS VALIDATION")
    print(
        f"Mean squared PDE residual: {physics_mse:.8f}"
    )

    # --------------------------------------------------
    # 5. Predicted temperature range
    # --------------------------------------------------

    range_coords = torch.rand(
        (5000, 3),
        device=device
    )

    with torch.no_grad():
        predicted_range = to_celsius(
            model(range_coords)
        )

    minimum_temperature = predicted_range.min().item()
    maximum_temperature = predicted_range.max().item()

    print("\n4. PREDICTED TEMPERATURE RANGE")
    print(f"Minimum: {minimum_temperature:.4f}°C")
    print(f"Maximum: {maximum_temperature:.4f}°C")

    # --------------------------------------------------
    # 6. Final summary
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("EXPERIMENT 5 VALIDATION COMPLETED")
    print("=" * 55)

    print("\nBoundary MAE summary:")

    for name, mae in boundary_results.items():
        print(f"{name:<8}: {mae:.6f}°C")

    print(f"\nInitial MAE: {initial_mae:.6f}°C")
    print(f"PDE residual: {physics_mse:.8f}")

    print("\nValidation completed successfully.")


if __name__ == "__main__":
    main()
