
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.pinn.model import PINN


def main():

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("AeroTwin - Temperature Visualization")
    print("------------------------------------")

    # Load the bounded Experiment 5 checkpoint
    checkpoint_path = (
        PROJECT_ROOT / "outputs" / "pinn_experiment5.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run scripts/train_pinn.py first."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Reconstruct model
    model = PINN(
        input_dim=3,
        output_dim=1,
        hidden_layers=4,
        neurons=64
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Model loaded successfully.")

    # Generate spatial grid
    resolution = 100

    x = torch.linspace(
        0.0, 1.0, resolution, device=device
    )

    y = torch.linspace(
        0.0, 1.0, resolution, device=device
    )

    X, Y = torch.meshgrid(
        x, y, indexing="xy"
    )

    # Dimensionless time values
    times = [0.0, 0.25, 0.5, 0.75, 1.0]

    # Physical characteristic time
    characteristic_time = checkpoint.get(
        "characteristic_time_seconds", 2000.0
    )

    # Temperature conversion parameters
    temperature_min = checkpoint.get(
        "temperature_min", 25.0
    )

    temperature_max = checkpoint.get(
        "temperature_max", 100.0
    )

    fig, axes = plt.subplots(
        1, len(times), figsize=(18, 4.5), constrained_layout=True
    )

    last_contour = None

    for i, tau in enumerate(times):

        # Create time coordinate
        T = torch.full_like(X, tau)

        # Prepare model input
        coords = torch.stack(
            [
                X.reshape(-1),
                Y.reshape(-1),
                T.reshape(-1)
            ],
            dim=1
        )

        # Predict normalized temperature
        with torch.no_grad():
            normalized_temp = model(coords)

        # Convert normalized temperature to Celsius
        temperature = (
            temperature_min
            + (temperature_max - temperature_min)
            * normalized_temp
        )

        temperature = temperature.reshape(
            resolution, resolution
        ).cpu().numpy()

        # Convert dimensionless time to seconds
        physical_time = tau * characteristic_time

        # Plot temperature contour
        last_contour = axes[i].contourf(
            X.cpu().numpy(),
            Y.cpu().numpy(),
            temperature,
            levels=30,
            cmap="hot",
            vmin=temperature_min,
            vmax=temperature_max,
        )

        axes[i].set_title(
            f"Time = {physical_time:.0f} s"
        )

        axes[i].set_xlabel("X (m)")
        axes[i].set_ylabel("Y (m)")
        axes[i].set_aspect("equal")

    # Shared temperature colorbar
    fig.colorbar(
        last_contour,
        ax=axes,
        label="Temperature (°C)",
        shrink=0.85
    )

    fig.suptitle(
        "AeroTwin - 2D Metal Plate Temperature Distribution",
        fontsize=15
    )

    # Save visualization
    output_path = (
        PROJECT_ROOT
        / "outputs"
        / "temperature_distribution_experiment5.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nVisualization saved successfully!")
    print(f"Output: {output_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
