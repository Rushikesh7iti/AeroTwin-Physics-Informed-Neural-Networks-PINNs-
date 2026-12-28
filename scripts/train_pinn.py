
import sys
from pathlib import Path

import torch

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.data.collocation import generate_collocation_points
from aerotwin.data.conditions import generate_training_conditions
from aerotwin.pinn.model import PINN
from aerotwin.pinn.trainer import PINNTrainer


def main():

    # --------------------------------------------------
    # 1. REPRODUCIBILITY AND DEVICE
    # --------------------------------------------------

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAEROTWIN - EXPERIMENT 5")
    print("Physically Bounded PINN Training")
    print("------------------------------------------")
    print(f"Device: {device}")

    # --------------------------------------------------
    # 2. INTERIOR COLLOCATION POINTS
    # --------------------------------------------------

    coords = generate_collocation_points(
        n_points=5000,
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 1.0),
        t_bounds=(0.0, 1.0),
        device=device,
        seed=42
    )

    # --------------------------------------------------
    # 3. INITIAL CONDITION
    # --------------------------------------------------
    # The interior plate initially has temperature 25°C.
    # The heated left edge is excluded from this condition.

    initial_coords, initial_temperature, boundary_coords, boundary_temperature = (
        generate_training_conditions(
            n_initial=1000,
            n_each_boundary=250,
            device=device,
            seed=43,
        )
    )

    print("\nTraining data:")
    print(f"Interior points: {len(coords)}")
    print(f"Initial points: {len(initial_coords)}")
    print(f"Boundary points: {len(boundary_coords)}")

    # --------------------------------------------------
    # 5. INITIALIZE BOUNDED PINN
    # --------------------------------------------------

    model = PINN(
        input_dim=3,
        output_dim=1,
        hidden_layers=4,
        neurons=64
    ).to(device)

    print("\nBounded PINN model initialized.")
    print("Output activation: Sigmoid")
    print("Normalized temperature range: [0, 1]")
    print("Physical temperature range: [25°C, 100°C]")

    # --------------------------------------------------
    # 6. INITIALIZE TRAINER
    # --------------------------------------------------

    trainer = PINNTrainer(
        model=model,
        learning_rate=0.0005,
        lambda_physics=1.0,
        lambda_initial=20.0,
        lambda_boundary=50.0
    )

    print("\nLoss weights:")
    print("Physics: 1.0")
    print("Initial: 20.0")
    print("Boundary: 50.0")

    # --------------------------------------------------
    # 7. TRAIN MODEL
    # --------------------------------------------------

    print("\nTraining started...\n")

    loss_history = trainer.train(
        coords=coords,
        epochs=2500,
        initial_coords=initial_coords,
        initial_temperature=initial_temperature,
        boundary_coords=boundary_coords,
        boundary_temperature=boundary_temperature
    )

    # --------------------------------------------------
    # 8. SAVE EXPERIMENT 5 CHECKPOINT
    # --------------------------------------------------

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "pinn_experiment5.pt"

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "loss_history": loss_history,
        "loss_components_history": getattr(
            trainer,
            "loss_components_history",
            []
        ),
        "temperature_min": 25.0,
        "temperature_max": 100.0,
        "input_dim": 3,
        "output_dim": 1,
        "hidden_layers": 4,
        "neurons": 64,
        "learning_rate": 0.0005,
        "epochs": 2500,
        "lambda_physics": 1.0,
        "lambda_initial": 20.0,
        "lambda_boundary": 50.0,
        "characteristic_time_seconds": 2000.0,
        "length_scale_metres": 1.0,
        "diffusivity_m2_per_s": 0.0005,
        "dimensionless_pde": "u_tau = u_xx + u_yy",
        "corner_convention": "Corner points excluded because prescribed edge temperatures conflict.",
        "experiment": 5
    }

    torch.save(checkpoint, model_path)

    # --------------------------------------------------
    # 9. TRAINING SUMMARY
    # --------------------------------------------------

    print("\n------------------------------------------")
    print("EXPERIMENT 5 TRAINING COMPLETED")
    print("------------------------------------------")

    print(f"Initial total loss: {loss_history[0]:.6f}")
    print(f"Final total loss: {loss_history[-1]:.6f}")

    if hasattr(trainer, "last_losses"):
        print("\nFinal individual losses:")

        for name, value in trainer.last_losses.items():
            print(f"{name.capitalize()}: {value:.8f}")

    print(f"\nCheckpoint saved: {model_path}")


if __name__ == "__main__":
    main()
