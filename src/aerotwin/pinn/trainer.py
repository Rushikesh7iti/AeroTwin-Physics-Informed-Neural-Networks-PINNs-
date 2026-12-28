
import torch
import torch.optim as optim


from aerotwin.physics.heat_equation import (
    dimensionless_heat_equation_residual
)


class PINNTrainer:
    """
    Trainer for Physics-Informed Neural Networks.

    Uses three loss components:
        1. Physics loss
        2. Initial-condition loss
        3. Boundary-condition loss

    Uses ReduceLROnPlateau to adjust the learning
    rate when training loss stops improving.
    """

    def __init__(
        self,
        model,
        learning_rate=0.001,
        rho=1.0,
        cp=1000.0,
        conductivity=0.5,
        heat_source=0.0,
        lambda_physics=1.0,
        lambda_initial=10.0,
        lambda_boundary=10.0,
        scheduler_factor=0.5,
        scheduler_patience=150,
        minimum_learning_rate=1e-5
    ):

        self.model = model

        self.rho = rho
        self.cp = cp
        self.conductivity = conductivity
        self.heat_source = heat_source

        self.lambda_physics = lambda_physics
        self.lambda_initial = lambda_initial
        self.lambda_boundary = lambda_boundary

        # Adam optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        # Learning-rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=scheduler_factor,
            patience=scheduler_patience,
            threshold=1e-4,
            min_lr=minimum_learning_rate
        )

        # Training histories
        self.loss_history = []
        self.loss_components_history = []
        self.learning_rate_history = []

        # Latest loss values
        self.last_losses = {
            "physics": 0.0,
            "initial": 0.0,
            "boundary": 0.0,
            "total": 0.0
        }

    # -----------------------------------------
    # Physics loss
    # -----------------------------------------

    def physics_loss(self, coords):

        residual = dimensionless_heat_equation_residual(
            self.model,
            coords
        )

        return torch.mean(residual ** 2)

    # -----------------------------------------
    # Initial condition loss
    # -----------------------------------------

    def initial_loss(
        self,
        initial_coords,
        initial_temperature
    ):

        predicted = self.model(initial_coords)

        return torch.mean(
            (predicted - initial_temperature) ** 2
        )

    # -----------------------------------------
    # Boundary condition loss
    # -----------------------------------------

    def boundary_loss(
        self,
        boundary_coords,
        boundary_temperature
    ):

        predicted = self.model(boundary_coords)

        return torch.mean(
            (predicted - boundary_temperature) ** 2
        )

    # -----------------------------------------
    # Single training step
    # -----------------------------------------

    def train_step(
        self,
        coords,
        initial_coords=None,
        initial_temperature=None,
        boundary_coords=None,
        boundary_temperature=None
    ):

        self.model.train()

        self.optimizer.zero_grad()

        # Physics loss
        loss_physics = self.physics_loss(coords)

        # Initial condition loss
        loss_initial = torch.zeros(
            (),
            device=coords.device
        )

        if initial_coords is not None:

            if initial_temperature is None:
                raise ValueError(
                    "initial_temperature is required "
                    "when initial_coords is provided"
                )

            loss_initial = self.initial_loss(
                initial_coords,
                initial_temperature
            )

        # Boundary condition loss
        loss_boundary = torch.zeros(
            (),
            device=coords.device
        )

        if boundary_coords is not None:

            if boundary_temperature is None:
                raise ValueError(
                    "boundary_temperature is required "
                    "when boundary_coords is provided"
                )

            loss_boundary = self.boundary_loss(
                boundary_coords,
                boundary_temperature
            )

        # Weighted total loss
        total_loss = (
            self.lambda_physics * loss_physics
            + self.lambda_initial * loss_initial
            + self.lambda_boundary * loss_boundary
        )

        # Record individual losses
        self.last_losses = {
            "physics": loss_physics.item(),
            "initial": loss_initial.item(),
            "boundary": loss_boundary.item(),
            "total": total_loss.item()
        }

        # Backpropagation
        total_loss.backward()

        # Update model parameters
        self.optimizer.step()

        return total_loss.item()

    # -----------------------------------------
    # Complete training loop
    # -----------------------------------------

    def train(
        self,
        coords,
        epochs=1000,
        initial_coords=None,
        initial_temperature=None,
        boundary_coords=None,
        boundary_temperature=None
    ):

        for epoch in range(epochs):

            loss = self.train_step(
                coords=coords,
                initial_coords=initial_coords,
                initial_temperature=initial_temperature,
                boundary_coords=boundary_coords,
                boundary_temperature=boundary_temperature
            )

            # Adjust learning rate based on loss
            self.scheduler.step(loss)

            # Record total loss
            self.loss_history.append(loss)

            # Record individual losses
            self.loss_components_history.append(
                self.last_losses.copy()
            )

            # Record current learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]

            self.learning_rate_history.append(current_lr)

            # Display training progress
            if (epoch + 1) % 100 == 0:

                print(
                    f"Epoch [{epoch + 1}/{epochs}] | "
                    f"Total: {self.last_losses['total']:.6f} | "
                    f"Physics: {self.last_losses['physics']:.6f} | "
                    f"Initial: {self.last_losses['initial']:.6f} | "
                    f"Boundary: {self.last_losses['boundary']:.6f} | "
                    f"LR: {current_lr:.7f}"
                )

        return self.loss_history
