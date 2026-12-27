
import torch
import torch.optim as optim

from aerotwin.physics.heat_equation import (
    dimensionless_heat_equation_residual
)


class PINNTrainer:
    """
    PINN trainer using physics, initial-condition,
    and boundary-condition losses.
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
        lambda_boundary=10.0
    ):
        self.model = model

        self.rho = rho
        self.cp = cp
        self.conductivity = conductivity
        self.heat_source = heat_source

        self.lambda_physics = lambda_physics
        self.lambda_initial = lambda_initial
        self.lambda_boundary = lambda_boundary

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.loss_history = []

    def physics_loss(self, coords):
        residual = dimensionless_heat_equation_residual(
            self.model,
            coords
        )

        return torch.mean(residual ** 2)

    def initial_loss(self, initial_coords, initial_temperature):
        predicted = self.model(initial_coords)

        return torch.mean(
            (predicted - initial_temperature) ** 2
        )

    def boundary_loss(self, boundary_coords, boundary_temperature):
        predicted = self.model(boundary_coords)

        return torch.mean(
            (predicted - boundary_temperature) ** 2
        )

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

        loss_physics = self.physics_loss(coords)

        loss_initial = torch.zeros(
            (), device=coords.device
        )

        if initial_coords is not None:
            loss_initial = self.initial_loss(
                initial_coords,
                initial_temperature
            )

        loss_boundary = torch.zeros(
            (), device=coords.device
        )

        if boundary_coords is not None:
            loss_boundary = self.boundary_loss(
                boundary_coords,
                boundary_temperature
            )

        total_loss = (
            self.lambda_physics * loss_physics
            + self.lambda_initial * loss_initial
            + self.lambda_boundary * loss_boundary
        )

        total_loss.backward()
        self.optimizer.step()

        return total_loss.item()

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
                coords,
                initial_coords,
                initial_temperature,
                boundary_coords,
                boundary_temperature
            )

            self.loss_history.append(loss)

            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}], "
                    f"Loss: {loss:.6f}"
                )

        return self.loss_history
