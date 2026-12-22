
import torch
import torch.optim as optim

from aerotwin.physics.heat_equation import heat_equation_residual


class PINNTrainer:
    """
    Trainer for Physics-Informed Neural Networks.

    Trains the PINN using the heat equation residual.
    """

    def __init__(
        self,
        model,
        learning_rate=0.001,
        rho=1.0,
        cp=1000.0,
        conductivity=0.5,
        heat_source=0.0
    ):
        self.model = model

        self.rho = rho
        self.cp = cp
        self.conductivity = conductivity
        self.heat_source = heat_source

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.loss_history = []

    def physics_loss(self, coords):

        residual = heat_equation_residual(
            self.model,
            coords,
            self.rho,
            self.cp,
            self.conductivity,
            self.heat_source
        )

        return torch.mean(residual ** 2)

    def train_step(self, coords):

        self.model.train()

        self.optimizer.zero_grad()

        loss = self.physics_loss(coords)

        loss.backward()

        self.optimizer.step()

        return loss.item()

    def train(self, coords, epochs=1000):

        for epoch in range(epochs):

            loss = self.train_step(coords)

            self.loss_history.append(loss)

            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}], "
                    f"Loss: {loss:.6f}"
                )

        return self.loss_history
