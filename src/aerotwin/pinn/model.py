
import torch
import torch.nn as nn


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for
    predicting temperature distribution.

    Inputs:
        x, y: Spatial coordinates
        t: Time coordinate

    Output:
        Predicted temperature
    """

    def __init__(
        self,
        input_dim=3,
        output_dim=1,
        hidden_layers=4,
        neurons=64
    ):
        super(PINN, self).__init__()

        layers = []

        # Input layer
        layers.append(nn.Linear(input_dim, neurons))
        layers.append(nn.Tanh())

        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons, neurons))
            layers.append(nn.Tanh())

        # Output layer
        layers.append(nn.Linear(neurons, output_dim))

        self.network = nn.Sequential(*layers)

        # Xavier weight initialization
        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, coords):
        """
        Forward propagation.

        Args:
            coords: Tensor of shape (N, 3)

        Returns:
            Predicted temperature of shape (N, 1)
        """
        return self.network(coords)
