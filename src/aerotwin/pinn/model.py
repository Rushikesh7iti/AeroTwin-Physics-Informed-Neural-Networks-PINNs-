
import torch
import torch.nn as nn


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for 2D heat conduction.

    Inputs:
        x, y: Normalized spatial coordinates
        t: Normalized time coordinate

    Output:
        Normalized temperature between 0 and 1.

    Sigmoid activation ensures the predicted normalized
    temperature remains within the physical range.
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

        # Final linear layer
        layers.append(nn.Linear(neurons, output_dim))

        self.network = nn.Sequential(*layers)

        # Bounded output activation
        self.output_activation = nn.Sigmoid()

        self.initialize_weights()

    def initialize_weights(self):
        """
        Xavier initialization for all linear layers.
        """
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, coords):
        """
        Args:
            coords: Tensor of shape (N, 3)

        Returns:
            Normalized temperature in [0, 1].
        """
        raw_output = self.network(coords)

        return self.output_activation(raw_output)
