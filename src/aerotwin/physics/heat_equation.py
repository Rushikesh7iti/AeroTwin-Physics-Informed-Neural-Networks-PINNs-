
import torch


def heat_equation_residual(
    model,
    coords,
    rho,
    cp,
    conductivity,
    heat_source=0.0
):
    """
    Calculate the physics residual for transient
    2D heat conduction.

    Inputs:
        model: Neural network predicting temperature
        coords: Tensor containing x, y, t coordinates
        rho: Material density
        cp: Specific heat capacity
        conductivity: Thermal conductivity
        heat_source: Internal heat generation

    Returns:
        Heat equation residual
    """

    # Enable automatic differentiation
    coords = coords.clone().detach().requires_grad_(True)

    # Predict temperature using the neural network
    T = model(coords)

    # Calculate first-order derivatives
    gradients = torch.autograd.grad(
        outputs=T,
        inputs=coords,
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )[0]

    # First derivatives
    T_x = gradients[:, 0:1]
    T_y = gradients[:, 1:2]
    T_t = gradients[:, 2:3]

    # Calculate second-order derivatives
    T_xx = torch.autograd.grad(
        outputs=T_x,
        inputs=coords,
        grad_outputs=torch.ones_like(T_x),
        create_graph=True
    )[0][:, 0:1]

    T_yy = torch.autograd.grad(
        outputs=T_y,
        inputs=coords,
        grad_outputs=torch.ones_like(T_y),
        create_graph=True
    )[0][:, 1:2]

    # Transient heat conduction equation
    residual = (
        rho * cp * T_t
        - conductivity * (T_xx + T_yy)
        - heat_source
    )

    return residual
