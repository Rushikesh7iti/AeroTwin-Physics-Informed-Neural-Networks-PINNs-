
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
    Original dimensional transient 2D heat equation.
    Retained for backward compatibility and testing.
    """

    coords = coords.clone().detach().requires_grad_(True)

    T = model(coords)

    gradients = torch.autograd.grad(
        outputs=T,
        inputs=coords,
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )[0]

    T_x = gradients[:, 0:1]
    T_y = gradients[:, 1:2]
    T_t = gradients[:, 2:3]

    T_xx = torch.autograd.grad(
        T_x, coords,
        grad_outputs=torch.ones_like(T_x),
        create_graph=True
    )[0][:, 0:1]

    T_yy = torch.autograd.grad(
        T_y, coords,
        grad_outputs=torch.ones_like(T_y),
        create_graph=True
    )[0][:, 1:2]

    residual = (
        rho * cp * T_t
        - conductivity * (T_xx + T_yy)
        - heat_source
    )

    return residual


def dimensionless_heat_equation_residual(model, coords):
    """
    Dimensionless heat equation:

        u_tau = u_xx + u_yy

    Inputs: x, y, dimensionless time tau.
    Output: normalized temperature u.
    """

    coords = coords.clone().detach().requires_grad_(True)

    u = model(coords)

    gradients = torch.autograd.grad(
        outputs=u,
        inputs=coords,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    u_x = gradients[:, 0:1]
    u_y = gradients[:, 1:2]
    u_tau = gradients[:, 2:3]

    u_xx = torch.autograd.grad(
        u_x, coords,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0][:, 0:1]

    u_yy = torch.autograd.grad(
        u_y, coords,
        grad_outputs=torch.ones_like(u_y),
        create_graph=True
    )[0][:, 1:2]

    return u_tau - u_xx - u_yy
