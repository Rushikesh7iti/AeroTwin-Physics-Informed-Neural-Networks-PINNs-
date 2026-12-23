
import torch


def generate_collocation_points(
    n_points=10000,
    x_bounds=(0.0, 1.0),
    y_bounds=(0.0, 1.0),
    t_bounds=(0.0, 1.0),
    device="cpu",
    dtype=torch.float32,
    seed=None
):
    """
    Generate random collocation points for PINN training.

    Each point contains:
        x: Spatial coordinate
        y: Spatial coordinate
        t: Time coordinate

    Returns:
        Tensor of shape (n_points, 3)
    """

    # Validate number of points
    if not isinstance(n_points, int) or isinstance(n_points, bool):
        raise TypeError("n_points must be an integer")

    if n_points <= 0:
        raise ValueError("n_points must be greater than zero")

    # Validate coordinate bounds
    bounds = [x_bounds, y_bounds, t_bounds]

    for bound in bounds:
        if len(bound) != 2:
            raise ValueError("Each bound must contain two values")

        lower, upper = bound

        if not (
            torch.isfinite(torch.tensor(float(lower)))
            and torch.isfinite(torch.tensor(float(upper)))
        ):
            raise ValueError("Bounds must be finite")

        if lower >= upper:
            raise ValueError("Lower bound must be smaller than upper bound")

    # Generate reproducible random numbers
    generator = torch.Generator(device="cpu")

    if seed is not None:
        generator.manual_seed(seed)

    random_points = torch.rand(
        (n_points, 3),
        generator=generator,
        dtype=dtype
    )

    # Define coordinate limits
    lower_bounds = torch.tensor(
        [x_bounds[0], y_bounds[0], t_bounds[0]],
        dtype=dtype
    )

    upper_bounds = torch.tensor(
        [x_bounds[1], y_bounds[1], t_bounds[1]],
        dtype=dtype
    )

    # Scale random points to the required domain
    points = lower_bounds + random_points * (
        upper_bounds - lower_bounds
    )

    return points.to(device)
