# AeroTwin-Physics-Informed-Neural-Networks-PINNs-
A physics-informed digital twin in aerospace—often referred to as an AeroTwin—combines Physics-Informed Neural Networks (PINNs) with live sensor or simulation data to create a fast, physically accurate virtual replica of an aircraft, engine, or aerodynamic system.

## Metal plate heat model

The current demonstration models a unit-square plate with normalized coordinates `x*=x/L` and `y*=y/L`, where `L=1 m`. Temperature is normalized as `u=(T-25)/75`, and dimensionless time is `tau=alpha*t/L^2`. With `k=0.5 W/(m K)`, `rho=1 kg/m^3`, and `cp=1000 J/(kg K)`, the diffusivity is `alpha=k/(rho cp)=0.0005 m^2/s`; therefore `tau=1` represents 2000 seconds. Under these assumptions the PDE is `u_tau = u_xx + u_yy`.

The interior starts at 25 °C. The left edge is 100 °C for all times, including `tau=0`; the other three edges are 25 °C. The edge samples omit the four corner points because the left-edge and horizontal-edge prescriptions assign different temperatures at the two left corners. Initial-condition samples omit the plate edges. Experiment 5 is stored in `outputs/pinn_experiment5.pt`; validate it with `python scripts/validate_pinn.py` and render its five time snapshots with `python scripts/visualize_results.py`.
