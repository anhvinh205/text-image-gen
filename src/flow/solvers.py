"""Deterministic ODE solvers for Flow Matching with strict Iso-NFE accounting.

Integrates dx/dt = v_theta(x, t) from t = 0 (Gaussian noise) to t = 1 (clean latent).
Supported solvers:
  - euler    (1st-order, 1 NFE / step)
  - midpoint (2nd-order explicit midpoint RK2, 2 NFE / step)
  - heun     (2nd-order predictor-corrector trapezoidal RK2, 2 NFE / step)
  - rk4      (4th-order classical Runge-Kutta, 4 NFE / step)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

SOLVER_EVALS_PER_STEP: dict[str, int] = {
    "euler": 1,
    "midpoint": 2,
    "heun": 2,
    "rk4": 4,
}


@dataclass
class ODESampleResult:
    samples: torch.Tensor
    actual_nfe: int
    num_steps: int
    trajectory: list[torch.Tensor] | None = None


@torch.no_grad()
def sample_ode(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
    device: torch.device,
    solver: str = "heun",
    nfe: int = 20,
    noise: torch.Tensor | None = None,
    return_trajectory: bool = False,
    dtype: torch.dtype = torch.float32,
) -> ODESampleResult:
    """Integrate the learned velocity field from t=0 to t=1 under an exact NFE budget.

    When `nfe` is not evenly divisible by the solver's evaluations-per-step (e.g. `nfe=5`
    with `heun` or `rk4`), the interval [0, 1] is partitioned proportionally across the
    full higher-order steps and finished with remainder Euler steps so total model calls
    equal `nfe` exactly.
    """
    solver = solver.lower()
    if solver not in SOLVER_EVALS_PER_STEP:
        raise ValueError(
            f"Unknown ODE solver '{solver}'. Valid choices: {list(SOLVER_EVALS_PER_STEP)}"
        )
    if nfe < 1:
        raise ValueError(f"nfe must be >= 1, got {nfe}")

    batch_size = shape[0]
    x = torch.randn(shape, device=device, dtype=dtype) if noise is None else noise.to(device, dtype)

    order_cost = SOLVER_EVALS_PER_STEP[solver]
    full_steps = nfe // order_cost
    rem_steps = nfe % order_cost

    # Build step schedule [(t_curr, dt, step_solver), ...] summing exactly to 1.0 and `nfe` calls
    total_weight = full_steps * order_cost + rem_steps
    schedule: list[tuple[float, float, str]] = []
    t_cursor = 0.0
    for _ in range(full_steps):
        dt = order_cost / total_weight
        schedule.append((t_cursor, dt, solver))
        t_cursor += dt
    for _ in range(rem_steps):
        dt = 1.0 / total_weight
        schedule.append((t_cursor, dt, "euler"))
        t_cursor += dt

    actual_nfe = 0
    trajectory: list[torch.Tensor] | None = [x.detach().cpu()] if return_trajectory else None

    def eval_v(state: torch.Tensor, t_scalar: float) -> torch.Tensor:
        nonlocal actual_nfe
        actual_nfe += 1
        t_batch = torch.full((batch_size,), min(max(t_scalar, 0.0), 1.0), device=device, dtype=dtype)
        return velocity_fn(state, t_batch).to(dtype)

    for t_curr, dt, step_method in schedule:
        if step_method == "euler":
            k1 = eval_v(x, t_curr)
            x = x + dt * k1

        elif step_method == "midpoint":
            k1 = eval_v(x, t_curr)
            x_mid = x + 0.5 * dt * k1
            k2 = eval_v(x_mid, t_curr + 0.5 * dt)
            x = x + dt * k2

        elif step_method == "heun":
            k1 = eval_v(x, t_curr)
            t_next = t_curr + dt
            if t_next >= 1.0 - 1e-7:
                # Standard final-step guard or full trapezoidal step at t=1
                x_pred = x + dt * k1
                k2 = eval_v(x_pred, 1.0 - 1e-5)
            else:
                x_pred = x + dt * k1
                k2 = eval_v(x_pred, t_next)
            x = x + 0.5 * dt * (k1 + k2)

        elif step_method == "rk4":
            k1 = eval_v(x, t_curr)
            k2 = eval_v(x + 0.5 * dt * k1, t_curr + 0.5 * dt)
            k3 = eval_v(x + 0.5 * dt * k2, t_curr + 0.5 * dt)
            t_end = min(t_curr + dt, 1.0 - 1e-5)
            k4 = eval_v(x + dt * k3, t_end)
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        if trajectory is not None:
            trajectory.append(x.detach().cpu())

    return ODESampleResult(
        samples=x,
        actual_nfe=actual_nfe,
        num_steps=len(schedule),
        trajectory=trajectory,
    )
