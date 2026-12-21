"""Unit tests for Optimal-Transport Flow Matching, Iso-NFE ODE Solvers, and DDPM/DDIM."""

from __future__ import annotations

import math

import pytest
import torch

from src.flow.cfm import ConditionalFlowMatching, ot_noise_coupling
from src.flow.ddpm import DDPMScheduler
from src.flow.solvers import sample_ode


def test_ot_noise_coupling_reduces_transport_cost() -> None:
    torch.manual_seed(0)
    x0 = torch.randn(32, 4, 8, 8)
    x1 = torch.randn(32, 4, 8, 8) * 2.0 + 1.0

    raw_cost = (x1 - x0).pow(2).sum(dim=(1, 2, 3)).mean().item()
    x0_coupled = ot_noise_coupling(x0, x1)
    ot_cost = (x1 - x0_coupled).pow(2).sum(dim=(1, 2, 3)).mean().item()

    assert x0_coupled.shape == x0.shape
    assert ot_cost <= raw_cost + 1e-5


def test_cfm_interpolation_and_loss() -> None:
    cfm = ConditionalFlowMatching(coupling="ot", timestep_sampling="logit_normal")
    x0 = torch.zeros(4, 4, 8, 8)
    x1 = torch.ones(4, 4, 8, 8) * 3.0

    xt_0, ut_0 = cfm.interpolate(x0, x1, torch.zeros(4))
    xt_1, ut_1 = cfm.interpolate(x0, x1, torch.ones(4))

    assert torch.allclose(xt_0, x0)
    assert torch.allclose(xt_1, x1)
    assert torch.allclose(ut_0, x1 - x0)
    assert torch.allclose(ut_1, x1 - x0)

    loss, metrics = cfm.compute_loss(lambda xt, t: torch.zeros_like(xt), x1, noise=x0)
    assert math.isclose(loss.item(), 9.0, rel_tol=1e-4)
    assert "loss_t_mid" in metrics


@pytest.mark.parametrize("solver", ["euler", "midpoint", "heun", "rk4"])
@pytest.mark.parametrize("nfe", [4, 5, 8])
def test_iso_nfe_accounting_exact(solver: str, nfe: int) -> None:
    res = sample_ode(
        velocity_fn=lambda x, t: -0.5 * x,
        shape=(2, 4, 8, 8),
        device=torch.device("cpu"),
        solver=solver,
        nfe=nfe,
        return_trajectory=True,
    )
    assert res.actual_nfe == nfe
    assert res.samples.shape == (2, 4, 8, 8)
    assert res.trajectory is not None and len(res.trajectory) == res.num_steps + 1


def test_higher_order_solvers_outperform_euler_at_iso_nfe() -> None:
    """Integrate dx/dt = x from t=0 to t=1 with x(0)=1 -> exact solution x(1) = e."""
    init = torch.ones(1, 1, 1, 1)
    exact = math.e

    err_euler = abs(
        sample_ode(lambda x, t: x, (1, 1, 1, 1), torch.device("cpu"), "euler", nfe=8, noise=init)
        .samples.item()
        - exact
    )
    err_heun = abs(
        sample_ode(lambda x, t: x, (1, 1, 1, 1), torch.device("cpu"), "heun", nfe=8, noise=init)
        .samples.item()
        - exact
    )
    err_rk4 = abs(
        sample_ode(lambda x, t: x, (1, 1, 1, 1), torch.device("cpu"), "rk4", nfe=8, noise=init)
        .samples.item()
        - exact
    )

    assert err_heun < err_euler
    assert err_rk4 < err_heun


def test_ddpm_loss_and_ddim_sampling() -> None:
    ddpm = DDPMScheduler(num_timesteps=100, beta_schedule="cosine", prediction_type="epsilon")
    x_start = torch.randn(4, 4, 8, 8)
    loss, _ = ddpm.compute_loss(lambda x, t: torch.zeros_like(x), x_start)
    assert loss.item() > 0.0

    res = ddpm.sample_ddim(
        eps_fn=lambda x, t: torch.zeros_like(x),
        shape=(2, 4, 8, 8),
        device=torch.device("cpu"),
        nfe=5,
        return_trajectory=True,
    )
    assert res.actual_nfe == 5
    assert res.samples.shape == (2, 4, 8, 8)
    assert res.trajectory is not None and len(res.trajectory) == 6
