"""Optimal-Transport Conditional Flow Matching (OT-CFM) and Rectified Flow.

References:
- Lipman et al. (2023), "Flow Matching for Generative Modeling" (ICLR 2023)
- Tong et al. (2023), "Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport"
- Liu et al. (2023), "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"
- Esser et al. (2024), "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis" (SD3)
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def ot_noise_coupling(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Permute Gaussian noise x0 to minimize transport cost E[||x1 - x0||^2] within a mini-batch.

    Crucially, ONLY x0 is permuted while x1 stays fixed at its original batch indices.
    Because x0 ~ N(0, I) is independent of text conditioning c, permuting x0 preserves
    both the standard normal prior marginal and the exact conditional pairing (x1, c).
    """
    batch_size = x0.shape[0]
    if batch_size <= 1:
        return x0

    x0_flat = x0.detach().reshape(batch_size, -1).float()
    x1_flat = x1.detach().reshape(batch_size, -1).float()

    # Pairwise squared Euclidean cost matrix [B, B]: ||x0_i - x1_j||^2
    cost_matrix = torch.cdist(x0_flat, x1_flat, p=2.0).pow(2).cpu().numpy()
    if not np.isfinite(cost_matrix).all():
        return x0

    # Exact Monge assignment over uniform empirical marginals (1/B)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    # Map target index j (col_ind) -> assigned noise index i (row_ind)
    perm = np.empty(batch_size, dtype=np.int64)
    perm[col_ind] = row_ind
    perm_tensor = torch.as_tensor(perm, device=x0.device, dtype=torch.long)
    return x0.index_select(0, perm_tensor)


class ConditionalFlowMatching:
    """Linear / Optimal-Transport Conditional Flow Matching objective.

    Convention:
      - t = 0: Prior Gaussian noise x_0 ~ N(0, I)
      - t = 1: Target data latent x_1 ~ p_data
      - Path:  x_t = (1 - (1 - sigma_min) * t) * x_0 + t * x_1
      - Velocity target: u_t = x_1 - (1 - sigma_min) * x_0
    """

    def __init__(
        self,
        coupling: str = "ot",
        timestep_sampling: str = "logit_normal",
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
        sigma_min: float = 0.0,
    ) -> None:
        if coupling not in {"ot", "independent"}:
            raise ValueError(f"Unsupported coupling '{coupling}'. Expected 'ot' or 'independent'.")
        if timestep_sampling not in {"logit_normal", "uniform"}:
            raise ValueError(
                f"Unsupported timestep_sampling '{timestep_sampling}'. "
                "Expected 'logit_normal' or 'uniform'."
            )
        self.coupling = coupling
        self.timestep_sampling = timestep_sampling
        self.logit_mean = logit_mean
        self.logit_std = logit_std
        self.sigma_min = sigma_min

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample continuous timesteps t in (0, 1)."""
        if self.timestep_sampling == "logit_normal":
            normal_samples = torch.randn(batch_size, device=device) * self.logit_std + self.logit_mean
            t = torch.sigmoid(normal_samples)
        else:
            t = torch.rand(batch_size, device=device)
        return t.clamp(1e-5, 1.0 - 1e-5)

    def interpolate(
        self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute interpolated state x_t and conditional target velocity u_t."""
        t_view = t.view(-1, *([1] * (x1.ndim - 1)))
        alpha = 1.0 - (1.0 - self.sigma_min) * t_view
        xt = alpha * x0 + t_view * x1
        ut = x1 - (1.0 - self.sigma_min) * x0
        return xt, ut

    def compute_loss(
        self,
        velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        x1: torch.Tensor,
        noise: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute CFM velocity matching MSE loss and stratified diagnostics.

        Args:
            velocity_fn: Callable `(x_t, t) -> v_pred` with conditioning bound.
            x1: Target clean latents `[B, C, H, W]`.
            noise: Optional starting noise `x_0`; defaults to `torch.randn_like(x1)`.
            timesteps: Optional pre-sampled `t` in `[B]`.
        """
        batch_size = x1.shape[0]
        device = x1.device

        x0 = torch.randn_like(x1) if noise is None else noise
        if self.coupling == "ot":
            x0 = ot_noise_coupling(x0, x1)

        t = self.sample_timesteps(batch_size, device) if timesteps is None else timesteps
        xt, ut = self.interpolate(x0, x1, t)

        vt = velocity_fn(xt, t)
        per_sample_mse = F.mse_loss(vt.float(), ut.float(), reduction="none").mean(
            dim=tuple(range(1, x1.ndim))
        )
        loss = per_sample_mse.mean()

        with torch.no_grad():
            t_detached = t.detach()
            mse_detached = per_sample_mse.detach()
            low_mask = t_detached < 0.33
            mid_mask = (t_detached >= 0.33) & (t_detached < 0.67)
            high_mask = t_detached >= 0.67
            metrics = {
                "loss": float(loss.detach().item()),
                "loss_t_low": float(mse_detached[low_mask].mean().item()) if low_mask.any() else 0.0,
                "loss_t_mid": float(mse_detached[mid_mask].mean().item()) if mid_mask.any() else 0.0,
                "loss_t_high": float(mse_detached[high_mask].mean().item()) if high_mask.any() else 0.0,
            }

        return loss, metrics
