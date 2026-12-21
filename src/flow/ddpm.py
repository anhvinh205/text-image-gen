"""DDPM & DDIM baseline scheduler operating on the exact same continuous-time DiT backbone.

Enables a strictly controlled apples-to-apples ablation study against Flow Matching:
identical parameter count, identical latent dataset, identical optimizer, and identical NFE.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

from src.flow.solvers import ODESampleResult


def make_beta_schedule(schedule: str, num_timesteps: int = 1000) -> torch.Tensor:
    if schedule == "linear":
        scale = 1000.0 / num_timesteps
        return torch.linspace(scale * 1e-4, scale * 0.02, num_timesteps, dtype=torch.float64)
    if schedule == "cosine":
        # Nichol & Dhariwal (2021) cosine alpha_bar schedule
        s = 0.008
        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, min=1e-5, max=0.999)
    raise ValueError(f"Unknown beta schedule '{schedule}'. Expected 'cosine' or 'linear'.")


class DDPMScheduler:
    """Discrete-time DDPM training + arbitrary-NFE DDIM / strided-DDPM sampling."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        prediction_type: str = "epsilon",
    ) -> None:
        if prediction_type not in {"epsilon", "v_prediction"}:
            raise ValueError("prediction_type must be 'epsilon' or 'v_prediction'")
        self.num_timesteps = num_timesteps
        self.beta_schedule = beta_schedule
        self.prediction_type = prediction_type

        betas = make_beta_schedule(beta_schedule, num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas.float()
        self.alphas_cumprod = alphas_cumprod.float()
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).float()
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).float()

    def _extract(self, arr: torch.Tensor, indices: torch.Tensor, ndim: int) -> torch.Tensor:
        out = arr.to(indices.device).gather(0, indices)
        return out.view(-1, *([1] * (ndim - 1)))

    def q_sample(
        self, x_start: torch.Tensor, k: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, k, x_start.ndim)
        sqrt_omab = self._extract(self.sqrt_one_minus_alphas_cumprod, k, x_start.ndim)
        return sqrt_ab * x_start + sqrt_omab * noise

    def compute_loss(
        self,
        eps_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        x_start: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch_size = x_start.shape[0]
        device = x_start.device
        noise = torch.randn_like(x_start) if noise is None else noise
        k = torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)

        x_k = self.q_sample(x_start, k, noise)
        # Normalize discrete index k in [0, T-1] -> continuous t in [0, 1) for DiT time embed
        t_norm = k.float() / float(self.num_timesteps)

        pred = eps_fn(x_k, t_norm)
        if self.prediction_type == "epsilon":
            target = noise
        else:
            sqrt_ab = self._extract(self.sqrt_alphas_cumprod, k, x_start.ndim)
            sqrt_omab = self._extract(self.sqrt_one_minus_alphas_cumprod, k, x_start.ndim)
            target = sqrt_ab * noise - sqrt_omab * x_start

        per_sample_mse = F.mse_loss(pred.float(), target.float(), reduction="none").mean(
            dim=tuple(range(1, x_start.ndim))
        )
        loss = per_sample_mse.mean()

        with torch.no_grad():
            metrics = {
                "loss": float(loss.detach().item()),
                "loss_t_low": float(per_sample_mse[t_norm < 0.33].mean().item())
                if (t_norm < 0.33).any()
                else 0.0,
                "loss_t_mid": float(
                    per_sample_mse[(t_norm >= 0.33) & (t_norm < 0.67)].mean().item()
                )
                if ((t_norm >= 0.33) & (t_norm < 0.67)).any()
                else 0.0,
                "loss_t_high": float(per_sample_mse[t_norm >= 0.67].mean().item())
                if (t_norm >= 0.67).any()
                else 0.0,
            }
        return loss, metrics

    @torch.no_grad()
    def sample_ddim(
        self,
        eps_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        shape: tuple[int, ...],
        device: torch.device,
        nfe: int = 20,
        eta: float = 0.0,
        noise: torch.Tensor | None = None,
        return_trajectory: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> ODESampleResult:
        """Sample using DDIM (`eta=0.0`) or strided DDPM (`eta=1.0`) in exactly `nfe` steps."""
        if nfe < 1:
            raise ValueError(f"nfe must be >= 1, got {nfe}")

        batch_size = shape[0]
        x = torch.randn(shape, device=device, dtype=dtype) if noise is None else noise.to(device, dtype)

        # Evenly spaced discrete timesteps descending from T-1 down to 0
        step_indices = torch.linspace(self.num_timesteps - 1, 0, steps=nfe, device=device).long()
        alphas_cumprod = self.alphas_cumprod.to(device)

        trajectory: list[torch.Tensor] | None = [x.detach().cpu()] if return_trajectory else None
        actual_nfe = 0

        for idx in range(nfe):
            k_curr = step_indices[idx]
            k_prev = step_indices[idx + 1] if idx + 1 < nfe else torch.tensor(-1, device=device)

            t_norm = torch.full(
                (batch_size,), float(k_curr.item()) / float(self.num_timesteps), device=device, dtype=dtype
            )
            model_out = eps_fn(x, t_norm).to(dtype)
            actual_nfe += 1

            ab_curr = alphas_cumprod[k_curr]
            ab_prev = alphas_cumprod[k_prev] if k_prev >= 0 else torch.tensor(1.0, device=device)

            sqrt_ab = torch.sqrt(ab_curr)
            sqrt_omab = torch.sqrt(1.0 - ab_curr)

            if self.prediction_type == "epsilon":
                pred_eps = model_out
                pred_x0 = (x - sqrt_omab * pred_eps) / sqrt_ab.clamp(min=1e-6)
            else:
                pred_x0 = sqrt_ab * x - sqrt_omab * model_out
                pred_eps = sqrt_omab * x + sqrt_ab * model_out

            pred_x0 = pred_x0.clamp(-5.0, 5.0)

            sigma = (
                eta
                * torch.sqrt(((1.0 - ab_prev) / (1.0 - ab_curr).clamp(min=1e-6)) * (1.0 - ab_curr / ab_prev))
                if eta > 0.0 and k_prev >= 0
                else torch.tensor(0.0, device=device)
            )
            dir_xt = torch.sqrt((1.0 - ab_prev - sigma**2).clamp(min=0.0)) * pred_eps
            rand_noise = torch.randn_like(x) if (eta > 0.0 and k_prev >= 0) else 0.0
            x = torch.sqrt(ab_prev) * pred_x0 + dir_xt + sigma * rand_noise

            if trajectory is not None:
                trajectory.append(x.detach().cpu())

        return ODESampleResult(
            samples=x,
            actual_nfe=actual_nfe,
            num_steps=nfe,
            trajectory=trajectory,
        )
