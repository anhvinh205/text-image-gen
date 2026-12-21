"""Exponential Moving Average (EMA) parameter shadow tracker for generative models."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn as nn


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap torch.compile (`_orig_mod`) or DDP (`module`) wrappers."""
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif hasattr(model, "module"):
            model = model.module
    return model


class EMAModel:
    """Maintains FP32 shadow weights updated via exponential moving average."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.num_updates = 0
        base = unwrap_model(model)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone().float()
            for name, param in base.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        # Warmup EMA decay early in training so initial random weights fade quickly
        effective_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        base = unwrap_model(model)
        for name, param in base.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(effective_decay).add_(
                param.detach().float(), alpha=1.0 - effective_decay
            )

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        base = unwrap_model(model)
        for name, param in base.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA weights into `model` for validation/sampling, then restore."""
        base = unwrap_model(model)
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in base.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in base.named_parameters():
                    if name in backup:
                        param.data.copy_(backup[name])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device | None = None) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        for k, v in state["shadow"].items():
            if k in self.shadow:
                target_device = device if device is not None else self.shadow[k].device
                self.shadow[k] = v.to(device=target_device, dtype=torch.float32)
