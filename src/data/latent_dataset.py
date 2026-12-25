"""In-memory dataset for precomputed SD-VAE latent distributions and CLIP token IDs.

Storing posterior `(means, stds)` in FP16 + CLIP `input_ids` compresses 30,000 256x256
CelebA-HQ images into a single ~490 MB tensor archive—eliminating Google Drive FUSE small-file
bottlenecks on Colab while allowing fresh reparameterization `z = mean + std * eps` every epoch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class PrecomputedLatentDataset(Dataset):
    """Dataset backed by a single `.pt` latent cache archive loaded into RAM."""

    def __init__(
        self,
        cache_path: str | Path,
        vae_scale_factor: float = 0.18215,
        deterministic_vae: bool = False,
    ) -> None:
        super().__init__()
        self.cache_path = Path(cache_path)
        if not self.cache_path.exists():
            raise FileNotFoundError(
                f"Latent cache file not found: {self.cache_path}. "
                "Run `python scripts/precompute_latents.py` first."
            )

        payload: dict[str, Any] = torch.load(self.cache_path, map_location="cpu", weights_only=False)
        self.means: torch.Tensor = payload["means"]  # [N, 4, H, W] fp16
        self.stds: torch.Tensor | None = payload.get("stds")  # [N, 4, H, W] fp16
        self.input_ids: torch.Tensor | None = payload.get("input_ids")  # [N, L] int32
        self.attention_mask: torch.Tensor | None = payload.get("attention_mask")  # [N, L] uint8
        self.captions: list[str] = payload.get("captions", [""] * len(self.means))

        # Optional direct context tensors (used by synthetic CI / offline smoke tests)
        self.context_tokens: torch.Tensor | None = payload.get("context_tokens")
        self.pooled_context: torch.Tensor | None = payload.get("pooled_context")

        self.vae_scale_factor = vae_scale_factor
        self.deterministic_vae = deterministic_vae

    def __len__(self) -> int:
        return int(self.means.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        mean = self.means[index].float()
        if self.deterministic_vae or self.stds is None:
            latent = mean * self.vae_scale_factor
        else:
            std = self.stds[index].float()
            latent = (mean + std * torch.randn_like(mean)) * self.vae_scale_factor

        item: dict[str, Any] = {
            "latent": latent,
            "caption": self.captions[index],
        }
        if self.input_ids is not None and self.attention_mask is not None:
            item["input_ids"] = self.input_ids[index].long()
            item["attention_mask"] = self.attention_mask[index].long()
        if self.context_tokens is not None and self.pooled_context is not None:
            item["context_tokens"] = self.context_tokens[index].float()
            item["pooled_context"] = self.pooled_context[index].float()
        return item


def create_synthetic_latent_cache(
    cache_dir: str | Path,
    num_train: int = 64,
    num_val: int = 16,
    latent_channels: int = 4,
    latent_size: int = 32,
    max_token_length: int = 77,
    context_dim: int = 768,
) -> Path:
    """Create a tiny synthetic latent cache for offline unit tests and CI smoke runs."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, n in [("train", num_train), ("val", num_val)]:
        g = torch.Generator().manual_seed(42 if split_name == "train" else 123)
        means = torch.randn(n, latent_channels, latent_size, latent_size, generator=g).half()
        stds = (torch.ones_like(means) * 0.05).half()
        context_tokens = torch.randn(n, max_token_length, context_dim, generator=g).half()
        pooled_context = torch.randn(n, context_dim, generator=g).half()
        attention_mask = torch.ones(n, max_token_length, dtype=torch.uint8)
        captions = [f"synthetic portrait sample {i}" for i in range(n)]

        torch.save(
            {
                "means": means,
                "stds": stds,
                "context_tokens": context_tokens,
                "pooled_context": pooled_context,
                "attention_mask": attention_mask,
                "captions": captions,
            },
            out_dir / f"{split_name}_cache.pt",
        )

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_name": "synthetic",
                "num_train": num_train,
                "num_val": num_val,
                "latent_shape": [latent_channels, latent_size, latent_size],
                "context_dim": context_dim,
            },
            f,
            indent=2,
        )
    return out_dir
