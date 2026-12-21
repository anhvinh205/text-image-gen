"""Frozen pretrained wrappers for SD-VAE latent compression and CLIP text conditioning."""

from __future__ import annotations

import torch
import torch.nn as nn


class VAEWrapper(nn.Module):
    """Frozen AutoencoderKL wrapper mapping RGB [-1, 1] <-> scaled latents [B, 4, H/8, W/8]."""

    def __init__(
        self,
        model_id: str = "stabilityai/sd-vae-ft-ema",
        scale_factor: float = 0.18215,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        from diffusers import AutoencoderKL

        self.scale_factor = scale_factor
        self.vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=dtype)
        self.vae.eval()
        self.vae.requires_grad_(False)

    @torch.no_grad()
    def encode_moments(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode images in [-1, 1] into posterior `(mean, std)` tensors."""
        vae_dtype = next(self.vae.parameters()).dtype
        posterior = self.vae.encode(images.to(dtype=vae_dtype)).latent_dist
        return posterior.mean, posterior.std

    @staticmethod
    def sample_from_moments(
        mean: torch.Tensor,
        std: torch.Tensor,
        scale_factor: float = 0.18215,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if deterministic:
            z = mean
        else:
            z = mean + std * torch.randn_like(mean)
        return z * scale_factor

    @torch.no_grad()
    def encode(self, images: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        mean, std = self.encode_moments(images)
        return self.sample_from_moments(
            mean, std, scale_factor=self.scale_factor, deterministic=deterministic
        )

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents back to RGB images clamped in [0, 1]."""
        vae_dtype = next(self.vae.parameters()).dtype
        unscaled = (latents / self.scale_factor).to(dtype=vae_dtype)
        decoded = self.vae.decode(unscaled).sample.float()
        return ((decoded + 1.0) * 0.5).clamp(0.0, 1.0)


class CLIPTextWrapper(nn.Module):
    """Frozen CLIP Text Encoder returning both token sequence and pooled sentence embeddings."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14",
        max_length: int = 77,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer

        self.max_length = max_length
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.text_model = CLIPTextModel.from_pretrained(model_id, torch_dtype=dtype)
        self.text_model.eval()
        self.text_model.requires_grad_(False)

    def tokenize(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        return encoded.input_ids, encoded.attention_mask

    @torch.no_grad()
    def encode_tokens(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.text_model.parameters()).device
        outputs = self.text_model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device) if attention_mask is not None else None,
        )
        return outputs.last_hidden_state, outputs.pooler_output

    @torch.no_grad()
    def encode_text(
        self, texts: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids, attention_mask = self.tokenize(texts)
        device = next(self.text_model.parameters()).device
        attention_mask = attention_mask.to(device)
        token_embeds, pooled_embeds = self.encode_tokens(input_ids, attention_mask)
        return token_embeds, pooled_embeds, attention_mask
