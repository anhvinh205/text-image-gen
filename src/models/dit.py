"""Text-Conditioned Diffusion Transformer (DiT) with AdaLN-Zero and Cross-Attention.

Combines:
- Peebles & Xie (ICCV 2023): DiT Patchify + 2D SinCos PosEmbed + AdaLN-Zero modulation
- Chen et al. (PixArt-alpha, ICLR 2024): Multi-Head Text Cross-Attention inside each DiT block
- Built-in Classifier-Free Guidance (CFG) token/pooled dropout and single-batch CFG inference
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DIT_PRESETS: dict[str, dict[str, Any]] = {
    "DiT-Tiny/2": {"patch_size": 2, "hidden_size": 192, "depth": 6, "num_heads": 3},
    "DiT-S/2": {"patch_size": 2, "hidden_size": 384, "depth": 12, "num_heads": 6},
    "DiT-B/2": {"patch_size": 2, "hidden_size": 768, "depth": 12, "num_heads": 12},
}


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    """Create fixed 2D sinusoidal positional embeddings of shape [grid_size^2, embed_dim]."""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}")
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w goes first
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])

    half_dim = embed_dim // 2
    omega = np.arange(half_dim // 2, dtype=np.float64) / (half_dim / 2.0)
    omega = 1.0 / (10000**omega)

    pos_h = grid[0].reshape(-1)
    pos_w = grid[1].reshape(-1)
    out_h = np.einsum("m,d->md", pos_h, omega)
    out_w = np.einsum("m,d->md", pos_w, omega)

    emb_h = np.concatenate([np.sin(out_h), np.cos(out_h)], axis=1)
    emb_w = np.concatenate([np.sin(out_w), np.cos(out_w)], axis=1)
    return np.concatenate([emb_h, emb_w], axis=1).astype(np.float32)


class TimestepEmbedder(nn.Module):
    """Embeds continuous scalar timesteps t in [0, 1] into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        # Scale continuous t in [0, 1] -> [0, 1000] for high-resolution sinusoidal bands
        t_scaled = t.float() * 1000.0
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t_scaled[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(t_freq)


class MultiHeadAttention(nn.Module):
    """FlashAttention-compatible Self- and Cross-Attention via PyTorch SDPA."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute attention.

        Args:
            x: Query tokens `[B, N_q, D]`.
            context: Key/Value tokens `[B, N_kv, D]` (defaults to `x` for self-attention).
            key_padding_mask: Optional mask `[B, N_kv]` where `1`/`True` indicates valid tokens.
        """
        kv_source = x if context is None else context
        bsz, n_q, dim = x.shape
        n_kv = kv_source.shape[1]

        q = self.q_proj(x).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_source).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_source).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None:
            # Convert valid mask [B, N_kv] -> boolean SDPA mask [B, 1, 1, N_kv] (True = attend)
            valid = key_padding_mask.bool()
            # Guard against all-False rows to prevent softmax NaNs
            all_empty = ~valid.any(dim=-1, keepdim=True)
            valid = valid | all_empty
            attn_mask = valid[:, None, None, :]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, n_q, dim)
        return self.out_proj(out)


class DiTBlock(nn.Module):
    """Transformer block with AdaLN-Zero Self-Attention, Gated Cross-Attention, and MLP."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttention(hidden_size, num_heads=num_heads)

        self.norm_cross_q = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.norm_cross_kv = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.cross_attn = MultiHeadAttention(hidden_size, num_heads=num_heads)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )

        # 7 modulation vectors: (shift_msa, scale_msa, gate_msa, gate_cross, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 7 * hidden_size),
        )

    def forward(
        self,
        x: torch.Tensor,
        c_vec: torch.Tensor,
        context_tokens: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            gate_cross,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(c_vec).chunk(7, dim=-1)

        # 1. Modulated Self-Attention over spatial patches
        x = x + gate_msa.unsqueeze(1) * self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa))

        # 2. Gated Multi-Head Cross-Attention to token-level CLIP embeddings
        x = x + gate_cross.unsqueeze(1) * self.cross_attn(
            self.norm_cross_q(x),
            self.norm_cross_kv(context_tokens),
            key_padding_mask=attention_mask,
        )

        # 3. Modulated Feed-Forward MLP
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """AdaLN-Zero output projection back to spatial patch pixels/latents."""

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

    def forward(self, x: torch.Tensor, c_vec: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c_vec).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class TextConditionedDiT(nn.Module):
    """Diffusion / Flow-Matching Transformer with CLIP Token & Pooled Conditioning."""

    def __init__(
        self,
        in_channels: int = 4,
        input_size: int = 32,
        patch_size: int = 2,
        hidden_size: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        context_dim: int = 768,
        cfg_drop_prob: float = 0.10,
    ) -> None:
        super().__init__()
        if input_size % patch_size != 0:
            raise ValueError(
                f"input_size ({input_size}) must be divisible by patch_size ({patch_size})"
            )

        self.in_channels = in_channels
        self.out_channels = in_channels
        self.input_size = input_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.context_dim = context_dim
        self.cfg_drop_prob = cfg_drop_prob

        self.grid_size = input_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        # Patchify convolution
        self.x_embedder = nn.Conv2d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size, bias=True
        )
        self.t_embedder = TimestepEmbedder(hidden_size)

        # Text projections (pooled sentence vector -> AdaLN; token sequence -> Cross-Attention)
        self.pooled_proj = nn.Sequential(
            nn.Linear(context_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.context_proj = nn.Linear(context_dim, hidden_size)

        # Learned unconditional embeddings for Classifier-Free Guidance (CFG)
        self.null_pooled = nn.Parameter(torch.randn(1, context_dim) * 0.02)
        self.null_token = nn.Parameter(torch.randn(1, 1, context_dim) * 0.02)

        # Fixed 2D sin-cos positional embedding
        pos_embed = torch.from_numpy(get_2d_sincos_pos_embed(hidden_size, self.grid_size))
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0), persistent=False)

        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize patchify Conv2d like a Linear projection
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.x_embedder.bias is not None:
            nn.init.constant_(self.x_embedder.bias, 0)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.pooled_proj[0].weight, std=0.02)
        nn.init.normal_(self.pooled_proj[2].weight, std=0.02)

        # AdaLN-Zero initialization: zero out all block modulation gates & final layer
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, hidden_size, H/p, W/p] -> [B, N_patches, hidden_size]
        x = self.x_embedder(x)
        return x.flatten(2).transpose(1, 2)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        # [B, N_patches, p*p*C] -> [B, C, H, W]
        bsz = x.shape[0]
        p = self.patch_size
        h = w = self.grid_size
        c = self.out_channels

        x = x.reshape(bsz, h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(bsz, c, h * p, w * p)

    def _apply_cfg_dropout(
        self,
        context_tokens: torch.Tensor,
        pooled_context: torch.Tensor,
        attention_mask: torch.Tensor | None,
        force_drop_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = context_tokens.shape
        device = context_tokens.device

        if force_drop_mask is not None:
            drop_mask = force_drop_mask.bool().to(device)
        elif self.training and self.cfg_drop_prob > 0.0:
            drop_mask = torch.rand(bsz, device=device) < self.cfg_drop_prob
        else:
            return context_tokens, pooled_context, attention_mask

        if not drop_mask.any():
            return context_tokens, pooled_context, attention_mask

        null_tok = self.null_token.to(dtype=context_tokens.dtype).expand(bsz, seq_len, -1)
        null_pool = self.null_pooled.to(dtype=pooled_context.dtype).expand(bsz, -1)

        context_tokens = torch.where(drop_mask[:, None, None], null_tok, context_tokens)
        pooled_context = torch.where(drop_mask[:, None], null_pool, pooled_context)
        if attention_mask is not None:
            full_valid = torch.ones_like(attention_mask)
            attention_mask = torch.where(drop_mask[:, None], full_valid, attention_mask)

        return context_tokens, pooled_context, attention_mask

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context_tokens: torch.Tensor,
        pooled_context: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        force_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(x.shape[0])

        context_tokens, pooled_context, attention_mask = self._apply_cfg_dropout(
            context_tokens, pooled_context, attention_mask, force_drop_mask
        )

        tokens = self.patchify(x) + self.pos_embed.to(dtype=x.dtype, device=x.device)
        c_vec = self.t_embedder(t) + self.pooled_proj(pooled_context.to(x.dtype))
        ctx = self.context_proj(context_tokens.to(x.dtype))

        for block in self.blocks:
            tokens = block(tokens, c_vec, ctx, attention_mask=attention_mask)

        tokens = self.final_layer(tokens, c_vec)
        return self.unpatchify(tokens)

    def forward_with_cfg(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context_tokens: torch.Tensor,
        pooled_context: torch.Tensor,
        cfg_scale: float = 4.5,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-batch Classifier-Free Guidance evaluation: v_uncond + s * (v_cond - v_uncond)."""
        if abs(cfg_scale - 1.0) < 1e-6:
            force_keep = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
            return self.forward(
                x, t, context_tokens, pooled_context, attention_mask, force_drop_mask=force_keep
            )

        bsz = x.shape[0]
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t, t], dim=0)
        ctx_in = torch.cat([context_tokens, context_tokens], dim=0)
        pool_in = torch.cat([pooled_context, pooled_context], dim=0)
        mask_in = torch.cat([attention_mask, attention_mask], dim=0) if attention_mask is not None else None

        force_drop = torch.cat(
            [
                torch.zeros(bsz, dtype=torch.bool, device=x.device),
                torch.ones(bsz, dtype=torch.bool, device=x.device),
            ],
            dim=0,
        )
        out = self.forward(x_in, t_in, ctx_in, pool_in, mask_in, force_drop_mask=force_drop)
        cond_out, uncond_out = out.chunk(2, dim=0)
        return uncond_out + cfg_scale * (cond_out - uncond_out)

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)


def build_dit_from_config(model_cfg: Any) -> TextConditionedDiT:
    """Build a TextConditionedDiT using either a named preset or explicit ModelConfig dimensions."""
    preset = DIT_PRESETS.get(getattr(model_cfg, "variant", ""), {})
    return TextConditionedDiT(
        in_channels=getattr(model_cfg, "in_channels", 4),
        input_size=getattr(model_cfg, "input_size", 32),
        patch_size=getattr(model_cfg, "patch_size", preset.get("patch_size", 2)),
        hidden_size=getattr(model_cfg, "hidden_size", preset.get("hidden_size", 384)),
        depth=getattr(model_cfg, "depth", preset.get("depth", 12)),
        num_heads=getattr(model_cfg, "num_heads", preset.get("num_heads", 6)),
        mlp_ratio=getattr(model_cfg, "mlp_ratio", 4.0),
        context_dim=getattr(model_cfg, "context_dim", 768),
        cfg_drop_prob=getattr(model_cfg, "cfg_drop_prob", 0.10),
    )
