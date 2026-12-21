"""Self-contained Fréchet Inception Distance (FID) and CLIP-Score evaluators."""

from __future__ import annotations

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def compute_fid_from_features(
    feats_real: np.ndarray, feats_gen: np.ndarray, eps: float = 1e-6
) -> float:
    """Compute Fréchet Inception Distance between two [N, D] feature matrices."""
    if feats_real.ndim != 2 or feats_gen.ndim != 2:
        raise ValueError("Feature arrays must be 2D [N, D].")
    if feats_real.shape[0] < 2 or feats_gen.shape[0] < 2:
        raise ValueError("At least 2 samples per distribution are required to compute covariance.")

    mu1 = np.mean(feats_real, axis=0)
    sigma1 = np.cov(feats_real, rowvar=False)
    mu2 = np.mean(feats_gen, axis=0)
    sigma2 = np.cov(feats_gen, rowvar=False)

    diff = mu1 - mu2
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        if isinstance(covmean, tuple):
            covmean = covmean[0]

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    tr_covmean = float(np.trace(covmean))
    fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)
    return max(0.0, fid)


class InceptionFeatureExtractor(nn.Module):
    """Extracts 2048-D pool3 features from RGB tensors in [0, 1] for FID calculation."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3

        self.device = device
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
        model.fc = nn.Identity()
        model.eval()
        model.requires_grad_(False)
        self.model = model.to(device)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        )

    @torch.no_grad()
    def extract(self, images_01: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Extract 2048-D features from `[N, 3, H, W]` float [0, 1] or uint8 [0, 255] tensors."""
        feats: list[np.ndarray] = []
        n = images_01.shape[0]
        for start in range(0, n, batch_size):
            chunk = images_01[start : start + batch_size].to(self.device)
            if chunk.dtype == torch.uint8:
                chunk = chunk.float() / 255.0
            else:
                chunk = chunk.float().clamp(0.0, 1.0)

            resized = F.interpolate(
                chunk, size=(299, 299), mode="bilinear", align_corners=False, antialias=True
            )
            normed = (resized - self.mean) / self.std
            out = self.model(normed)
            feats.append(out.float().cpu().numpy())
        return np.concatenate(feats, axis=0)


class CLIPScoreEvaluator:
    """Computes image-text cosine alignment (CLIPScore in [0, 100])."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14",
        device: torch.device | None = None,
    ) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def score(
        self, images_01: torch.Tensor, prompts: list[str], batch_size: int = 32
    ) -> float:
        """Return mean CLIPScore = 100 * max(cos(img_emb, txt_emb), 0)."""
        scores: list[float] = []
        n = len(prompts)
        for start in range(0, n, batch_size):
            batch_prompts = prompts[start : start + batch_size]
            chunk = images_01[start : start + batch_size]
            if chunk.dtype != torch.uint8:
                arr = (chunk.detach().clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy() * 255.0).astype(
                    np.uint8
                )
            else:
                arr = chunk.detach().cpu().permute(0, 2, 3, 1).numpy()
            pil_imgs = [Image.fromarray(a) for a in arr]

            inputs = self.processor(
                text=batch_prompts,
                images=pil_imgs,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)

            outputs = self.model(**inputs)
            img_embeds = F.normalize(outputs.image_embeds.float(), dim=-1)
            txt_embeds = F.normalize(outputs.text_embeds.float(), dim=-1)
            cos_sim = (img_embeds * txt_embeds).sum(dim=-1).clamp(min=0.0) * 100.0
            scores.extend(cos_sim.cpu().tolist())

        return float(np.mean(scores)) if scores else 0.0
