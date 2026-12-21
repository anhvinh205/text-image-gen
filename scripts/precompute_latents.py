"""Precompute SD-VAE posterior moments and CLIP token IDs into a compact single-file cache.

Usage examples:
  # Full 30k CelebA-HQ 256x256 (~6-10 mins on Colab G4 / A100 / L4, ~600 MB cache):
  python scripts/precompute_latents.py --config configs/dit_small_cfm.yaml

  # Quick subset smoke run (e.g. 2,000 images):
  python scripts/precompute_latents.py --config configs/dit_small_cfm.yaml --max-samples 2000

  # Offline synthetic cache (for CI / local CPU unit checks):
  python scripts/precompute_latents.py --synthetic --cache-dir ./cache/synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.latent_dataset import create_synthetic_latent_cache


IMAGE_CANDIDATES = ("image", "img", "jpg", "png", "photo")
TEXT_CANDIDATES = ("text", "caption", "captions", "prompt", "description")


def detect_columns(column_names: list[str]) -> tuple[str, str]:
    lower_map = {c.lower(): c for c in column_names}
    img_col = next((lower_map[c] for c in IMAGE_CANDIDATES if c in lower_map), None)
    txt_col = next((lower_map[c] for c in TEXT_CANDIDATES if c in lower_map), None)
    if img_col is None or txt_col is None:
        raise ValueError(
            f"Could not auto-detect image/text columns from {column_names}. "
            "Pass --image-col and --text-col explicitly."
        )
    return img_col, txt_col


class HFImageCaptionAdapter(Dataset):
    """Wraps a HuggingFace Dataset split with deterministic square center-crop preprocessing."""

    def __init__(self, hf_ds: Any, img_col: str, txt_col: str, image_size: int) -> None:
        self.hf_ds = hf_ds
        self.img_col = img_col
        self.txt_col = txt_col
        self.transform_uint8 = transforms.Compose(
            [
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
            ]
        )

    def __len__(self) -> int:
        return len(self.hf_ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.hf_ds[int(idx)]
        img = row[self.img_col]
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = self.transform_uint8(img.convert("RGB"))

        arr = np.asarray(img, dtype=np.uint8).copy()  # [H, W, 3]
        tensor_uint8 = torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W] uint8
        # Normalize to [-1, 1] for SD-VAE
        tensor_norm = tensor_uint8.float() / 127.5 - 1.0

        raw_caption = row[self.txt_col]
        if isinstance(raw_caption, (list, tuple)):
            caption = str(raw_caption[0]) if raw_caption else ""
        else:
            caption = str(raw_caption)

        return tensor_norm, tensor_uint8, caption


def encode_split(
    dataset: Dataset,
    vae: Any,
    clip_tok: Any,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    keep_uint8_limit: int = 0,
) -> dict[str, Any]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    means_list: list[torch.Tensor] = []
    stds_list: list[torch.Tensor] = []
    ids_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []
    uint8_list: list[torch.Tensor] = []
    captions_all: list[str] = []
    kept_uint8 = 0

    for imgs_norm, imgs_uint8, captions in tqdm(loader, desc="Encoding VAE + Tokenizing"):
        imgs_norm = imgs_norm.to(device, non_blocking=True)
        mean, std = vae.encode_moments(imgs_norm)
        means_list.append(mean.half().cpu())
        stds_list.append(std.half().cpu())

        captions_list = list(captions)
        input_ids, attn_mask = clip_tok.tokenize(captions_list)
        ids_list.append(input_ids.to(torch.int32).cpu())
        masks_list.append(attn_mask.to(torch.uint8).cpu())
        captions_all.extend(captions_list)

        if kept_uint8 < keep_uint8_limit:
            need = min(imgs_uint8.shape[0], keep_uint8_limit - kept_uint8)
            uint8_list.append(imgs_uint8[:need].cpu())
            kept_uint8 += need

    payload: dict[str, Any] = {
        "means": torch.cat(means_list, dim=0),
        "stds": torch.cat(stds_list, dim=0),
        "input_ids": torch.cat(ids_list, dim=0),
        "attention_mask": torch.cat(masks_list, dim=0),
        "captions": captions_all,
    }
    if uint8_list:
        payload["images_uint8"] = torch.cat(uint8_list, dim=0)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute SD-VAE latents and CLIP tokens.")
    parser.add_argument("--config", type=str, default="configs/dit_small_cfm.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="Override HuggingFace dataset ID")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override output cache dir")
    parser.add_argument("--image-col", type=str, default=None)
    parser.add_argument("--text-col", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Create tiny offline synthetic cache")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_dir = Path(args.cache_dir or cfg.data.cache_dir)

    if args.synthetic:
        create_synthetic_latent_cache(
            cache_dir=cache_dir,
            latent_channels=cfg.data.latent_channels,
            latent_size=cfg.data.latent_size,
            max_token_length=cfg.encoders.max_token_length,
            context_dim=cfg.encoders.context_dim,
        )
        print(f"[Precompute] Created synthetic cache at {cache_dir}")
        return

    from datasets import load_dataset
    from src.models.encoders import CLIPTextWrapper, VAEWrapper

    dataset_name = args.dataset or cfg.data.dataset_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"[Precompute] Loading dataset '{dataset_name}' (split='{cfg.data.split}')...")
    hf_ds = load_dataset(dataset_name, split=cfg.data.split)
    if args.max_samples is not None and args.max_samples < len(hf_ds):
        hf_ds = hf_ds.shuffle(seed=cfg.seed).select(range(args.max_samples))

    img_col, txt_col = (
        (args.image_col, args.text_col)
        if (args.image_col and args.text_col)
        else detect_columns(list(hf_ds.column_names))
    )
    print(f"[Precompute] Total rows={len(hf_ds)} | image_col='{img_col}' | text_col='{txt_col}'")

    val_size = max(16, int(len(hf_ds) * cfg.data.val_ratio))
    split_dict = hf_ds.train_test_split(test_size=val_size, seed=cfg.seed)
    train_hf, val_hf = split_dict["train"], split_dict["test"]

    print(f"[Precompute] Loading frozen SD-VAE ({cfg.encoders.vae_id}) on {device}...")
    vae = VAEWrapper(
        model_id=cfg.encoders.vae_id,
        scale_factor=cfg.encoders.vae_scale_factor,
        dtype=vae_dtype,
    ).to(device)
    clip_tok = CLIPTextWrapper(
        model_id=cfg.encoders.clip_id,
        max_length=cfg.encoders.max_token_length,
        dtype=vae_dtype,
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_adapter = HFImageCaptionAdapter(train_hf, img_col, txt_col, cfg.data.image_size)
    val_adapter = HFImageCaptionAdapter(val_hf, img_col, txt_col, cfg.data.image_size)

    print(f"[Precompute] Encoding {len(train_adapter)} training images...")
    train_payload = encode_split(
        train_adapter,
        vae,
        clip_tok,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        keep_uint8_limit=0,
    )
    torch.save(train_payload, cache_dir / "train_cache.pt")

    print(f"[Precompute] Encoding {len(val_adapter)} validation images (+ FID reference pixels)...")
    val_payload = encode_split(
        val_adapter,
        vae,
        clip_tok,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        keep_uint8_limit=1000,
    )
    torch.save(val_payload, cache_dir / "val_cache.pt")

    meta = {
        "dataset_name": dataset_name,
        "image_size": cfg.data.image_size,
        "latent_shape": list(train_payload["means"].shape[1:]),
        "num_train": len(train_adapter),
        "num_val": len(val_adapter),
        "vae_id": cfg.encoders.vae_id,
        "vae_scale_factor": cfg.encoders.vae_scale_factor,
        "clip_id": cfg.encoders.clip_id,
    }
    with open(cache_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    train_mb = (cache_dir / "train_cache.pt").stat().st_size / (1024 * 1024)
    val_mb = (cache_dir / "val_cache.pt").stat().st_size / (1024 * 1024)
    print(
        f"[Precompute] Done! Saved to {cache_dir} "
        f"(train_cache.pt: {train_mb:.1f} MB, val_cache.pt: {val_mb:.1f} MB)"
    )


if __name__ == "__main__":
    main()
