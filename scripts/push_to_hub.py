"""Export a lightweight FP16 EMA inference checkpoint (~76 MB) and push to Hugging Face Hub.

Full training checkpoints (`best.pt` ~643 MB) store FP32 model + FP32 EMA + AdamW optimizer states.
For Colab Demo, Docker, and Hugging Face Spaces serving, this script strips optimizer states and
exports only the EMA weights in FP16 (`best_ema_fp16.pt` ~76 MB — 8.5x smaller, ~2s download!).

Usage:
  # Export locally only (no HF login required):
  python scripts/push_to_hub.py --ckpt best.pt --export-only checkpoints/best_ema_fp16.pt

  # Export & upload directly to Hugging Face Hub:
  huggingface-cli login
  python scripts/push_to_hub.py \
      --ckpt best.pt \
      --repo-id <your-hf-username>/latent-flow-dit-celebahq
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch


MODEL_CARD_TEMPLATE = """---
license: mit
tags:
  - flow-matching
  - optimal-transport
  - diffusion-transformer
  - text-to-image
  - pytorch
datasets:
  - Ryan-sjtu/celebahq-caption
---

# LatentFlow-DiT ({repo_id})

Lightweight **FP16 EMA** inference weights (~76 MB) for **TextConditionedDiT (`DiT-S/2`, 38M params)**
trained from scratch in `stabilityai/sd-vae-ft-ema` latent space using **Minibatch Optimal-Transport
Conditional Flow Matching (OT-CFM)** and **SD3 Logit-Normal** timestep sampling.

- **Iso-NFE=5 (Heun):** FID `44.34` vs DDPM/DDIM `302.11` (`6.8x` lower FID)
- **Iso-NFE=20 (Heun):** FID `41.98` (`23.3 ms/img` on A100), outperforming 50-NFE DDIM (`53.03`)

## Quickstart

```bash
export HF_MODEL_REPO={repo_id}
docker compose up --build api
```
"""


def export_inference_fp16(src_ckpt: Path, dst_ckpt: Path) -> Path:
    """Strip optimizer/scheduler states and save EMA weights in FP16 (~76 MB)."""
    payload = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    if "ema" in payload and "shadow" in payload["ema"]:
        source_weights = payload["ema"]["shadow"]
    else:
        source_weights = payload["model"]

    fp16_weights = {
        k: (v.half() if torch.is_floating_point(v) else v)
        for k, v in source_weights.items()
    }
    slim_payload = {
        "step": payload.get("step", 0),
        "best_val_loss": payload.get("best_val_loss"),
        "config": payload["config"],
        "model": fp16_weights,
    }
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim_payload, dst_ckpt)

    src_mb = src_ckpt.stat().st_size / (1024 * 1024)
    dst_mb = dst_ckpt.stat().st_size / (1024 * 1024)
    print(f"[Export] Shrunk checkpoint {src_mb:.1f} MB -> {dst_mb:.1f} MB ({dst_ckpt})")
    return dst_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FP16 EMA checkpoint & push to Hugging Face Hub.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to full training best.pt")
    parser.add_argument("--repo-id", type=str, default=None, help="HF Hub repo ID (<user>/<repo>)")
    parser.add_argument("--export-only", type=str, default=None, help="Save slim FP16 ckpt locally without uploading")
    parser.add_argument("--filename", type=str, default="best_ema_fp16.pt", help="Filename on HF Hub")
    parser.add_argument("--private", action="store_true", help="Create private HF repository")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if args.export_only:
        export_inference_fp16(ckpt_path, Path(args.export_only))
        return

    if not args.repo_id:
        raise ValueError("Provide either `--repo-id <user>/<repo>` or `--export-only <out.pt>`.")

    from huggingface_hub import HfApi

    with tempfile.TemporaryDirectory() as tmp_dir:
        slim_path = export_inference_fp16(ckpt_path, Path(tmp_dir) / args.filename)

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(slim_path),
            path_in_repo=args.filename,
            repo_id=args.repo_id,
            repo_type="model",
        )
        readme_bytes = MODEL_CARD_TEMPLATE.format(repo_id=args.repo_id).encode("utf-8")
        api.upload_file(
            path_or_fileobj=readme_bytes,
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"[Hub] Uploaded slim FP16 checkpoint to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
