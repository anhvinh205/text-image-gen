"""CLI entry point for training Latent Flow Matching (OT-CFM) or DDPM baselines on DiT.

Usage examples:
  # Train flagship DiT-S/2 with OT-CFM (auto-resumes if Google Drive checkpoint exists):
  python scripts/train.py --config configs/dit_small_cfm.yaml --resume auto

  # Train DDPM apples-to-apples baseline on the same cached latents:
  python scripts/train.py --config configs/dit_small_ddpm.yaml --resume auto

  # Override output directory to Google Drive on Colab:
  python scripts/train.py --config configs/dit_small_cfm.yaml --resume auto \
      --set data.cache_dir=/content/drive/MyDrive/latent_flow/cache \
      --set training.output_dir=/content/drive/MyDrive/latent_flow/outputs/dit_small_cfm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Latent Flow Matching / DDPM DiT.")
    parser.add_argument("--config", type=str, default="configs/dit_small_cfm.yaml")
    parser.add_argument(
        "--resume",
        type=str,
        default="auto",
        help="'auto' to resume from output_dir/checkpoints/latest.pt if present, a path, or 'none'",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config key=value (can be passed multiple times, e.g. --set training.max_steps=1000)",
    )
    parser.add_argument("--use-wandb", action="store_true", help="Log metrics & samples to W&B")
    parser.add_argument(
        "--offline-encoders",
        action="store_true",
        help="Skip downloading pretrained VAE/CLIP (for synthetic caches in CI/unit tests)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    resume_arg = None if args.resume.lower() == "none" else args.resume

    trainer = Trainer(
        cfg=cfg,
        use_wandb=args.use_wandb,
        offline_encoders=args.offline_encoders,
    )
    result = trainer.train(resume=resume_arg)
    print(f"[Train] Completed step {result['final_step']} | Best val loss: {result['best_val_loss']:.5f}")


if __name__ == "__main__":
    main()
