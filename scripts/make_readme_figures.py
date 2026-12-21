"""Generate publication-ready README visual figures (CFG guidance sweep & training progression).

Usage:
  python scripts/make_readme_figures.py \
      --ckpt outputs/dit_small_cfm/checkpoints/best.pt \
      --samples-dir outputs/dit_small_cfm/samples \
      --out-dir results/figures
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer import generate_images, load_trained_dit
from src.config import EncodersConfig, _merge_section


def build_training_progression_figure(samples_dir: Path, out_path: Path, max_panels: int = 5) -> bool:
    """Stitch periodic `step_XXXXXX.png` grids into a labeled training evolution banner."""
    if not samples_dir.exists():
        return False

    candidates: list[tuple[int, Path]] = []
    for p in sorted(samples_dir.glob("step_*.png")):
        m = re.search(r"step_(\d+)\.png", p.name)
        if m:
            candidates.append((int(m.group(1)), p))

    if len(candidates) < 2:
        return False

    indices = np.linspace(0, len(candidates) - 1, min(max_panels, len(candidates))).round().astype(int)
    selected = [candidates[int(i)] for i in dict.fromkeys(indices)]

    fig, axes = plt.subplots(1, len(selected), figsize=(3.4 * len(selected), 3.8), dpi=160)
    if len(selected) == 1:
        axes = [axes]

    for ax, (step_num, img_path) in zip(axes, selected):
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"Step {step_num:,}", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Training Progression (Fixed Noise Seed & Prompts)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def build_cfg_sweep_figure(
    ckpt_path: str | Path,
    out_path: Path,
    prompts: list[str],
    cfg_scales: list[float],
    solver: str = "heun",
    nfe: int = 20,
    seed: int = 42,
) -> None:
    """Render a grid showing the effect of Classifier-Free Guidance w across identical seeds."""
    from src.models.encoders import CLIPTextWrapper, VAEWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, raw_cfg = load_trained_dit(ckpt_path, device=device, use_ema=True)
    enc_cfg = _merge_section(EncodersConfig, raw_cfg.get("encoders"))
    enc_dtype = torch.float16 if device.type == "cuda" else torch.float32

    vae = VAEWrapper(enc_cfg.vae_id, enc_cfg.vae_scale_factor, dtype=enc_dtype).to(device)
    clip_enc = CLIPTextWrapper(enc_cfg.clip_id, enc_cfg.max_token_length, dtype=enc_dtype).to(device)

    n_rows = len(prompts)
    n_cols = len(cfg_scales)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.8 * n_cols, 2.9 * n_rows), dpi=160)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for col_idx, w in enumerate(cfg_scales):
        imgs, _, _ = generate_images(
            model=model,
            raw_cfg=raw_cfg,
            vae=vae,
            clip_encoder=clip_enc,
            prompts=prompts,
            solver=solver,
            nfe=nfe,
            cfg_scale=w,
            seed=seed,
        )
        for row_idx in range(n_rows):
            arr = (imgs[row_idx].cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            ax = axes[row_idx, col_idx]
            ax.imshow(arr)
            if row_idx == 0:
                ax.set_title(f"CFG w = {w}", fontsize=11, fontweight="bold")
            ax.axis("off")

    fig.suptitle(f"Classifier-Free Guidance Sweep ({solver.capitalize()}, Iso-NFE={nfe})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create README figures for CFG sweep & progression.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--samples-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="./results/figures")
    parser.add_argument("--cfg-scales", type=float, nargs="+", default=[1.0, 2.5, 4.5, 7.5])
    parser.add_argument("--solver", type=str, default="heun")
    parser.add_argument("--nfe", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = [
        "a photography of a young woman with blonde hair smiling and wearing eyeglasses",
        "a close-up portrait of a man with dark hair, beard, and serious expression",
    ]
    cfg_fig = out_dir / "cfg_sweep_grid.png"
    build_cfg_sweep_figure(
        ckpt_path=args.ckpt,
        out_path=cfg_fig,
        prompts=prompts,
        cfg_scales=args.cfg_scales,
        solver=args.solver,
        nfe=args.nfe,
    )
    print(f"[Figures] Saved CFG sweep figure -> {cfg_fig}")

    if args.samples_dir:
        prog_fig = out_dir / "training_progression.png"
        if build_training_progression_figure(Path(args.samples_dir), prog_fig):
            print(f"[Figures] Saved training progression banner -> {prog_fig}")


if __name__ == "__main__":
    main()
