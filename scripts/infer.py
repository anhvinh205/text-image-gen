"""Inference & ODE Trajectory GIF generator for trained Latent Flow Matching / DDPM checkpoints.

Usage examples:
  # Generate a 4-image grid using 20-NFE Heun solver + CFG=4.5:
  python scripts/infer.py --ckpt outputs/dit_small_cfm/checkpoints/best.pt --save-gif

  # Custom prompts and solver settings:
  python scripts/infer.py --ckpt outputs/dit_small_cfm/checkpoints/latest.pt \
      --prompts "a photography of a woman with blonde hair smiling" \
                "a portrait of a man wearing eyeglasses and a suit" \
      --solver heun --nfe 20 --cfg-scale 4.5 --save-gif
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid, save_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EncodersConfig, GenerativeConfig, ModelConfig, _merge_section
from src.flow.ddpm import DDPMScheduler
from src.flow.solvers import sample_ode
from src.models.dit import TextConditionedDiT, build_dit_from_config


def load_trained_dit(
    ckpt_path: str | Path, device: torch.device, use_ema: bool = True
) -> tuple[TextConditionedDiT, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg: dict[str, Any] = payload["config"]
    model_cfg = _merge_section(ModelConfig, raw_cfg.get("model"))
    model = build_dit_from_config(model_cfg).to(device)
    model.load_state_dict(payload["model"])

    if use_ema and "ema" in payload and "shadow" in payload["ema"]:
        shadow = payload["ema"]["shadow"]
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in shadow:
                    param.data.copy_(shadow[name].to(device=device, dtype=param.dtype))

    model.eval()
    return model, raw_cfg


@torch.no_grad()
def generate_images(
    model: TextConditionedDiT,
    raw_cfg: dict[str, Any],
    vae: Any,
    clip_encoder: Any,
    prompts: list[str],
    solver: str = "heun",
    nfe: int = 20,
    cfg_scale: float = 4.5,
    seed: int = 42,
    return_trajectory_frames: bool = False,
    max_gif_frames: int = 16,
) -> tuple[torch.Tensor, list[Image.Image] | None, int]:
    device = next(model.parameters()).device
    gen_cfg = _merge_section(GenerativeConfig, raw_cfg.get("generative"))
    model_cfg = _merge_section(ModelConfig, raw_cfg.get("model"))

    ctx, pooled, mask = clip_encoder.encode_text(prompts)
    shape = (len(prompts), model_cfg.in_channels, model_cfg.input_size, model_cfg.input_size)

    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(shape, generator=rng).to(device)

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    def guided_fn(xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            return model.forward_with_cfg(
                xt,
                t,
                context_tokens=ctx,
                pooled_context=pooled,
                cfg_scale=cfg_scale,
                attention_mask=mask,
            ).float()

    if gen_cfg.objective == "ddpm" or solver.lower() == "ddim":
        ddpm = DDPMScheduler(
            num_timesteps=gen_cfg.ddpm_timesteps,
            beta_schedule=gen_cfg.ddpm_beta_schedule,
            prediction_type=gen_cfg.ddpm_prediction_type,
        )
        res = ddpm.sample_ddim(
            guided_fn,
            shape=shape,
            device=device,
            nfe=nfe,
            noise=noise,
            return_trajectory=return_trajectory_frames,
        )
    else:
        res = sample_ode(
            guided_fn,
            shape=shape,
            device=device,
            solver=solver,
            nfe=nfe,
            noise=noise,
            return_trajectory=return_trajectory_frames,
        )

    final_images = vae.decode(res.samples.to(device))
    gif_frames: list[Image.Image] | None = None

    if return_trajectory_frames and res.trajectory:
        traj = res.trajectory
        if len(traj) > max_gif_frames:
            indices = np.linspace(0, len(traj) - 1, max_gif_frames).round().astype(int).tolist()
            traj = [traj[i] for i in indices]

        nrow = max(1, int(math.ceil(math.sqrt(len(prompts)))))
        gif_frames = []
        for latent_frame in traj:
            decoded = vae.decode(latent_frame.to(device))
            grid = make_grid(decoded.cpu(), nrow=nrow, padding=4)
            arr = (grid.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            gif_frames.append(Image.fromarray(arr))

    return final_images, gif_frames, res.actual_nfe


def save_trajectory_gif(frames: list[Image.Image], path: str | Path, fps: int = 8) -> None:
    if not frames:
        return
    frame_ms = int(1000 / max(1, fps))
    durations = [frame_ms] * (len(frames) - 1) + [1600]  # Hold final sharp image for 1.6s
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate images & trajectory GIFs from checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--prompts", type=str, nargs="+", default=None)
    parser.add_argument("--solver", type=str, default="heun", choices=["euler", "midpoint", "heun", "rk4", "ddim"])
    parser.add_argument("--nfe", type=int, default=20)
    parser.add_argument("--cfg-scale", type=float, default=4.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="./outputs/inference")
    parser.add_argument("--save-gif", action="store_true", help="Also export ODE trajectory GIF")
    args = parser.parse_args()

    from src.models.encoders import CLIPTextWrapper, VAEWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, raw_cfg = load_trained_dit(args.ckpt, device=device, use_ema=True)
    enc_cfg = _merge_section(EncodersConfig, raw_cfg.get("encoders"))

    enc_dtype = torch.float16 if device.type == "cuda" else torch.float32
    vae = VAEWrapper(enc_cfg.vae_id, enc_cfg.vae_scale_factor, dtype=enc_dtype).to(device)
    clip_enc = CLIPTextWrapper(enc_cfg.clip_id, enc_cfg.max_token_length, dtype=enc_dtype).to(device)

    default_prompts = raw_cfg.get("sampling", {}).get("preview_prompts") or [
        "a photography of a young woman with blonde hair smiling and wearing eyeglasses",
        "a close-up portrait of a man with dark hair, beard, and serious expression",
        "a photography of a woman with wavy brown hair and red lipstick smiling",
        "a portrait of an older man with gray hair wearing a suit and tie",
    ]
    prompts = args.prompts or default_prompts

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images, gif_frames, actual_nfe = generate_images(
        model=model,
        raw_cfg=raw_cfg,
        vae=vae,
        clip_encoder=clip_enc,
        prompts=prompts,
        solver=args.solver,
        nfe=args.nfe,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
        return_trajectory_frames=args.save_gif,
    )

    nrow = max(1, int(math.ceil(math.sqrt(len(prompts)))))
    img_path = out_dir / f"samples_{args.solver}_nfe{actual_nfe}_cfg{args.cfg_scale}.png"
    save_image(images.cpu(), img_path, nrow=nrow, padding=4)
    print(f"[Infer] Saved sample grid -> {img_path}")

    if args.save_gif and gif_frames:
        gif_path = out_dir / f"trajectory_{args.solver}_nfe{actual_nfe}.gif"
        save_trajectory_gif(gif_frames, gif_path)
        print(f"[Infer] Saved ODE trajectory animation -> {gif_path}")


if __name__ == "__main__":
    main()
