"""Interactive Gradio Web Studio for Latent Flow Matching DiT (Colab & Hugging Face Spaces ready).

Usage:
  python app/gradio_app.py --ckpt outputs/dit_small_cfm/checkpoints/best.pt --share
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer import generate_images, load_trained_dit, save_trajectory_gif
from src.config import EncodersConfig, _merge_section


EXAMPLE_PROMPTS = [
    "a photography of a young woman with blonde hair smiling and wearing eyeglasses",
    "a close-up portrait of a man with dark hair, beard, and serious expression",
    "a photography of a woman with wavy brown hair and red lipstick smiling",
    "a portrait of an older man with gray hair wearing a suit and tie",
]


def build_demo(ckpt_path: str):
    import gradio as gr
    from src.models.encoders import CLIPTextWrapper, VAEWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, raw_cfg = load_trained_dit(ckpt_path, device=device, use_ema=True)
    enc_cfg = _merge_section(EncodersConfig, raw_cfg.get("encoders"))
    enc_dtype = torch.float16 if device.type == "cuda" else torch.float32

    vae = VAEWrapper(enc_cfg.vae_id, enc_cfg.vae_scale_factor, dtype=enc_dtype).to(device)
    clip_enc = CLIPTextWrapper(enc_cfg.clip_id, enc_cfg.max_token_length, dtype=enc_dtype).to(device)

    def run_generation(
        prompt: str,
        num_images: int,
        solver: str,
        nfe: int,
        cfg_scale: float,
        seed: int,
        export_gif: bool,
    ):
        prompts = [prompt.strip() or EXAMPLE_PROMPTS[0]] * int(num_images)
        t0 = time.perf_counter()
        images, gif_frames, actual_nfe = generate_images(
            model=model,
            raw_cfg=raw_cfg,
            vae=vae,
            clip_encoder=clip_enc,
            prompts=prompts,
            solver=solver,
            nfe=int(nfe),
            cfg_scale=float(cfg_scale),
            seed=int(seed),
            return_trajectory_frames=bool(export_gif),
        )
        elapsed = time.perf_counter() - t0

        nrow = max(1, int(math.ceil(math.sqrt(len(prompts)))))
        grid = make_grid(images.cpu(), nrow=nrow, padding=4)
        arr = (grid.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pil_grid = Image.fromarray(arr)

        gif_path = None
        if export_gif and gif_frames:
            tmp_file = tempfile.NamedTemporaryFile(suffix=".gif", delete=False)
            tmp_file.close()
            save_trajectory_gif(gif_frames, tmp_file.name)
            gif_path = tmp_file.name

        status = (
            f"Generated {len(prompts)} image(s) | Solver: {solver.upper()} | "
            f"Iso-NFE: {actual_nfe} | CFG: {cfg_scale} | Latency: {elapsed:.2f}s ({device})"
        )
        return pil_grid, gif_path, status

    with gr.Blocks(title="LatentFlow-DiT Studio") as demo:
        gr.Markdown(
            "# LatentFlow-DiT: Optimal-Transport Conditional Flow Matching\n"
            "Interactive Text-to-Image synthesis powered by a custom **Diffusion Transformer (DiT)** "
            "trained from scratch in SD-VAE latent space using **OT-CFM** and **Logit-Normal** time sampling."
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_box = gr.Textbox(
                    label="Text Prompt",
                    value=EXAMPLE_PROMPTS[0],
                    lines=2,
                )
                with gr.Row():
                    solver_dd = gr.Dropdown(
                        choices=["heun", "midpoint", "euler", "rk4", "ddim"],
                        value="heun",
                        label="ODE / Diffusion Solver",
                    )
                    nfe_slider = gr.Slider(
                        minimum=4, maximum=50, value=20, step=1, label="Compute Budget (Iso-NFE)"
                    )
                with gr.Row():
                    cfg_slider = gr.Slider(
                        minimum=1.0, maximum=9.0, value=4.5, step=0.5, label="CFG Guidance Scale"
                    )
                    num_imgs = gr.Slider(
                        minimum=1, maximum=4, value=4, step=1, label="Batch Size"
                    )
                with gr.Row():
                    seed_num = gr.Number(value=42, precision=0, label="Random Seed")
                    gif_chk = gr.Checkbox(value=True, label="Export ODE Trajectory GIF (t: 0 -> 1)")

                run_btn = gr.Button("Generate", variant="primary")
                gr.Examples(examples=[[p] for p in EXAMPLE_PROMPTS], inputs=[prompt_box])

            with gr.Column(scale=6):
                out_img = gr.Image(type="pil", label="Generated Samples")
                out_gif = gr.Image(type="filepath", label="Continuous Flow Trajectory (t = 0 -> 1)")
                status_md = gr.Textbox(label="Telemetry", interactive=False)

        run_btn.click(
            fn=run_generation,
            inputs=[prompt_box, num_imgs, solver_dd, nfe_slider, cfg_slider, seed_num, gif_chk],
            outputs=[out_img, out_gif, status_md],
        )

    return demo


def resolve_checkpoint_path(cli_ckpt: str | None) -> str:
    """Resolve checkpoint from CLI flag, CKPT_PATH env var, or HF_MODEL_REPO on Hugging Face Spaces."""
    import os

    if cli_ckpt and Path(cli_ckpt).exists():
        return cli_ckpt

    env_ckpt = os.environ.get("CKPT_PATH")
    if env_ckpt and Path(env_ckpt).exists():
        return env_ckpt

    hf_repo = os.environ.get("HF_MODEL_REPO")
    if hf_repo:
        from huggingface_hub import hf_hub_download

        filename = os.environ.get("HF_CKPT_FILENAME", "best_ema_fp16.pt")
        try:
            return hf_hub_download(repo_id=hf_repo, filename=filename)
        except Exception:
            if filename != "best.pt":
                return hf_hub_download(repo_id=hf_repo, filename="best.pt")
            raise

    if cli_ckpt:
        return cli_ckpt
    raise ValueError(
        "No checkpoint specified. Pass `--ckpt path/to/best.pt` or set `HF_MODEL_REPO` / `CKPT_PATH`."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for LatentFlow-DiT.")
    parser.add_argument("--ckpt", type=str, default=None, help="Local checkpoint path (or use HF_MODEL_REPO)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public shareable link (Colab)")
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint_path(args.ckpt)
    demo = build_demo(ckpt_path)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
