"""Automated Iso-NFE Benchmark & Ablation Suite (OT-CFM Solvers vs. DDPM/DDIM Baseline).

Computes FID, CLIP-Score, and Latency (ms/image) across NFE budgets [5, 10, 20, 50],
producing ready-to-commit Markdown tables, comparison plots, and side-by-side visual grids.

Usage:
  python scripts/benchmark.py \
      --cfm-ckpt outputs/dit_small_cfm/checkpoints/best.pt \
      --ddpm-ckpt outputs/dit_small_ddpm/checkpoints/best.pt \
      --val-cache cache/celebahq256_latents/val_cache.pt \
      --num-eval 500 --out-dir results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer import generate_images, load_trained_dit
from src.config import EncodersConfig, _merge_section
from src.evaluation.metrics import (
    CLIPScoreEvaluator,
    InceptionFeatureExtractor,
    compute_fid_from_features,
)


def evaluate_configuration(
    label: str,
    model: Any,
    raw_cfg: dict[str, Any],
    vae: Any,
    clip_enc: Any,
    inception: InceptionFeatureExtractor,
    clip_scorer: CLIPScoreEvaluator,
    real_feats: Any,
    prompts: list[str],
    solver: str,
    nfe: int,
    cfg_scale: float,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    gen_images_all: list[torch.Tensor] = []
    device = next(model.parameters()).device

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(prompts), batch_size), desc=f"{label} (NFE={nfe})", leave=False):
        batch_prompts = prompts[start : start + batch_size]
        imgs, _, _ = generate_images(
            model=model,
            raw_cfg=raw_cfg,
            vae=vae,
            clip_encoder=clip_enc,
            prompts=batch_prompts,
            solver=solver,
            nfe=nfe,
            cfg_scale=cfg_scale,
            seed=seed + start,
            return_trajectory_frames=False,
        )
        gen_images_all.append(imgs.cpu())

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_sec = time.perf_counter() - t0
    ms_per_img = (total_sec / max(1, len(prompts))) * 1000.0

    all_gen = torch.cat(gen_images_all, dim=0)
    gen_feats = inception.extract(all_gen, batch_size=batch_size)
    fid = compute_fid_from_features(real_feats, gen_feats)
    clip_score = clip_scorer.score(all_gen, prompts, batch_size=batch_size)

    return {
        "method": label,
        "solver": solver,
        "nfe": nfe,
        "cfg_scale": cfg_scale,
        "fid": round(fid, 2),
        "clip_score": round(clip_score, 2),
        "ms_per_img": round(ms_per_img, 1),
    }


def write_markdown_and_plots(rows: list[dict[str, Any]], out_dir: Path) -> None:
    md_lines = [
        "| Method | Solver | Iso-NFE | CFG | FID ↓ | CLIP-Score ↑ | Latency (ms/img) ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| **{r['method']}** | `{r['solver']}` | {r['nfe']} | {r['cfg_scale']} "
            f"| {r['fid']:.2f} | {r['clip_score']:.2f} | {r['ms_per_img']:.1f} |"
        )
    (out_dir / "benchmark_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Group curves by method label
    methods = list(dict.fromkeys(r["method"] for r in rows))
    palette = ["#2563eb", "#16a34a", "#ea580c", "#dc2626", "#7c3aed"]

    for metric_key, ylabel, title, fname in [
        ("fid", "FID (lower is better ↓)", "Sample Quality vs. Compute Budget (Iso-NFE)", "fid_vs_nfe.png"),
        (
            "clip_score",
            "CLIP-Score (higher is better ↑)",
            "Prompt Alignment vs. Compute Budget (Iso-NFE)",
            "clip_vs_nfe.png",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
        for idx, m in enumerate(methods):
            pts = sorted([r for r in rows if r["method"] == m], key=lambda x: x["nfe"])
            ax.plot(
                [p["nfe"] for p in pts],
                [p[metric_key] for p in pts],
                marker="o",
                linewidth=2.0,
                color=palette[idx % len(palette)],
                label=m,
            )
        ax.set_xlabel("Number of Function Evaluations (Iso-NFE)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(sorted({r["nfe"] for r in rows}))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Iso-NFE FID & CLIP-Score ablation benchmark.")
    parser.add_argument("--cfm-ckpt", type=str, required=True, help="Trained OT-CFM checkpoint")
    parser.add_argument("--ddpm-ckpt", type=str, default=None, help="Optional DDPM baseline checkpoint")
    parser.add_argument("--val-cache", type=str, default="cache/celebahq256_latents/val_cache.pt")
    parser.add_argument("--solvers", type=str, nargs="+", default=["euler", "heun"])
    parser.add_argument("--nfes", type=int, nargs="+", default=[5, 10, 20, 50])
    parser.add_argument("--cfg-scale", type=float, default=4.5)
    parser.add_argument("--num-eval", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default="./results")
    args = parser.parse_args()

    from src.models.encoders import CLIPTextWrapper, VAEWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfm_model, cfm_cfg = load_trained_dit(args.cfm_ckpt, device=device, use_ema=True)
    enc_cfg = _merge_section(EncodersConfig, cfm_cfg.get("encoders"))
    enc_dtype = torch.float16 if device.type == "cuda" else torch.float32

    vae = VAEWrapper(enc_cfg.vae_id, enc_cfg.vae_scale_factor, dtype=enc_dtype).to(device)
    clip_enc = CLIPTextWrapper(enc_cfg.clip_id, enc_cfg.max_token_length, dtype=enc_dtype).to(device)

    val_payload = torch.load(args.val_cache, map_location="cpu", weights_only=False)
    n_eval = min(args.num_eval, len(val_payload["captions"]))
    eval_prompts: list[str] = list(val_payload["captions"][:n_eval])

    if "images_uint8" in val_payload and len(val_payload["images_uint8"]) >= n_eval:
        real_images = val_payload["images_uint8"][:n_eval]
    else:
        print("[Benchmark] Reconstructing reference validation images via frozen SD-VAE...")
        means = val_payload["means"][:n_eval] * enc_cfg.vae_scale_factor
        chunks = [
            vae.decode(means[i : i + args.batch_size].to(device)).cpu()
            for i in range(0, n_eval, args.batch_size)
        ]
        real_images = torch.cat(chunks, dim=0)

    print(f"[Benchmark] Extracting InceptionV3 reference features on {n_eval} validation samples...")
    inception = InceptionFeatureExtractor(device=device)
    clip_scorer = CLIPScoreEvaluator(model_id=enc_cfg.clip_id, device=device)
    real_feats = inception.extract(real_images, batch_size=args.batch_size)

    results: list[dict[str, Any]] = []
    visual_rows: list[torch.Tensor] = []
    showcase_prompt = [eval_prompts[0]]

    for solver in args.solvers:
        label = f"OT-CFM ({solver.capitalize()})"
        row_imgs: list[torch.Tensor] = []
        for nfe in args.nfes:
            metrics = evaluate_configuration(
                label=label,
                model=cfm_model,
                raw_cfg=cfm_cfg,
                vae=vae,
                clip_enc=clip_enc,
                inception=inception,
                clip_scorer=clip_scorer,
                real_feats=real_feats,
                prompts=eval_prompts,
                solver=solver,
                nfe=nfe,
                cfg_scale=args.cfg_scale,
                batch_size=args.batch_size,
                seed=1000,
            )
            results.append(metrics)
            print(f"  -> {metrics}")
            vis_img, _, _ = generate_images(
                cfm_model, cfm_cfg, vae, clip_enc, showcase_prompt, solver=solver, nfe=nfe,
                cfg_scale=args.cfg_scale, seed=42
            )
            row_imgs.append(vis_img.cpu())
        visual_rows.append(torch.cat(row_imgs, dim=0))

    if args.ddpm_ckpt and Path(args.ddpm_ckpt).exists():
        ddpm_model, ddpm_cfg = load_trained_dit(args.ddpm_ckpt, device=device, use_ema=True)
        row_imgs = []
        for nfe in args.nfes:
            metrics = evaluate_configuration(
                label="DDPM Baseline (DDIM)",
                model=ddpm_model,
                raw_cfg=ddpm_cfg,
                vae=vae,
                clip_enc=clip_enc,
                inception=inception,
                clip_scorer=clip_scorer,
                real_feats=real_feats,
                prompts=eval_prompts,
                solver="ddim",
                nfe=nfe,
                cfg_scale=args.cfg_scale,
                batch_size=args.batch_size,
                seed=1000,
            )
            results.append(metrics)
            print(f"  -> {metrics}")
            vis_img, _, _ = generate_images(
                ddpm_model, ddpm_cfg, vae, clip_enc, showcase_prompt, solver="ddim", nfe=nfe,
                cfg_scale=args.cfg_scale, seed=42
            )
            row_imgs.append(vis_img.cpu())
        visual_rows.append(torch.cat(row_imgs, dim=0))

    with open(out_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    write_markdown_and_plots(results, out_dir)
    if visual_rows:
        all_vis = torch.cat(visual_rows, dim=0)
        save_image(all_vis, out_dir / "iso_nfe_visual_comparison.png", nrow=len(args.nfes), padding=4)

    print(f"\n[Benchmark] Complete! Results & figures saved to {out_dir}:")
    print((out_dir / "benchmark_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
