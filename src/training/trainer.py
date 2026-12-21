"""End-to-end Trainer supporting both OT-CFM and DDPM baselines with EMA, AMP, and Auto-Resume."""

from __future__ import annotations

import csv
import math
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.config import ExperimentConfig, save_config
from src.data.latent_dataset import PrecomputedLatentDataset
from src.flow.cfm import ConditionalFlowMatching
from src.flow.ddpm import DDPMScheduler
from src.flow.solvers import sample_ode
from src.models.dit import build_dit_from_config
from src.models.ema import EMAModel, unwrap_model


def resolve_amp_dtype(requested: str, device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return `(use_amp, amp_dtype, use_grad_scaler)` appropriate for current hardware."""
    req = requested.lower()
    if device.type != "cuda" or req in {"no", "fp32", "none"}:
        return False, torch.float32, False
    if req == "bf16" and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.05
) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


class Trainer:
    """Unified training loop for Latent Flow Matching and DDPM on DiT."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        device: torch.device | None = None,
        use_wandb: bool = False,
        offline_encoders: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_wandb = use_wandb
        self.offline_encoders = offline_encoders

        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.output_dir = Path(cfg.training.output_dir)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.sample_dir = self.output_dir / "samples"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.output_dir / "config.yaml")

        # Datasets & Loaders
        cache_dir = Path(cfg.data.cache_dir)
        self.train_ds = PrecomputedLatentDataset(
            cache_dir / "train_cache.pt",
            vae_scale_factor=cfg.encoders.vae_scale_factor,
            deterministic_vae=False,
        )
        val_path = cache_dir / "val_cache.pt"
        self.val_ds = (
            PrecomputedLatentDataset(
                val_path,
                vae_scale_factor=cfg.encoders.vae_scale_factor,
                deterministic_vae=True,
            )
            if val_path.exists()
            else None
        )

        pin_mem = self.device.type == "cuda"
        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers if self.device.type == "cuda" else 0,
            pin_memory=pin_mem,
            drop_last=len(self.train_ds) >= cfg.training.batch_size,
        )
        self.val_loader = (
            DataLoader(
                self.val_ds,
                batch_size=min(cfg.training.batch_size, len(self.val_ds)),
                shuffle=False,
                num_workers=0,
                pin_memory=pin_mem,
            )
            if self.val_ds and len(self.val_ds) > 0
            else None
        )

        # Frozen CLIP & VAE (loaded lazily/conditionally so offline tests need zero downloads)
        self.clip_encoder = None
        self.vae = None
        needs_clip = self.train_ds.context_tokens is None and not offline_encoders
        if needs_clip:
            from src.models.encoders import CLIPTextWrapper

            enc_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
                torch.float16 if self.device.type == "cuda" else torch.float32
            )
            self.clip_encoder = CLIPTextWrapper(
                model_id=cfg.encoders.clip_id,
                max_length=cfg.encoders.max_token_length,
                dtype=enc_dtype,
            ).to(self.device)

        # DiT Backbone + EMA
        raw_model = build_dit_from_config(cfg.model).to(self.device)
        self.ema = EMAModel(raw_model, decay=cfg.training.ema_decay)

        self.model: nn.Module = raw_model
        if (
            cfg.training.use_compile
            and self.device.type == "cuda"
            and platform.system() == "Linux"
        ):
            try:
                self.model = torch.compile(raw_model)
            except Exception as exc:
                print(f"[Trainer] torch.compile skipped ({exc}); continuing eager.")

        # Objective: OT-CFM vs DDPM
        if cfg.generative.objective == "cfm":
            self.cfm = ConditionalFlowMatching(
                coupling=cfg.generative.coupling,
                timestep_sampling=cfg.generative.timestep_sampling,
                logit_mean=cfg.generative.logit_mean,
                logit_std=cfg.generative.logit_std,
                sigma_min=cfg.generative.sigma_min,
            )
            self.ddpm = None
        elif cfg.generative.objective == "ddpm":
            self.cfm = None
            self.ddpm = DDPMScheduler(
                num_timesteps=cfg.generative.ddpm_timesteps,
                beta_schedule=cfg.generative.ddpm_beta_schedule,
                prediction_type=cfg.generative.ddpm_prediction_type,
            )
        else:
            raise ValueError(f"Unsupported objective '{cfg.generative.objective}'")

        # Optimizer, Scheduler, AMP
        self.optimizer = AdamW(
            raw_model.parameters(),
            lr=cfg.training.lr,
            betas=(0.9, 0.95),
            weight_decay=cfg.training.weight_decay,
        )
        self.lr_scheduler = build_cosine_warmup_scheduler(
            self.optimizer, cfg.training.warmup_steps, cfg.training.max_steps
        )
        self.use_amp, self.amp_dtype, use_scaler = resolve_amp_dtype(
            cfg.training.mixed_precision, self.device
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.global_step = 0
        self.best_val_loss = float("inf")
        self.metrics_csv_path = self.output_dir / "metrics.csv"
        self.history: list[dict[str, Any]] = []

    def _get_text_conditioning(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if "context_tokens" in batch and "pooled_context" in batch:
            ctx = batch["context_tokens"].to(self.device, non_blocking=True)
            pooled = batch["pooled_context"].to(self.device, non_blocking=True)
            mask = (
                batch["attention_mask"].to(self.device, non_blocking=True)
                if "attention_mask" in batch
                else None
            )
            return ctx, pooled, mask

        if self.clip_encoder is None:
            raise RuntimeError("Batch lacks precomputed context_tokens and CLIP encoder is disabled.")

        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        mask = batch["attention_mask"].to(self.device, non_blocking=True)
        ctx, pooled = self.clip_encoder.encode_tokens(input_ids, mask)
        return ctx, pooled, mask

    def _compute_batch_loss(
        self, batch: dict[str, Any], eval_mode: bool = False
    ) -> tuple[torch.Tensor, dict[str, float]]:
        x1 = batch["latent"].to(self.device, non_blocking=True)
        ctx, pooled, mask = self._get_text_conditioning(batch)
        force_keep = (
            torch.zeros(x1.shape[0], dtype=torch.bool, device=self.device) if eval_mode else None
        )

        def model_fn(xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.model(
                xt,
                t,
                context_tokens=ctx,
                pooled_context=pooled,
                attention_mask=mask,
                force_drop_mask=force_keep,
            )

        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            if self.cfm is not None:
                return self.cfm.compute_loss(model_fn, x1)
            assert self.ddpm is not None
            return self.ddpm.compute_loss(model_fn, x1)

    @torch.no_grad()
    def evaluate(self) -> float:
        if self.val_loader is None:
            return float("nan")

        self.model.eval()
        losses: list[float] = []
        with self.ema.average_parameters(self.model):
            for batch in self.val_loader:
                # Fix deterministic seed per eval pass for stable validation loss tracking
                _, metrics = self._compute_batch_loss(batch, eval_mode=True)
                losses.append(metrics["loss"])
        self.model.train()
        return sum(losses) / max(1, len(losses))

    @torch.no_grad()
    def generate_preview_grid(self, step: int) -> Path | None:
        if self.offline_encoders:
            return None

        if self.vae is None:
            from src.models.encoders import VAEWrapper

            vae_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.vae = VAEWrapper(
                model_id=self.cfg.encoders.vae_id,
                scale_factor=self.cfg.encoders.vae_scale_factor,
                dtype=vae_dtype,
            ).to(self.device)

        if self.clip_encoder is None:
            from src.models.encoders import CLIPTextWrapper

            enc_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.clip_encoder = CLIPTextWrapper(
                model_id=self.cfg.encoders.clip_id,
                max_length=self.cfg.encoders.max_token_length,
                dtype=enc_dtype,
            ).to(self.device)

        prompts = self.cfg.sampling.preview_prompts
        ctx, pooled, mask = self.clip_encoder.encode_text(prompts)
        n_samples = len(prompts)
        shape = (
            n_samples,
            self.cfg.model.in_channels,
            self.cfg.model.input_size,
            self.cfg.model.input_size,
        )

        # Fixed preview noise across checkpoints so visual progression is directly comparable
        gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        fixed_noise = torch.randn(shape, generator=gen).to(self.device)

        base_model = unwrap_model(self.model)
        base_model.eval()
        with self.ema.average_parameters(base_model):
            def guided_fn(xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                with torch.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    return base_model.forward_with_cfg(
                        xt,
                        t,
                        context_tokens=ctx,
                        pooled_context=pooled,
                        cfg_scale=self.cfg.sampling.cfg_scale,
                        attention_mask=mask,
                    ).float()

            if self.cfm is not None:
                res = sample_ode(
                    guided_fn,
                    shape=shape,
                    device=self.device,
                    solver=self.cfg.sampling.solver,
                    nfe=self.cfg.sampling.nfe,
                    noise=fixed_noise,
                )
            else:
                assert self.ddpm is not None
                res = self.ddpm.sample_ddim(
                    guided_fn,
                    shape=shape,
                    device=self.device,
                    nfe=self.cfg.sampling.nfe,
                    noise=fixed_noise,
                )

            images = self.vae.decode(res.samples)

        base_model.train()
        grid_path = self.sample_dir / f"step_{step:06d}.png"
        nrow = max(1, int(math.ceil(math.sqrt(n_samples))))
        save_image(images.cpu(), grid_path, nrow=nrow, padding=4)
        return grid_path

    def save_checkpoint(self, filename: str = "latest.pt") -> Path:
        base_model = unwrap_model(self.model)
        ckpt_path = self.ckpt_dir / filename
        payload = {
            "step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "config": self.cfg.to_dict(),
            "model": base_model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        # Atomic write via temporary path so Colab disconnects never corrupt latest.pt
        tmp_path = ckpt_path.with_suffix(".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> int:
        ckpt_path = Path(path)
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        unwrap_model(self.model).load_state_dict(payload["model"])
        self.ema.load_state_dict(payload["ema"], device=self.device)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.lr_scheduler.load_state_dict(payload["lr_scheduler"])
        if "scaler" in payload and self.scaler.is_enabled():
            self.scaler.load_state_dict(payload["scaler"])
        self.global_step = int(payload["step"])
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        print(f"[Trainer] Resumed from {ckpt_path} at step {self.global_step}")
        return self.global_step

    def _append_csv_and_plot(self, row: dict[str, Any]) -> None:
        self.history.append(row)
        write_header = not self.metrics_csv_path.exists()
        fieldnames = [
            "step",
            "train_loss",
            "loss_t_low",
            "loss_t_mid",
            "loss_t_high",
            "val_loss",
            "lr",
            "steps_per_sec",
        ]
        with open(self.metrics_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in fieldnames})

        if len(self.history) >= 2:
            steps = [r["step"] for r in self.history]
            tr_losses = [r["train_loss"] for r in self.history]
            fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=140)
            ax.plot(steps, tr_losses, label="Train Loss", color="#2563eb", linewidth=1.6)
            val_pts = [(r["step"], r["val_loss"]) for r in self.history if r.get("val_loss") is not None]
            if val_pts:
                ax.plot(
                    [p[0] for p in val_pts],
                    [p[1] for p in val_pts],
                    label="Val Loss (EMA)",
                    color="#dc2626",
                    marker="o",
                    linewidth=1.8,
                )
            ax.set_xlabel("Optimization Step")
            ax.set_ylabel("MSE Loss")
            ax.set_title(f"Training Dynamics — {self.cfg.experiment_name}")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(self.output_dir / "loss_curve.png")
            plt.close(fig)

    def train(self, resume: str | None = None) -> dict[str, Any]:
        if resume == "auto":
            latest = self.ckpt_dir / "latest.pt"
            if latest.exists():
                self.load_checkpoint(latest)
        elif resume:
            self.load_checkpoint(resume)

        wandb_run = None
        if self.use_wandb:
            import wandb

            wandb_run = wandb.init(
                project="latent-flow-dit",
                name=self.cfg.experiment_name,
                config=self.cfg.to_dict(),
                resume="allow",
            )

        base_model = unwrap_model(self.model)
        num_params_m = base_model.num_parameters() / 1e6
        print(
            f"[Trainer] Starting '{self.cfg.experiment_name}' | Objective={self.cfg.generative.objective.upper()} "
            f"| Model={self.cfg.model.variant} ({num_params_m:.2f}M params) | Device={self.device} "
            f"| AMP={self.amp_dtype} | MaxSteps={self.cfg.training.max_steps}"
        )

        self.model.train()
        grad_accum = max(1, self.cfg.training.grad_accum_steps)
        data_iter = iter(self.train_loader)
        running_metrics = {"loss": 0.0, "loss_t_low": 0.0, "loss_t_mid": 0.0, "loss_t_high": 0.0}
        steps_since_log = 0
        t_start = time.perf_counter()

        while self.global_step < self.cfg.training.max_steps:
            self.optimizer.zero_grad(set_to_none=True)
            step_metrics = {"loss": 0.0, "loss_t_low": 0.0, "loss_t_mid": 0.0, "loss_t_high": 0.0}

            for _ in range(grad_accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)

                loss, batch_metrics = self._compute_batch_loss(batch, eval_mode=False)
                scaled_loss = loss / grad_accum

                if self.scaler.is_enabled():
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                for k in step_metrics:
                    step_metrics[k] += batch_metrics[k] / grad_accum

            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    base_model.parameters(), self.cfg.training.max_grad_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    base_model.parameters(), self.cfg.training.max_grad_norm
                )
                self.optimizer.step()

            self.lr_scheduler.step()
            self.ema.update(self.model)
            self.global_step += 1
            steps_since_log += 1

            for k in running_metrics:
                running_metrics[k] += step_metrics[k]

            should_log = (
                self.global_step % self.cfg.training.log_every == 0
                or self.global_step == 1
                or self.global_step == self.cfg.training.max_steps
            )
            should_val = (
                self.val_loader is not None
                and (
                    self.global_step % self.cfg.training.val_every == 0
                    or self.global_step == self.cfg.training.max_steps
                )
            )

            val_loss: float | None = None
            if should_val:
                val_loss = self.evaluate()
                if not math.isnan(val_loss) and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best.pt")

            if should_log or should_val:
                elapsed = max(1e-6, time.perf_counter() - t_start)
                steps_per_sec = steps_since_log / elapsed
                denom = max(1, steps_since_log)
                avg_loss = running_metrics["loss"] / denom
                lr_now = self.optimizer.param_groups[0]["lr"]

                row = {
                    "step": self.global_step,
                    "train_loss": round(avg_loss, 6),
                    "loss_t_low": round(running_metrics["loss_t_low"] / denom, 6),
                    "loss_t_mid": round(running_metrics["loss_t_mid"] / denom, 6),
                    "loss_t_high": round(running_metrics["loss_t_high"] / denom, 6),
                    "val_loss": round(val_loss, 6) if val_loss is not None else None,
                    "lr": lr_now,
                    "steps_per_sec": round(steps_per_sec, 2),
                }
                self._append_csv_and_plot(row)

                val_str = f" | val_loss={val_loss:.4f}" if val_loss is not None else ""
                print(
                    f"[Step {self.global_step:06d}/{self.cfg.training.max_steps:06d}] "
                    f"loss={avg_loss:.4f}{val_str} | lr={lr_now:.2e} | {steps_per_sec:.2f} it/s"
                )
                if wandb_run is not None:
                    wandb_run.log({k: v for k, v in row.items() if v is not None}, step=self.global_step)

                running_metrics = {"loss": 0.0, "loss_t_low": 0.0, "loss_t_mid": 0.0, "loss_t_high": 0.0}
                steps_since_log = 0
                t_start = time.perf_counter()

            if self.global_step % self.cfg.training.sample_every == 0:
                grid_path = self.generate_preview_grid(self.global_step)
                if grid_path is not None and wandb_run is not None:
                    import wandb

                    wandb_run.log({"preview_samples": wandb.Image(str(grid_path))}, step=self.global_step)

            if (
                self.global_step % self.cfg.training.save_every == 0
                or self.global_step == self.cfg.training.max_steps
            ):
                self.save_checkpoint("latest.pt")

        if wandb_run is not None:
            wandb_run.finish()

        return {
            "final_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "checkpoint": str(self.ckpt_dir / "latest.pt"),
        }
