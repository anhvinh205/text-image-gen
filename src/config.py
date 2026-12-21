"""Typed YAML configuration management with CLI dot-list overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    dataset_name: str = "Ryan-sjtu/celebahq-caption"
    split: str = "train"
    image_size: int = 256
    latent_channels: int = 4
    latent_size: int = 32
    val_ratio: float = 0.02
    cache_dir: str = "./cache/celebahq256_latents"
    num_workers: int = 2


@dataclass
class EncodersConfig:
    vae_id: str = "stabilityai/sd-vae-ft-ema"
    vae_scale_factor: float = 0.18215
    clip_id: str = "openai/clip-vit-large-patch14"
    max_token_length: int = 77
    context_dim: int = 768


@dataclass
class ModelConfig:
    variant: str = "DiT-S/2"
    in_channels: int = 4
    input_size: int = 32
    patch_size: int = 2
    hidden_size: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    context_dim: int = 768
    cfg_drop_prob: float = 0.10


@dataclass
class GenerativeConfig:
    objective: str = "cfm"  # "cfm" or "ddpm"
    coupling: str = "ot"  # "ot" or "independent"
    timestep_sampling: str = "logit_normal"  # "logit_normal" or "uniform"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    sigma_min: float = 0.0
    ddpm_timesteps: int = 1000
    ddpm_beta_schedule: str = "cosine"
    ddpm_prediction_type: str = "epsilon"


@dataclass
class TrainingConfig:
    batch_size: int = 256
    grad_accum_steps: int = 1
    max_steps: int = 60000
    lr: float = 2.0e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1500
    max_grad_norm: float = 1.0
    ema_decay: float = 0.9999
    mixed_precision: str = "bf16"
    use_compile: bool = True
    log_every: int = 100
    val_every: int = 2500
    sample_every: int = 5000
    save_every: int = 5000
    output_dir: str = "./outputs/dit_small_cfm"


@dataclass
class SamplingConfig:
    solver: str = "heun"
    nfe: int = 20
    cfg_scale: float = 4.5
    preview_prompts: list[str] = field(
        default_factory=lambda: [
            "a photography of a young woman with blonde hair smiling and wearing eyeglasses",
            "a close-up portrait of a man with dark hair, beard, and serious expression",
            "a photography of a woman with wavy brown hair and red lipstick smiling",
            "a portrait of an older man with gray hair wearing a suit and tie",
        ]
    )


@dataclass
class ExperimentConfig:
    experiment_name: str = "dit_small_ot_cfm_celebahq256"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    encoders: EncodersConfig = field(default_factory=EncodersConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    generative: GenerativeConfig = field(default_factory=GenerativeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_section(dataclass_cls: type, raw: dict[str, Any] | None) -> Any:
    if not raw:
        return dataclass_cls()
    valid_keys = {f for f in dataclass_cls.__dataclass_fields__}
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return dataclass_cls(**filtered)


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load an ExperimentConfig from YAML and apply optional key=value overrides."""
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Invalid override '{item}'. Expected format section.key=value")
            key_path, raw_val = item.split("=", 1)
            parsed_val = yaml.safe_load(raw_val)
            parts = key_path.split(".")
            cursor = raw
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = parsed_val

    return ExperimentConfig(
        experiment_name=raw.get("experiment_name", "dit_experiment"),
        seed=int(raw.get("seed", 42)),
        data=_merge_section(DataConfig, raw.get("data")),
        encoders=_merge_section(EncodersConfig, raw.get("encoders")),
        model=_merge_section(ModelConfig, raw.get("model")),
        generative=_merge_section(GenerativeConfig, raw.get("generative")),
        training=_merge_section(TrainingConfig, raw.get("training")),
        sampling=_merge_section(SamplingConfig, raw.get("sampling")),
    )


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
