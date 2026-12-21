"""Integration tests for offline Trainer loop, checkpoint auto-resume, and FID metric math."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import ExperimentConfig
from src.data.latent_dataset import create_synthetic_latent_cache
from src.evaluation.metrics import compute_fid_from_features
from src.training.trainer import Trainer


def test_fid_from_features_properties() -> None:
    rng = np.random.default_rng(42)
    feats_a = rng.normal(loc=0.0, scale=1.0, size=(128, 32))
    feats_b = rng.normal(loc=1.5, scale=1.2, size=(128, 32))

    fid_same = compute_fid_from_features(feats_a, feats_a)
    fid_shifted = compute_fid_from_features(feats_a, feats_b)

    assert fid_same < 1e-4
    assert fid_shifted > 10.0


@pytest.mark.parametrize("objective", ["cfm", "ddpm"])
def test_trainer_end_to_end_and_checkpoint_resume(tmp_path: Path, objective: str) -> None:
    cache_dir = create_synthetic_latent_cache(
        tmp_path / "cache",
        num_train=16,
        num_val=8,
        latent_channels=4,
        latent_size=8,
        max_token_length=16,
        context_dim=64,
    )
    out_dir = tmp_path / f"out_{objective}"

    cfg = ExperimentConfig(experiment_name=f"test_{objective}")
    cfg.data.cache_dir = str(cache_dir)
    cfg.data.latent_size = 8
    cfg.encoders.max_token_length = 16
    cfg.encoders.context_dim = 64

    cfg.model.variant = "custom_tiny"
    cfg.model.input_size = 8
    cfg.model.patch_size = 2
    cfg.model.hidden_size = 64
    cfg.model.depth = 2
    cfg.model.num_heads = 4
    cfg.model.context_dim = 64

    cfg.generative.objective = objective
    cfg.training.batch_size = 8
    cfg.training.max_steps = 3
    cfg.training.warmup_steps = 1
    cfg.training.mixed_precision = "no"
    cfg.training.use_compile = False
    cfg.training.log_every = 1
    cfg.training.val_every = 2
    cfg.training.save_every = 3
    cfg.training.sample_every = 1000
    cfg.training.output_dir = str(out_dir)

    trainer = Trainer(cfg, offline_encoders=True)
    res1 = trainer.train()
    assert res1["final_step"] == 3
    assert (out_dir / "checkpoints" / "latest.pt").exists()
    assert (out_dir / "metrics.csv").exists()

    # Extend max_steps to 5 and verify seamless --resume auto recovery
    cfg.training.max_steps = 5
    trainer_resumed = Trainer(cfg, offline_encoders=True)
    res2 = trainer_resumed.train(resume="auto")
    assert res2["final_step"] == 5
