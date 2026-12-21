"""Production-ready FastAPI inference server for LatentFlow-DiT (GPU & CPU-only compatible).

Endpoints:
  - GET  /health          : Service status, device (cuda/cpu), and loaded checkpoint telemetry
  - POST /generate        : Generate 256x256 portrait(s), returning Base64 PNG + latency metadata
  - POST /generate/image  : Stream raw PNG bytes directly (easy curl / frontend integration)
  - GET  /docs            : Interactive OpenAPI Swagger UI

Run locally (CPU or GPU):
  uvicorn app.api:app --host 0.0.0.0 --port 8000

Run without downloading model weights (for CI / frontend integration testing):
  MOCK_MODE=1 uvicorn app.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class GenerateRequest(BaseModel):
    prompt: str = Field(
        default="a close-up portrait of a man with dark hair, beard, and serious expression",
        min_length=1,
        max_length=300,
        description="Text description guiding portrait synthesis.",
    )
    solver: Literal["heun", "euler", "midpoint", "rk4", "ddim"] = Field(
        default="heun",
        description="ODE or DDIM integrator. 'heun' gives the best low-NFE accuracy.",
    )
    nfe: int = Field(
        default=10,
        ge=4,
        le=50,
        description="Compute budget (Iso-NFE). Use 5-10 on CPU-only machines, 20 on GPU.",
    )
    cfg_scale: float = Field(
        default=2.5,
        ge=1.0,
        le=9.0,
        description="Classifier-Free Guidance scale (2.0-2.5 recommended sweet spot).",
    )
    seed: int = Field(default=42, ge=0, description="Deterministic random seed.")


class GenerateResponse(BaseModel):
    image_base64: str
    prompt: str
    solver: str
    actual_nfe: int
    cfg_scale: float
    seed: int
    device: str
    latency_ms: float
    mock_mode: bool


class InferenceEngine:
    """Lazy-loading inference engine supporting CUDA, CPU-only, and offline MOCK_MODE."""

    def __init__(self) -> None:
        self.device = self._resolve_device()
        self.mock_mode = os.environ.get("MOCK_MODE", "0").lower() in {"1", "true", "yes"}
        self.ckpt_path: str | None = None
        self.model: Any = None
        self.raw_cfg: dict[str, Any] = {}
        self.vae: Any = None
        self.clip_enc: Any = None

    @staticmethod
    def _resolve_device() -> torch.device:
        forced = os.environ.get("FORCE_CPU", "0").lower() in {"1", "true", "yes"}
        if not forced and torch.cuda.is_available():
            return torch.device("cuda")
        # Optimize PyTorch CPU threading on laptops / containers without a GPU
        cpu_threads = int(os.environ.get("CPU_THREADS", max(1, (os.cpu_count() or 4) // 2)))
        torch.set_num_threads(cpu_threads)
        return torch.device("cpu")

    def ensure_loaded(self) -> None:
        if self.mock_mode or self.model is not None:
            return

        from app.gradio_app import resolve_checkpoint_path
        from scripts.infer import load_trained_dit
        from src.config import EncodersConfig, _merge_section
        from src.models.encoders import CLIPTextWrapper, VAEWrapper

        ckpt_path = resolve_checkpoint_path(os.environ.get("CKPT_PATH"))
        self.ckpt_path = ckpt_path
        self.model, self.raw_cfg = load_trained_dit(ckpt_path, device=self.device, use_ema=True)

        enc_cfg = _merge_section(EncodersConfig, self.raw_cfg.get("encoders"))
        enc_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.vae = VAEWrapper(enc_cfg.vae_id, enc_cfg.vae_scale_factor, dtype=enc_dtype).to(
            self.device
        )
        self.clip_enc = CLIPTextWrapper(
            enc_cfg.clip_id, enc_cfg.max_token_length, dtype=enc_dtype
        ).to(self.device)

    def generate(self, req: GenerateRequest) -> tuple[Image.Image, int, float]:
        t0 = time.perf_counter()
        if self.mock_mode:
            rng = np.random.default_rng(req.seed)
            arr = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return Image.fromarray(arr), req.nfe, elapsed_ms

        self.ensure_loaded()
        from scripts.infer import generate_images

        imgs, _, actual_nfe = generate_images(
            model=self.model,
            raw_cfg=self.raw_cfg,
            vae=self.vae,
            clip_encoder=self.clip_enc,
            prompts=[req.prompt],
            solver=req.solver,
            nfe=req.nfe,
            cfg_scale=req.cfg_scale,
            seed=req.seed,
            return_trajectory_frames=False,
        )
        arr = (imgs[0].cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Image.fromarray(arr), actual_nfe, elapsed_ms


engine = InferenceEngine()

app = FastAPI(
    title="LatentFlow-DiT Inference API",
    description=(
        "REST API for Text-to-Image Latent Optimal-Transport Conditional Flow Matching (DiT-S/2). "
        "Runs on both CUDA GPUs and CPU-only machines (5-10 NFE fast Heun integration)."
    ),
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": str(engine.device),
        "cuda_available": torch.cuda.is_available(),
        "mock_mode": engine.mock_mode,
        "model_loaded": engine.model is not None,
        "checkpoint": engine.ckpt_path,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate_json(req: GenerateRequest) -> GenerateResponse:
    try:
        pil_img, actual_nfe, latency_ms = engine.generate(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return GenerateResponse(
        image_base64=b64,
        prompt=req.prompt,
        solver=req.solver,
        actual_nfe=actual_nfe,
        cfg_scale=req.cfg_scale,
        seed=req.seed,
        device=str(engine.device),
        latency_ms=round(latency_ms, 2),
        mock_mode=engine.mock_mode,
    )


@app.post("/generate/image", response_class=Response)
def generate_png(req: GenerateRequest) -> Response:
    try:
        pil_img, actual_nfe, latency_ms = engine.generate(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={
            "X-Solver": req.solver,
            "X-Actual-NFE": str(actual_nfe),
            "X-Latency-Ms": f"{latency_ms:.2f}",
            "X-Device": str(engine.device),
        },
    )
