# LatentFlow-DiT: Optimal-Transport Conditional Flow Matching with Diffusion Transformers

[![CI](https://github.com/anhvinh205/text-image-gen/actions/workflows/ci.yml/badge.svg)](https://github.com/anhvinh205/text-image-gen/actions/workflows/ci.yml)
[![Open Demo & FastAPI In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anhvinh205/text-image-gen/blob/main/notebooks/Colab_Demo_and_API.ipynb)
[![Open Training In Colab](https://img.shields.io/badge/Colab-Train%20%26%20Benchmark-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/anhvinh205/text-image-gen/blob/main/notebooks/Colab_Train_and_Benchmark.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Pretrained%20FP16%20Weights-FFD21E)](https://huggingface.co/Tomdeptry/latent-flow-dit-celebahq)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B%20%7C%20SDPA%20%7C%20BF16-ee4c2c.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A from-scratch PyTorch implementation of **Latent Optimal-Transport Conditional Flow Matching (OT-CFM)** for Text-to-Image synthesis using a custom **42.1M-parameter Diffusion Transformer (`TextConditionedDiT`)**, benchmarked head-to-head against a strictly controlled **DDPM/DDIM baseline** across identical **Iso-NFE** compute budgets—complete with a **FastAPI REST service**, **Gradio Web Studio**, **CPU/GPU Dockerfiles**, and **GitHub Actions CI**.

> **Try It Immediately:**
> - **1-Click on Google Colab (Free T4 GPU):** Click **Open in Colab** above to launch the **FastAPI Swagger `/docs` server + Gradio Studio** (`notebooks/Colab_Demo_and_API.ipynb`).
> - **1-Command with Docker (CPU or GPU):** Clone this repo and run `docker compose up --build api` to serve FastAPI at `http://localhost:8000/docs`—even on a laptop without a GPU.

![Iso-NFE Benchmark: OT-CFM vs DDPM](assets/fid_clip_benchmark.png)

---

## Table of Contents

- [Experimental Highlights](#experimental-highlights)
- [Selected Visual Results & CFG Ablation](#selected-visual-results--cfg-ablation)
- [Complete Iso-NFE Benchmark Table](#complete-iso-nfe-benchmark-table)
- [Training & Generalization Dynamics](#training--generalization-dynamics)
- [System Architecture & Mathematical Formulation](#system-architecture--mathematical-formulation)
- [Repository Structure](#repository-structure)
- [Quickstart: Training, Inference & CPU-Only Usage](#quickstart-training-inference--cpu-only-usage)
- [FastAPI REST Serving & Docker Deployment](#fastapi-rest-serving--docker-deployment)
- [Engineering Insights, Failure Cases & Next Steps](#engineering-insights-failure-cases--next-steps)
- [References](#references)

---

## Experimental Highlights

Evaluated on **500 held-out validation pairs** from `Ryan-sjtu/celebahq-caption` ($256 \times 256$):

- **6.8× Lower FID at 5 NFE:** Under an ultra-tight 5-evaluation compute budget (~11.3 ms/image on A100), **OT-CFM (Heun)** reaches **FID = 44.34** (`CLIP = 21.68`) whereas the identical **DDPM/DDIM** baseline collapses to **FID = 302.11** (`CLIP = 15.49`).
- **2.1× Faster than 50-NFE DDIM with Better Quality:** At **20 NFE** (`23.3 ms/img`), **OT-CFM (Heun)** achieves the best overall **FID = 41.98** (`CLIP = 21.73`), outperforming **50-NFE DDIM** (**FID = 53.03**, `48.8 ms/img`) using $2.5\times$ fewer neural function evaluations.
- **Strictly Controlled Apples-to-Apples Ablation:** Both OT-CFM and DDPM share the exact same `DiT-S/2` backbone (`42.1M` params), identical SD-VAE latent cache (`29,400` train / `600` val), identical batch size (`256`), and both reach their minimum EMA validation loss at **Step 17,500** (`best.pt`).
- **Practical CPU-Only Inference:** Because OT-CFM stays coherent at just **5–10 NFE**, a standard 12-thread laptop CPU integrates the `DiT-S/2` ODE in **~3.7–3.9 seconds** (`heun`, `nfe=5–10`).

---

## Selected Visual Results & CFG Ablation

![Selected 256x256 Samples](assets/selected_samples.png)

![Classifier-Free Guidance Ablation](assets/cfg_ablation.png)

---

## Complete Iso-NFE Benchmark Table

Measured on 500 unseen validation prompts (`best.pt` EMA checkpoints at Step 17,500, NVIDIA A100-80GB, `BF16`, `batch_size=32`, `CFG w=4.5`):

| Method | Solver | Iso-NFE | CFG | FID ↓ | CLIP-Score ↑ | Latency (ms/img) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **OT-CFM (Euler)** | `euler` | 5 | 4.5 | 50.05 | **21.83** | 12.8 |
| **OT-CFM (Euler)** | `euler` | 10 | 4.5 | 43.95 | 21.69 | 15.7 |
| **OT-CFM (Euler)** | `euler` | 20 | 4.5 | 42.26 | 21.69 | 23.3 |
| **OT-CFM (Euler)** | `euler` | 50 | 4.5 | 42.46 | 21.67 | 47.3 |
| **OT-CFM (Heun)** | `heun` | 5 | 4.5 | **44.34** | 21.68 | **11.3** |
| **OT-CFM (Heun)** | `heun` | 10 | 4.5 | 43.54 | 21.75 | 15.3 |
| **OT-CFM (Heun)** | `heun` | 20 | 4.5 | **41.98** | 21.73 | **23.3** |
| **OT-CFM (Heun)** | `heun` | 50 | 4.5 | 42.78 | 21.68 | 47.3 |
| **OT-CFM (RK4)** | `rk4` | 5 | 4.5 | 47.01 | 21.69 | 11.3 |
| **OT-CFM (RK4)** | `rk4` | 10 | 4.5 | **42.52** | 21.73 | 15.3 |
| **OT-CFM (RK4)** | `rk4` | 20 | 4.5 | 42.15 | 21.72 | 23.5 |
| **OT-CFM (RK4)** | `rk4` | 50 | 4.5 | 42.96 | 21.66 | 47.4 |
| **DDPM Baseline (DDIM)** | `ddim` | 5 | 4.5 | 302.11 | 15.49 | 11.7 |
| **DDPM Baseline (DDIM)** | `ddim` | 10 | 4.5 | 148.39 | 19.25 | 15.8 |
| **DDPM Baseline (DDIM)** | `ddim` | 20 | 4.5 | 69.19 | 21.22 | 24.0 |
| **DDPM Baseline (DDIM)** | `ddim` | 50 | 4.5 | 53.03 | 21.68 | 48.8 |

---

## Training & Generalization Dynamics

![Training & Generalization Dynamics](assets/training_dynamics.png)

- **Shared Optimal Generalization Point:** Both OT-CFM (`Val MSE = 0.6205`) and DDPM (`Val MSE = 0.2202`) achieve their lowest EMA validation loss at **Step 17,500** (~152 epochs over 29,400 cached latents).
- **Overfitting Diagnostics (>30k steps):** Continuing OT-CFM to Step 60,000 (~522 epochs without horizontal-flip augmentation) reduces training MSE to `0.535` while EMA validation loss climbs to `0.759`—visibly producing over-sharpened, painterly skin textures. Automated EMA early-stopping (`best.pt`) cleanly preserves generalization.
- *(Note: Raw MSE scales between OT-CFM and DDPM are not directly comparable because DDPM predicts unit-variance noise $\epsilon \sim \mathcal{N}(0, I)$ while OT-CFM predicts straight-line velocity $x_1 - x_0$; FID and CLIP-Score are the objective evaluation metrics.)*

---

## System Architecture & Mathematical Formulation

```mermaid
flowchart LR
    subgraph Precompute["Offline Latent Cache (~490 MB / 30k imgs)"]
        IMG["RGB Image 256x256"] --> VAE_E["Frozen SD-VAE Encoder"]
        VAE_E --> MOM["Posterior (mean, std) 32x32x4"]
    end

    subgraph Conditioning["Text Conditioning"]
        TXT["Text Prompt"] --> CLIP["Frozen CLIP ViT-L/14"]
        CLIP --> TOK["Token States [B, 77, 768]"]
        CLIP --> POOL["Pooled Vector [B, 768]"]
    end

    subgraph FlowMatching["OT-CFM Training & ODE Sampling"]
        Z0["Noise x_0 ~ N(0, I)"] --> OT["Minibatch OT Assignment"]
        MOM --> Z1["Latent x_1 = (mu + sigma*eps) * 0.18215"]
        OT --> INTERP["x_t = (1 - t) x_0 + t x_1"]
        Z1 --> INTERP
        INTERP --> DIT["TextConditionedDiT (AdaLN-Zero + Cross-Attn)"]
        TOK --> DIT
        POOL --> DIT
        DIT --> VEL["Predicted Velocity v_theta(x_t, t, c)"]
        VEL --> ODE["Iso-NFE ODE Solver (Heun / RK4)"]
        ODE --> VAE_D["Frozen SD-VAE Decoder"]
        VAE_D --> OUT["Generated 256x256 RGB"]
    end
```

### Core Mathematical Objective

Let $x_0 \sim \mathcal{N}(0, I)$ denote standard Gaussian noise at $t = 0$ and $x_1 \in \mathbb{R}^{4 \times 32 \times 32}$ denote scaled SD-VAE latents (`scale_factor = 0.18215`) at $t = 1$ paired with text condition $c$.

1. **Minibatch Optimal-Transport Coupling (`src/flow/cfm.py`):** Given a batch $\{(x_{1,j}, c_j)\}_{j=1}^B$ and independent noise $\{x_{0,i}\}_{i=1}^B$, we solve the exact Monge linear sum assignment $\pi^* = \arg\min_{\pi \in S_B} \sum_{j=1}^B \|x_{0,\pi(j)} - x_{1,j}\|_2^2$ via the Hungarian algorithm. **Only $x_0$ is permuted** ($\tilde{x}_{0,j} = x_{0,\pi^*(j)}$), strictly preserving image–caption alignment $(x_{1,j}, c_j)$ while reducing transport path crossings.
2. **Conditional Linear Path & Logit-Normal Timesteps:**
   $$x_t = (1 - t)\tilde{x}_0 + t x_1, \qquad u_t = x_1 - \tilde{x}_0$$
   $$\mathcal{L}_{\text{OT-CFM}}(\theta) = \mathbb{E}_{t \sim p(t),\, (\tilde{x}_0, x_1, c)} \left[ \left\| v_\theta(x_t, t, c) - (x_1 - \tilde{x}_0) \right\|_2^2 \right]$$
   where $t = \sigma(u),\, u \sim \mathcal{N}(0, 1)$ concentrates updates on intermediate transport states (Stable Diffusion 3).
3. **Classifier-Free Guided ODE Integration ($t: 0 \rightarrow 1$):**
   $$\frac{dx}{dt} = \tilde{v}_\theta(x, t, c) = v_\theta(x, t, \varnothing) + w \cdot \big(v_\theta(x, t, c) - v_\theta(x, t, \varnothing)\big)$$

### Model Variants

| Variant | Config | Depth | Hidden Dim | Heads | Parameters | Target Hardware |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`DiT-S/2`** | `configs/dit_small_cfm.yaml` | 12 | 384 | 6 | **42.1M** | Single GPU (L4 / A100 / G4) & CPU inference |
| **`DiT-B/2`** | `configs/dit_base_cfm.yaml` | 12 | 768 | 12 | **166.8M** | 40 GB – 96 GB GPU (A100 / G4) |

---

## Repository Structure

```text
text-image-gen/
├── .github/workflows/ci.yml      # GitHub Actions CI (ruff lint + 23 pytest tests on CPU)
├── assets/                       # Verified benchmark charts, loss dynamics, and curated samples
├── configs/
│   ├── dit_small_cfm.yaml        # Flagship DiT-S/2 (42.1M) OT-CFM + Logit-Normal
│   ├── dit_small_ddpm.yaml       # Controlled DDPM/DDIM ablation baseline on DiT-S/2
│   └── dit_base_cfm.yaml         # High-capacity DiT-B/2 (166.8M) for 40GB-96GB GPUs
├── src/
│   ├── config.py                 # Typed dataclass config & CLI dot-override loader
│   ├── flow/
│   │   ├── cfm.py                # OT-CFM loss, Hungarian coupling, Logit-Normal t
│   │   ├── solvers.py            # Iso-NFE Euler, Midpoint, Heun, and RK4 integrators
│   │   └── ddpm.py               # Cosine/Linear DDPM training & arbitrary-NFE DDIM
│   ├── models/
│   │   ├── dit.py                # TextConditionedDiT (7-gate AdaLN-Zero + Cross-Attn + CFG)
│   │   ├── ema.py                # FP32 shadow EMA with context-managed weight swapping
│   │   └── encoders.py           # Frozen SD-VAE & CLIP ViT-L/14 wrappers
│   ├── data/
│   │   └── latent_dataset.py     # RAM-resident posterior moment dataset & synthetic generator
│   ├── training/
│   │   └── trainer.py            # BF16/FP16 AMP, torch.compile, atomic resume, CSV/W&B logs
│   └── evaluation/
│       └── metrics.py            # Self-contained InceptionV3 FID & CLIP-Score evaluators
├── scripts/
│   ├── precompute_latents.py     # Batch VAE + CLIP tokenizer cache builder (~490 MB / 30k imgs)
│   ├── train.py                  # Training CLI with --resume auto & --set overrides
│   ├── infer.py                  # Sample grid & continuous ODE trajectory GIF exporter
│   ├── benchmark.py              # Automated Iso-NFE ablation table & Matplotlib plot suite
│   ├── make_readme_figures.py    # Automated CFG sweep & training progression generator
│   └── push_to_hub.py            # Exports slim FP16 EMA weights (~76 MB) & uploads to HF Hub
├── app/
│   ├── api.py                    # FastAPI REST inference server (/health, /generate, /docs)
│   └── gradio_app.py             # Interactive Web Studio (Colab & Hugging Face Spaces)
├── Dockerfile                    # CUDA GPU container image
├── Dockerfile.cpu                # Lightweight CPU-only container image (~1 GB)
├── docker-compose.yml            # One-command CPU/GPU FastAPI & Gradio orchestration
├── notebooks/
│   ├── Colab_Demo_and_API.ipynb  # 1-Click Free T4 GPU Demo + FastAPI Swagger + Gradio
│   └── Colab_Train_and_Benchmark.ipynb
└── tests/                        # 23 Pytest unit, Trainer resume & FastAPI contract tests
```

---

## Quickstart: Training, Inference & CPU-Only Usage

### 1. Clone & Verify Installation (Works on CPU — Zero GPU Required)
```bash
git clone https://github.com/anhvinh205/text-image-gen.git
cd text-image-gen

# For CPU-only machines, install CPU PyTorch wheels first:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[app,dev]"

# Run all 23 unit, solver, offline trainer & FastAPI tests (~20s on CPU)
pytest -v
```

### 2. Precompute Latent Cache & Train from Scratch (GPU Recommended)
```bash
# Encode 30,000 CelebA-HQ 256x256 images into a single ~490 MB FP16 posterior archive
python scripts/precompute_latents.py --config configs/dit_small_cfm.yaml

# Train flagship DiT-S/2 with Optimal-Transport Conditional Flow Matching
python scripts/train.py --config configs/dit_small_cfm.yaml --resume auto

# Train controlled DDPM baseline on the exact same cached latents
python scripts/train.py --config configs/dit_small_ddpm.yaml --resume auto --set training.max_steps=35000
```

### 3. Run Iso-NFE Benchmark & Export Slim FP16 Checkpoint (~76 MB)
```bash
python scripts/benchmark.py \
    --cfm-ckpt outputs/dit_small_cfm/checkpoints/best.pt \
    --ddpm-ckpt outputs/dit_small_ddpm/checkpoints/best.pt \
    --val-cache cache/celebahq256_latents/val_cache.pt \
    --solvers euler heun rk4 --nfes 5 10 20 50 --num-eval 500 --out-dir results

# Strip optimizer states & compress 643 MB training checkpoint -> ~76 MB FP16 EMA for serving
python scripts/push_to_hub.py \
    --ckpt outputs/dit_small_cfm/checkpoints/best.pt \
    --repo-id Tomdeptry/latent-flow-dit-celebahq
```

### 4. Generate Portraits & ODE Trajectory GIF (GPU or CPU-Only Laptop)
```bash
# Recommended settings: Heun solver, CFG=2.5 (use nfe=8-10 on CPU, nfe=20 on GPU)
python scripts/infer.py \
    --ckpt checkpoints/best_ema_fp16.pt \
    --solver heun --nfe 10 --cfg-scale 2.5 --save-gif
```

---

## FastAPI REST Serving & Docker Deployment

### Option A — Run FastAPI Directly (Swagger UI at `http://localhost:8000/docs`)
```bash
# Real inference (auto-uses CUDA if available, otherwise optimized multi-thread CPU)
CKPT_PATH=checkpoints/best_ema_fp16.pt uvicorn app.api:app --host 0.0.0.0 --port 8000

# Offline dry-run mode (test API & client integration without model weights)
MOCK_MODE=1 uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Test endpoints with `curl`:
```bash
curl http://localhost:8000/health

curl -X POST "http://localhost:8000/generate/image" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a portrait of a smiling woman with wavy brown hair", "solver": "heun", "nfe": 10, "cfg_scale": 2.5, "seed": 42}' \
  --output generated.png
```

### Option B — Run with Docker Compose (CPU-Only Laptop or NVIDIA GPU Server)
```bash
# CPU-only laptop / server using lightweight Dockerfile.cpu (~1 GB image)
docker compose up --build api    # FastAPI on http://localhost:8000/docs
docker compose up --build ui     # Gradio Studio on http://localhost:7860

# Auto-pull ~76 MB pretrained weights from Hugging Face Hub (default: Tomdeptry/latent-flow-dit-celebahq)
docker compose up --build api

# NVIDIA GPU server (uses CUDA Dockerfile)
docker compose --profile gpu up --build api-gpu
```

---

## Engineering Insights, Failure Cases & Next Steps

1. **Why 2nd-Order Heun Wins at 5 NFE (`44.34` vs. Euler `50.05` & RK4 `47.01`):** Under a strict 5-NFE budget, `RK4` can execute only one 4th-order step ($\Delta t = 0.8$) plus one Euler remainder step ($\Delta t = 0.2$), incurring coarse discretization error across curved velocity fields. `Heun` executes two predictor-corrector steps plus one Euler step, delivering the best accuracy-per-FLOP at ultra-low NFE, while `RK4` edges ahead at `NFE = 10` (`42.52`).
2. **CFG Saturation vs. Optimal Sweet Spot:** As demonstrated in the CFG ablation above, `w = 2.0–2.5` yields natural skin texture and balanced lighting. Pushing `w >= 4.5` amplifies high-frequency chroma contrast and introduces dark artifacts around thin structures such as eyeglasses and teeth.
3. **Capacity Ceiling of From-Scratch 42.1M `DiT-S/2`:** Fine symmetric structures (eyeglass frames, dental alignment) remain challenging for a 42.1M-parameter model trained from random initialization on 29.4k images without augmentation. Scaling to `configs/dit_base_cfm.yaml` (`DiT-B/2`, 166.8M params) and adding horizontal-flip latent augmentation (`2×` effective dataset diversity) are direct next steps to push FID below 20 and eliminate post-20k overfitting.

---

## References

- Lipman et al. (2023), *Flow Matching for Generative Modeling* (ICLR 2023)
- Tong et al. (2023), *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport*
- Peebles & Xie (2023), *Scalable Diffusion Models with Transformers (DiT)* (ICCV 2023)
- Esser et al. (2024), *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (Stable Diffusion 3)* (ICML 2024)
- Chen et al. (2024), *PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis* (ICLR 2024)
