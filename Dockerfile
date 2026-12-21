# CUDA GPU Image for High-Throughput FastAPI / Gradio Serving
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/.hf_cache

WORKDIR /workspace

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY scripts ./scripts
COPY app ./app
COPY configs ./configs

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[app]"

EXPOSE 8000 7860

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
