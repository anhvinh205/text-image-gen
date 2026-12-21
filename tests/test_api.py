"""API contract tests for FastAPI inference endpoints (runs offline on CPU in CI)."""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image


fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

import app.api as api_module


def test_health_and_generate_endpoints_mock_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_module.engine, "mock_mode", True)
    client = TestClient(api_module.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["mock_mode"] is True

    payload = {
        "prompt": "a portrait of a smiling man with dark hair",
        "solver": "heun",
        "nfe": 8,
        "cfg_scale": 2.5,
        "seed": 123,
    }
    r_gen = client.post("/generate", json=payload)
    assert r_gen.status_code == 200
    data = r_gen.json()
    assert data["actual_nfe"] == 8
    assert data["solver"] == "heun"
    raw_bytes = base64.b64decode(data["image_base64"])
    img = Image.open(io.BytesIO(raw_bytes))
    assert img.size == (256, 256)

    r_png = client.post("/generate/image", json=payload)
    assert r_png.status_code == 200
    assert r_png.headers["content-type"] == "image/png"
    assert r_png.headers["x-actual-nfe"] == "8"
    img2 = Image.open(io.BytesIO(r_png.content))
    assert img2.size == (256, 256)
