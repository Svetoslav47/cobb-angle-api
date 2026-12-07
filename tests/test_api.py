"""API behaviour with a fake pipeline (no models, no image files)."""
from __future__ import annotations

import io
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.app as appmod
from api.app import create_app


class FakePipeline:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = []

    def measure(self, image, tta=True):
        if self.fail:
            raise RuntimeError("internal detail /models/x.onnx")
        self.calls.append({"shape": image.shape, "tta": tta})
        return {"h": image.shape[0], "w": image.shape[1]}

    def to_json(self, result):
        up = {"angle_deg": np.float32(23.4), "upper_end_vertebra": "T5", "lower_end_vertebra": "T11",
              "apex_vertebra": "T8", "convex_side": "right", "region": "thoracic",
              "upper_line": [[100.0, 120.0], [200.0, 110.0]], "lower_line": [[100.0, 300.0], [200.0, 310.0]]}
        return {"upper_curve": up, "lower_curve": None, "all_curves": [up],
                "confidence": {"score": 0.93, "flagged": False, "reasons": []},
                "image": {"width": result["w"], "height": result["h"]}}


def _png(h: int = 600, w: int = 300) -> bytes:
    img = (np.linspace(0, 255, h)[:, None] * np.ones((1, w))).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def pipeline():
    return FakePipeline()


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(pipeline=pipeline, overlay_fn=lambda img, res: img)) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["model_loaded"] is True
    assert set(j) == {"status", "model_loaded", "models", "crop_enabled"}
    assert r.headers["cache-control"] == "no-store"


def test_measure_ok(client, pipeline):
    r = client.post("/api/measure", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["upper_curve"]["angle_deg"] == pytest.approx(23.4, abs=0.01)
    assert j["lower_curve"] is None
    assert j["image"] == {"width": 300, "height": 600}
    assert j["request_id"] == r.headers["x-request-id"]
    assert j["display_jpeg_base64"] and j["overlay_png_base64"]
    assert pipeline.calls[-1]["tta"] is True


def test_tta_query_parameter(client, pipeline):
    assert client.post("/api/measure?tta=false", files={"file": ("x.png", _png(), "image/png")}).status_code == 200
    assert pipeline.calls[-1]["tta"] is False


def test_missing_field_is_422(client):
    r = client.post("/api/measure", files={"other": ("x.png", _png(), "image/png")})
    assert r.status_code == 422 and "file" in r.json()["detail"]


def test_not_multipart_is_415(client):
    r = client.post("/api/measure", content=b"abc", headers={"content-type": "application/octet-stream"})
    assert r.status_code == 415


def test_not_an_image_is_415(client):
    r = client.post("/api/measure", files={"file": ("x.png", b"not an image at all" * 50, "image/png")})
    assert r.status_code == 415


def test_too_small_image_is_422(client):
    r = client.post("/api/measure", files={"file": ("x.png", _png(30, 30), "image/png")})
    assert r.status_code == 422


def test_too_large_upload_is_413(monkeypatch, client):
    monkeypatch.setattr(appmod, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/api/measure", files={"file": ("x.png", b"\0" * 200_000, "image/png")})
    assert r.status_code == 413


def test_pipeline_error_is_500_without_details():
    with TestClient(create_app(pipeline=FakePipeline(fail=True), overlay_fn=None)) as c:
        r = c.post("/api/measure", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 500
    assert "x.onnx" not in r.text


def test_filename_is_not_logged(client, caplog):
    with caplog.at_level(logging.INFO, logger="spinecobb.api"):
        r = client.post("/api/measure", files={"file": ("SURNAME_Firstname_1970.png", _png(), "image/png")})
    assert r.status_code == 200
    assert "SURNAME" not in caplog.text


def test_ui_on_by_default(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


def test_ui_switch_off(monkeypatch):
    monkeypatch.setenv("SPINECOBB_UI", "0")
    with TestClient(create_app(pipeline=FakePipeline(), overlay_fn=None)) as c:
        assert c.get("/").status_code == 404
        assert c.get("/static/index.html").status_code == 404
        assert c.get("/api/health").status_code == 200
