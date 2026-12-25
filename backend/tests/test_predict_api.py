"""Automated unit and integration tests for POST /api/predict."""

import io
from pathlib import Path
from typing import Any

from fastapi import status
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings, get_settings
from app.main import app, create_application
from app.services.model_service import BACKEND_DIR


class MockModelService:
    """Lightweight mock of ModelService for fast isolated API unit tests."""

    def __init__(self, loaded: bool = True) -> None:
        self._loaded = loaded

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        assert image.mode == "RGB"
        preds = [
            {"class_name": "PCB", "probability": 0.72},
            {"class_name": "Keyboard", "probability": 0.18},
            {"class_name": "Mobile", "probability": 0.10},
        ][:top_k]
        return {
            "predicted_class": preds[0]["class_name"],
            "confidence": preds[0]["probability"],
            "top_predictions": preds,
            "model_name": "MobileNetV3-Large",
        }


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (64, 64)) -> bytes:
    """Create valid in-memory image bytes."""
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 160, 200)).save(buf, format=fmt)
    return buf.getvalue()


def test_predict_unit_valid_jpeg_and_png() -> None:
    """[Unit/Mock] Verify POST /api/predict succeeds for valid JPEG and PNG uploads."""
    test_app = create_application()
    test_app.state.model_service = MockModelService(loaded=True)
    client = TestClient(test_app)

    for fmt, mime, ext in (("JPEG", "image/jpeg", "jpg"), ("PNG", "image/png", "png")):
        img_bytes = _make_image_bytes(fmt=fmt)
        response = client.post(
            "/api/predict",
            files={"file": (f"sample.{ext}", img_bytes, mime)},
        )
        assert response.status_code == status.HTTP_200_OK
        payload = response.json()
        assert payload["success"] is True
        assert payload["predicted_class"] == "PCB"
        assert payload["confidence"] == 0.72
        assert len(payload["top_predictions"]) == 3
        assert payload["model_name"] == "MobileNetV3-Large"


def test_predict_unit_error_cases() -> None:
    """[Unit/Mock] Verify empty, corrupt, unsupported, oversized, and uninitialized errors."""
    test_app = create_application()
    client = TestClient(test_app)

    # 1. Model service not initialized -> 503
    test_app.state.model_service = None
    resp_503 = client.post(
        "/api/predict",
        files={"file": ("test.jpg", _make_image_bytes("JPEG"), "image/jpeg")},
    )
    assert resp_503.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

    test_app.state.model_service = MockModelService(loaded=True)

    # 2. Empty upload -> 400
    resp_empty = client.post(
        "/api/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert resp_empty.status_code == status.HTTP_400_BAD_REQUEST

    # 3. Invalid image bytes disguised as .jpg -> 400
    resp_corrupt = client.post(
        "/api/predict",
        files={"file": ("fake.jpg", b"not-an-image", "image/jpeg")},
    )
    assert resp_corrupt.status_code == status.HTTP_400_BAD_REQUEST

    # 4. Unsupported image format (BMP) -> 415
    bmp_bytes = _make_image_bytes(fmt="BMP")
    resp_bmp = client.post(
        "/api/predict",
        files={"file": ("sample.jpg", bmp_bytes, "image/jpeg")},
    )
    assert resp_bmp.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE

    # 5. Oversized upload -> 413
    test_app.dependency_overrides[get_settings] = lambda: Settings(MAX_UPLOAD_SIZE_MB=1)
    oversized = b"x" * (1024 * 1024 + 10)
    resp_large = client.post(
        "/api/predict",
        files={"file": ("big.jpg", oversized, "image/jpeg")},
    )
    assert resp_large.status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    test_app.dependency_overrides.clear()


def test_predict_integration_real_checkpoint() -> None:
    """[Integration/Real Model] Verify lifespan loads the trained checkpoint and predicts."""
    ckpt_path = BACKEND_DIR / "models" / "mobilenet_v3" / "best_model.pth"
    if not ckpt_path.is_file():
        pytest.skip(f"Trained checkpoint not available at {ckpt_path}")

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == status.HTTP_200_OK

        img_bytes = _make_image_bytes(fmt="JPEG", size=(224, 224))
        response = client.post(
            "/api/predict",
            files={"file": ("ewaste_test.jpg", img_bytes, "image/jpeg")},
        )
        assert response.status_code == status.HTTP_200_OK
        payload = response.json()
        assert payload["success"] is True
        assert payload["model_name"] == "MobileNetV3-Large"
        assert len(payload["top_predictions"]) == 3
        assert 0.0 <= payload["confidence"] <= 1.0
        assert payload["predicted_class"] == payload["top_predictions"][0]["class_name"]
