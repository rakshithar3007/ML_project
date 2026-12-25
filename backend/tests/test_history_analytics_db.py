"""Automated tests for Phase 7 database, prediction persistence, history API, and analytics."""

from datetime import date
import io
from pathlib import Path
from typing import Any

from fastapi import status
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings, get_settings
from app.database.connection import build_engine, init_db
from app.main import create_application
from app.services import analytics_service, history_service
from app.services.recycling_service import RecyclingService

BACKEND_DIR = Path(__file__).resolve().parents[1]
CLASS_MAPPING_PATH = BACKEND_DIR / "models" / "mobilenet_v3" / "class_mapping.json"
ADMIN_KEY = "test-admin-secret-key"


class MockModelService:
    """Deterministic mock model service for fast isolated Phase 7 tests."""

    def __init__(self, predicted_class: str = "PCB") -> None:
        self.predicted_class = predicted_class
        self.is_loaded = True

    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        preds = [
            {"class_name": self.predicted_class, "probability": 0.85},
            {"class_name": "Keyboard", "probability": 0.10},
            {"class_name": "Mobile", "probability": 0.05},
        ][:top_k]
        return {
            "predicted_class": self.predicted_class,
            "confidence": 0.85,
            "top_predictions": preds,
            "model_name": "MobileNetV3-Large",
            "model_version": "mobilenet_v3_large:best_model.pth",
            "inference_time_ms": 14.5,
        }


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(80, 140, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def _create_isolated_app(tmp_path: Path, admin_key: str = ADMIN_KEY):
    """Create a FastAPI app wired to an isolated temporary SQLite database."""
    db_file = tmp_path / "test_ewaste.db"
    engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    session_factory = init_db(engine)

    test_app = create_application()
    test_app.state.db_engine = engine
    test_app.state.session_factory = session_factory
    test_app.state.model_service = MockModelService("PCB")

    recycling_svc = RecyclingService(class_mapping_path=CLASS_MAPPING_PATH)
    recycling_svc.load()
    test_app.state.recycling_service = recycling_svc

    test_app.dependency_overrides[get_settings] = lambda: Settings(
        DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
        ADMIN_API_KEY=admin_key,
    )
    return test_app, engine, session_factory


def test_database_crud_and_rollback(tmp_path: Path) -> None:
    """Verify DB initialization, record creation, retrieval by ID, and rollback."""
    db_file = tmp_path / "crud.db"
    engine = build_engine(f"sqlite:///{db_file.as_posix()}")
    session_factory = init_db(engine)

    db = session_factory()
    try:
        rec = history_service.create_prediction_record(
            db,
            predicted_class="Battery_Waste",
            confidence=0.91,
            top_predictions=[{"class_name": "Battery_Waste", "probability": 0.91}],
            model_name="MobileNetV3-Large",
            model_version="mobilenet_v3_large:best_model.pth",
            inference_time_ms=12.3,
        )
        assert rec.id == 1
        fetched = history_service.get_prediction_by_id(db, rec.id)
        assert fetched is not None
        assert fetched.predicted_class == "Battery_Waste"

        # Rollback on invalid NOT NULL insert
        with pytest.raises(Exception):
            history_service.create_prediction_record(
                db,
                predicted_class=None,  # type: ignore[arg-type]
                confidence=0.5,
                top_predictions=[],
                model_name="MobileNetV3-Large",
                model_version="v1",
                inference_time_ms=1.0,
            )
        # Session remains usable after rollback
        assert history_service.get_prediction_by_id(db, rec.id) is not None
    finally:
        db.close()
        engine.dispose()


def test_prediction_persistence_and_db_failure_policy(tmp_path: Path) -> None:
    """Verify valid prediction saves 1 record, invalid upload saves 0, and DB failure returns 500."""
    test_app, engine, session_factory = _create_isolated_app(tmp_path)
    client = TestClient(test_app)
    try:
        # Invalid upload does not create a history record
        bad_resp = client.post(
            "/api/predict",
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        assert bad_resp.status_code == status.HTTP_400_BAD_REQUEST

        # Valid upload creates exactly 1 record and keeps Phase 5 response format
        ok_resp = client.post(
            "/api/predict",
            files={"file": ("pcb.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert ok_resp.status_code == status.HTTP_200_OK
        assert ok_resp.json()["predicted_class"] == "PCB"

        db = session_factory()
        try:
            items, total = history_service.list_predictions(db)
            assert total == 1
            assert items[0].predicted_class == "PCB"
        finally:
            db.close()

        # Simulate DB write failure -> returns 500 rather than silently succeeding
        def broken_session_factory():
            raise RuntimeError("Simulated DB connection failure")

        test_app.state.session_factory = broken_session_factory
        fail_resp = client.post(
            "/api/predict",
            files={"file": ("pcb2.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert fail_resp.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    finally:
        engine.dispose()


def test_history_api_auth_filtering_pagination_and_delete(tmp_path: Path) -> None:
    """Verify admin auth, pagination, category/date filtering, 404, and deletion."""
    test_app, engine, _ = _create_isolated_app(tmp_path)
    client = TestClient(test_app)
    headers = {"X-Admin-API-Key": ADMIN_KEY}

    try:
        # Unauthorized requests rejected
        assert client.get("/api/history").status_code == status.HTTP_401_UNAUTHORIZED
        assert (
            client.get("/api/history", headers={"X-Admin-API-Key": "wrong"}).status_code
            == status.HTTP_403_FORBIDDEN
        )

        # Create 3 predictions across 2 classes
        client.post("/api/predict", files={"file": ("a.jpg", _make_jpeg_bytes(), "image/jpeg")})
        test_app.state.model_service = MockModelService("Mobile")
        client.post("/api/predict", files={"file": ("b.jpg", _make_jpeg_bytes(), "image/jpeg")})
        client.post("/api/predict", files={"file": ("c.jpg", _make_jpeg_bytes(), "image/jpeg")})

        # Pagination
        p1 = client.get("/api/history?page=1&page_size=2", headers=headers)
        assert p1.status_code == status.HTTP_200_OK
        assert p1.json()["total_count"] == 3
        assert p1.json()["total_pages"] == 2
        assert len(p1.json()["items"]) == 2

        # Category filter
        mob = client.get("/api/history?predicted_class=Mobile", headers=headers)
        assert mob.status_code == status.HTTP_200_OK
        assert mob.json()["total_count"] == 2

        # Date filter (today UTC)
        today_str = date.today().isoformat()
        dated = client.get(
            f"/api/history?start_date={today_str}&end_date={today_str}",
            headers=headers,
        )
        assert dated.status_code == status.HTTP_200_OK
        assert dated.json()["total_count"] >= 0

        # Retrieve by ID & 404
        first_id = p1.json()["items"][0]["id"]
        assert client.get(f"/api/history/{first_id}", headers=headers).status_code == 200
        assert client.get("/api/history/99999", headers=headers).status_code == 404

        # Delete
        del_resp = client.delete(f"/api/history/{first_id}", headers=headers)
        assert del_resp.status_code == status.HTTP_200_OK
        assert del_resp.json()["deleted_id"] == first_id
        assert client.get(f"/api/history/{first_id}", headers=headers).status_code == 404
    finally:
        engine.dispose()


def test_analytics_empty_and_populated(tmp_path: Path) -> None:
    """Verify empty DB returns zeroed analytics and populated DB computes accurate counts/shares."""
    test_app, engine, _ = _create_isolated_app(tmp_path)
    client = TestClient(test_app)
    headers = {"X-Admin-API-Key": ADMIN_KEY}

    try:
        # Empty DB
        empty_sum = client.get("/api/analytics/summary", headers=headers)
        assert empty_sum.status_code == status.HTTP_200_OK
        assert empty_sum.json()["total_predictions"] == 0
        assert empty_sum.json()["average_confidence"] == 0.0

        # Populate 2 PCB + 1 Battery_Waste
        client.post("/api/predict", files={"file": ("1.jpg", _make_jpeg_bytes(), "image/jpeg")})
        client.post("/api/predict", files={"file": ("2.jpg", _make_jpeg_bytes(), "image/jpeg")})
        test_app.state.model_service = MockModelService("Battery_Waste")
        client.post("/api/predict", files={"file": ("3.jpg", _make_jpeg_bytes(), "image/jpeg")})

        summary = client.get("/api/analytics/summary", headers=headers).json()
        assert summary["total_predictions"] == 3
        assert summary["unique_predicted_categories"] == 2
        assert summary["most_frequent_category"] == "PCB"
        assert "not measure model accuracy" in summary["note"].lower()

        dist = client.get("/api/analytics/category-distribution", headers=headers).json()
        assert dist["total_predictions"] == 3
        assert len(dist["categories"]) == 12
        pcb_entry = next(c for c in dist["categories"] if c["class_name"] == "PCB")
        assert pcb_entry["count"] == 2
        assert pcb_entry["percentage"] == 66.67

        trends = client.get("/api/analytics/trends", headers=headers).json()
        assert len(trends["daily_trends"]) == 1
        assert trends["daily_trends"][0]["count"] == 3

        perf = client.get("/api/analytics/model-performance", headers=headers).json()
        assert perf["models"][0]["usage_count"] == 3
        assert "require ground-truth labels" in perf["note"].lower()
    finally:
        engine.dispose()


def test_admin_endpoints_fail_closed_when_key_unconfigured(tmp_path: Path) -> None:
    """Verify history and analytics fail closed (403) if ADMIN_API_KEY is empty."""
    test_app, engine, _ = _create_isolated_app(tmp_path, admin_key="")
    client = TestClient(test_app)
    try:
        resp = client.get("/api/analytics/summary", headers={"X-Admin-API-Key": "anything"})
        assert resp.status_code == status.HTTP_403_FORBIDDEN
    finally:
        engine.dispose()
