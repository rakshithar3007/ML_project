"""Automated tests for Phase 6 recycling knowledge base, service, and API routes."""

import json
from pathlib import Path

from fastapi import status
from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.services.recycling_service import DEFAULT_KNOWLEDGE_PATH, RecyclingService

BACKEND_DIR = Path(__file__).resolve().parents[1]
CLASS_MAPPING_PATH = BACKEND_DIR / "models" / "mobilenet_v3" / "class_mapping.json"


def test_knowledge_base_matches_actual_class_mapping() -> None:
    """Every actual class has a knowledge-base entry and every entry maps to a valid class."""
    mapping = json.loads(CLASS_MAPPING_PATH.read_text(encoding="utf-8"))
    actual_classes = set(mapping["class_to_idx"].keys())
    kb = json.loads(DEFAULT_KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    kb_classes = set(kb.keys())

    assert actual_classes == kb_classes
    assert len(actual_classes) == mapping["num_classes"]

    service = RecyclingService(
        class_mapping_path=CLASS_MAPPING_PATH,
        knowledge_path=DEFAULT_KNOWLEDGE_PATH,
    )
    service.load()
    assert service.is_loaded

    for cls_name in actual_classes:
        info = service.get_category_info(cls_name)
        assert info.class_name == cls_name
        assert len(info.safe_handling_instructions) > 0
        assert len(info.items_or_actions_to_avoid) > 0
        assert len(info.environmental_concerns) > 0
        assert len(info.recommended_recycling_method) > 0
        assert len(info.source_references) > 0


def test_missing_or_malformed_knowledge_base_handling(tmp_path: Path) -> None:
    """Verify RecyclingService raises clear errors for missing or malformed files."""
    # Missing knowledge base
    svc_missing = RecyclingService(
        class_mapping_path=CLASS_MAPPING_PATH,
        knowledge_path=tmp_path / "does_not_exist.json",
    )
    with pytest.raises(FileNotFoundError):
        svc_missing.load()

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{invalid-json", encoding="utf-8")
    svc_malformed = RecyclingService(
        class_mapping_path=CLASS_MAPPING_PATH,
        knowledge_path=bad_json,
    )
    with pytest.raises(ValueError, match="Malformed JSON"):
        svc_malformed.load()

    # Incomplete coverage
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text('{"Battery_Waste": {}}', encoding="utf-8")
    svc_incomplete = RecyclingService(
        class_mapping_path=CLASS_MAPPING_PATH,
        knowledge_path=incomplete,
    )
    with pytest.raises(ValueError, match="missing entries"):
        svc_incomplete.load()


def test_recycling_api_endpoints_and_existing_routes() -> None:
    """Verify all Phase 6 recycling endpoints alongside existing health & predict routes."""
    with TestClient(app) as client:
        # Existing health endpoint still works
        health = client.get("/api/health")
        assert health.status_code == status.HTTP_200_OK

        # List all available categories
        list_resp = client.get("/api/recycling-info")
        assert list_resp.status_code == status.HTTP_200_OK
        list_data = list_resp.json()
        assert list_data["total_categories"] == 12
        assert len(list_data["categories"]) == 12

        # Valid category lookup
        info_resp = client.get("/api/recycling-info/Battery_Waste")
        assert info_resp.status_code == status.HTTP_200_OK
        info_data = info_resp.json()
        assert info_data["class_name"] == "Battery_Waste"
        assert len(info_data["safe_handling_instructions"]) > 0
        assert len(info_data["source_references"]) > 0

        # Unknown category -> 404
        not_found = client.get("/api/recycling-info/Unknown_Gadget")
        assert not_found.status_code == status.HTTP_404_NOT_FOUND

        # Recommendation endpoint -> 200
        rec_resp = client.post(
            "/api/recommendations",
            json={"predicted_class": "PCB"},
        )
        assert rec_resp.status_code == status.HTTP_200_OK
        rec_data = rec_resp.json()
        assert rec_data["success"] is True
        assert rec_data["predicted_class"] == "PCB"
        assert rec_data["category_info"]["class_name"] == "PCB"

        # Unknown predicted_class -> 404
        rec_404 = client.post(
            "/api/recommendations",
            json={"predicted_class": "NonExistentClass"},
        )
        assert rec_404.status_code == status.HTTP_404_NOT_FOUND
