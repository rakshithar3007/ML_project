"""Rule-based recycling information and recommendation service."""

import json
from pathlib import Path
from typing import Any

from app.schemas.recycling import (
    RecyclingCategorySummary,
    RecyclingInfoResponse,
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_KNOWLEDGE_PATH = BACKEND_DIR / "app" / "data" / "recycling_knowledge.json"


class RecyclingService:
    """Loads and serves validated category-specific recycling guidance."""

    def __init__(
        self,
        class_mapping_path: Path | str,
        knowledge_path: Path | str = DEFAULT_KNOWLEDGE_PATH,
    ) -> None:
        self.class_mapping_path = self._resolve_path(class_mapping_path)
        self.knowledge_path = self._resolve_path(knowledge_path)
        self.valid_classes: list[str] = []
        self._lookup_map: dict[str, str] = {}
        self._knowledge: dict[str, RecyclingInfoResponse] = {}

    @staticmethod
    def _resolve_path(raw_path: Path | str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            return (BACKEND_DIR / path).resolve()
        return path.resolve()

    @property
    def is_loaded(self) -> bool:
        """Return True when class mapping and knowledge base are loaded."""
        return bool(self._knowledge) and bool(self.valid_classes)

    def load(self) -> None:
        """Load class_mapping.json and recycling_knowledge.json and validate coverage."""
        if not self.class_mapping_path.is_file():
            raise FileNotFoundError(
                f"Class mapping file not found: '{self.class_mapping_path}'."
            )
        if not self.knowledge_path.is_file():
            raise FileNotFoundError(
                f"Recycling knowledge base not found: '{self.knowledge_path}'."
            )

        try:
            mapping_data = json.loads(self.class_mapping_path.read_text(encoding="utf-8"))
            raw_knowledge: dict[str, Any] = json.loads(
                self.knowledge_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in recycling data: {exc}") from exc

        class_to_idx = mapping_data.get("class_to_idx")
        if not isinstance(class_to_idx, dict) or not class_to_idx:
            raise ValueError("Invalid class_mapping.json: missing 'class_to_idx'.")
        if not isinstance(raw_knowledge, dict):
            raise ValueError("recycling_knowledge.json must be a JSON object.")

        valid_classes = list(class_to_idx.keys())
        missing = [cls for cls in valid_classes if cls not in raw_knowledge]
        if missing:
            raise ValueError(
                f"Recycling knowledge base is missing entries for classes: {missing}"
            )

        parsed: dict[str, RecyclingInfoResponse] = {}
        for cls_name in valid_classes:
            entry = raw_knowledge[cls_name]
            parsed[cls_name] = RecyclingInfoResponse(**entry)

        self.valid_classes = valid_classes
        self._lookup_map = {cls.lower(): cls for cls in valid_classes}
        self._knowledge = parsed

    def resolve_class_name(self, class_name: str) -> str:
        """Validate and normalize a class name against the loaded class mapping."""
        if not self.is_loaded:
            raise RuntimeError("RecyclingService is not initialized.")
        canonical = self._lookup_map.get(class_name.strip().lower())
        if canonical is None:
            raise KeyError(f"Unsupported or unknown category: '{class_name}'.")
        return canonical

    def list_categories(self) -> list[RecyclingCategorySummary]:
        """Return short summaries for all supported recycling categories."""
        if not self.is_loaded:
            raise RuntimeError("RecyclingService is not initialized.")
        return [
            RecyclingCategorySummary(
                class_name=item.class_name,
                display_name=item.display_name,
                category_description=item.category_description,
            )
            for item in self._knowledge.values()
        ]

    def get_category_info(self, class_name: str) -> RecyclingInfoResponse:
        """Return detailed recycling, material recovery, and safety info for a class."""
        canonical = self.resolve_class_name(class_name)
        return self._knowledge[canonical]

    def get_safety_precautions(self, class_name: str) -> list[str]:
        """Return category-specific safe handling instructions."""
        return self.get_category_info(class_name).safe_handling_instructions

    def get_recoverable_materials(self, class_name: str) -> list[str]:
        """Return potentially recoverable materials for a class."""
        return self.get_category_info(class_name).potentially_recoverable_materials

    def get_reusable_components(self, class_name: str) -> list[str]:
        """Return reusable component guidance for a class."""
        return self.get_category_info(class_name).reusable_components

    def get_source_references(self, class_name: str) -> list[dict[str, str]]:
        """Return source references for a class."""
        info = self.get_category_info(class_name)
        return [ref.model_dump() for ref in info.source_references]
