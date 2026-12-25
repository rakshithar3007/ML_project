"""Pydantic schemas for prediction history endpoints."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionHistoryItem(BaseModel):
    """Single prediction history record."""

    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., description="Unique prediction record ID.")
    predicted_class: str = Field(..., description="Predicted e-waste category.")
    confidence: float = Field(..., description="Model softmax score (0.0 to 1.0).")
    top_predictions: list[dict[str, Any]] = Field(..., description="Top-3 predicted classes and scores.")
    model_name: str = Field(..., description="Model display name.")
    model_version: str = Field(..., description="Model checkpoint/version identifier.")
    inference_time_ms: float = Field(..., description="Inference duration in milliseconds.")
    created_at: datetime = Field(..., description="UTC creation timestamp.")
    status: str = Field(..., description="Prediction status.")

    @field_validator("created_at", mode="before")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        """Attach UTC timezone if SQLite returned a naive datetime."""
        if isinstance(value, datetime) and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


class PaginatedHistoryResponse(BaseModel):
    """Paginated list of prediction history records."""

    total_count: int = Field(..., description="Total matching records.")
    page: int = Field(..., description="Current 1-indexed page.")
    page_size: int = Field(..., description="Maximum records per page.")
    total_pages: int = Field(..., description="Total number of pages.")
    items: list[PredictionHistoryItem] = Field(..., description="Prediction records for this page.")


class DeleteHistoryResponse(BaseModel):
    """Confirmation response after deleting a history record."""

    success: bool = Field(..., description="Whether deletion succeeded.")
    deleted_id: int = Field(..., description="ID of the deleted record.")
    message: str = Field(..., description="Human-readable confirmation message.")
