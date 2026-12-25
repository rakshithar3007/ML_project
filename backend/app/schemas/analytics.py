"""Pydantic schemas for operational analytics endpoints."""

from pydantic import BaseModel, Field


class AnalyticsSummaryResponse(BaseModel):
    """Overall operational statistics computed from recorded predictions."""

    total_predictions: int = Field(..., description="Total successful predictions recorded.")
    unique_predicted_categories: int = Field(..., description="Number of distinct predicted categories.")
    most_frequent_category: str | None = Field(default=None, description="Most frequently predicted category.")
    average_confidence: float = Field(..., description="Average recorded softmax score (operational metric, not accuracy).")
    average_inference_time_ms: float = Field(..., description="Average inference duration in ms.")
    predictions_today: int = Field(..., description="Successful predictions recorded today (UTC).")
    note: str = Field(
        default="Operational analytics only; prediction confidence and frequency do not measure model accuracy.",
        description="Scope clarification.",
    )


class CategoryDistributionItem(BaseModel):
    """Prediction count and percentage share for one category."""

    class_name: str
    count: int
    percentage: float


class CategoryDistributionResponse(BaseModel):
    """Category-wise prediction distribution."""

    total_predictions: int
    highest_frequency_category: str | None = None
    lowest_frequency_non_zero_category: str | None = None
    categories: list[CategoryDistributionItem]


class TrendPoint(BaseModel):
    """Single day or week prediction count."""

    period: str = Field(..., description="ISO date (YYYY-MM-DD) or ISO week (YYYY-Www).")
    count: int = Field(..., description="Number of predictions in this period.")


class AnalyticsTrendsResponse(BaseModel):
    """Daily and weekly prediction count trends."""

    start_date: str | None = None
    end_date: str | None = None
    daily_trends: list[TrendPoint]
    weekly_trends: list[TrendPoint]


class CategoryConfidenceItem(BaseModel):
    """Average recorded confidence for a predicted category."""

    class_name: str
    count: int
    average_confidence: float


class ModelOperationalItem(BaseModel):
    """Operational usage and latency statistics per model."""

    model_name: str
    usage_count: int
    average_inference_time_ms: float
    average_confidence: float


class ModelPerformanceResponse(BaseModel):
    """Operational model metrics (usage, latency, and confidence—not accuracy)."""

    models: list[ModelOperationalItem]
    confidence_by_category: list[CategoryConfidenceItem]
    note: str = Field(
        default="Operational metrics only. Precision, recall, F1, and accuracy require ground-truth labels and are reported in Phase 4 evaluation.",
        description="Scope clarification.",
    )
