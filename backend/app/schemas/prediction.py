"""Pydantic response schemas for image classification predictions."""

from pydantic import BaseModel, Field


class TopPredictionItem(BaseModel):
    """Single class prediction entry in the top-k list."""

    class_name: str = Field(..., description="Predicted e-waste class label.")
    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Softmax probability score (model score, not a calibrated guarantee).",
    )


class PredictionResponse(BaseModel):
    """Structured response returned by POST /api/predict."""

    success: bool = Field(..., description="Whether classification succeeded.")
    predicted_class: str = Field(..., description="Top-1 predicted e-waste class.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Top-1 softmax probability score.",
    )
    top_predictions: list[TopPredictionItem] = Field(
        ...,
        description="Top-3 predicted classes ordered by descending probability.",
    )
    model_name: str = Field(..., description="Name of the loaded classification model.")
    message: str = Field(..., description="Human-readable status message.")


class PredictionErrorResponse(BaseModel):
    """Error response schema for prediction failures."""

    detail: str = Field(..., description="Error description.")
