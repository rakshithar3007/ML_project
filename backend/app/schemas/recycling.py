"""Pydantic schemas for recycling information and recommendation endpoints."""

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """Reference to an official or recognized recycling guideline."""

    title: str = Field(..., description="Source organization and document title.")
    url: str = Field(..., description="Reference URL.")


class RecyclingCategorySummary(BaseModel):
    """Short summary of an available recycling category."""

    class_name: str = Field(..., description="Dataset class identifier.")
    display_name: str = Field(..., description="Human-readable category name.")
    category_description: str = Field(..., description="Brief category description.")


class RecyclingCategoriesListResponse(BaseModel):
    """Response schema for GET /api/recycling-info."""

    total_categories: int = Field(..., description="Total number of supported categories.")
    categories: list[RecyclingCategorySummary] = Field(
        ..., description="List of available e-waste and waste categories."
    )


class RecyclingInfoResponse(BaseModel):
    """Detailed category-specific recycling, recovery, and safety guidance."""

    class_name: str
    display_name: str
    category_description: str
    common_examples: list[str]
    potentially_recoverable_materials: list[str]
    reusable_components: list[str]
    recommended_recycling_method: list[str]
    safe_handling_instructions: list[str]
    environmental_concerns: list[str]
    items_or_actions_to_avoid: list[str]
    disposal_guidance: str
    source_references: list[SourceReference]
    disclaimer: str = Field(
        default=(
            "This information is general educational guidance and not a substitute for "
            "professional recycling assessment or local municipal regulations."
        ),
        description="Informational scope disclaimer.",
    )


class RecommendationRequest(BaseModel):
    """Request payload for POST /api/recommendations."""

    predicted_class: str = Field(
        ...,
        min_length=1,
        description="Predicted class name returned by the classification model.",
    )


class RecommendationResponse(BaseModel):
    """Response schema for POST /api/recommendations."""

    success: bool = Field(..., description="Whether recommendations were retrieved.")
    predicted_class: str = Field(..., description="Validated class name.")
    category_info: RecyclingInfoResponse = Field(
        ..., description="Structured recycling and safety recommendations."
    )
    message: str = Field(..., description="Human-readable status message.")
