"""Recycling information and recommendation API routes."""

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.recycling import (
    RecommendationRequest,
    RecommendationResponse,
    RecyclingCategoriesListResponse,
    RecyclingInfoResponse,
)
from app.services.recycling_service import RecyclingService

router = APIRouter(tags=["Recycling Guidance"])


def _get_service(request: Request) -> RecyclingService:
    """Retrieve initialized RecyclingService from app state."""
    service = getattr(request.app.state, "recycling_service", None)
    if service is None or not service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recycling recommendation service is not initialized.",
        )
    return service


@router.get(
    "/recycling-info",
    response_model=RecyclingCategoriesListResponse,
    status_code=status.HTTP_200_OK,
    summary="List available e-waste recycling categories",
    description="Returns all supported classification categories and a short description of each.",
)
def list_recycling_categories(request: Request) -> RecyclingCategoriesListResponse:
    """Return all supported categories from the recycling knowledge base."""
    service = _get_service(request)
    categories = service.list_categories()
    return RecyclingCategoriesListResponse(
        total_categories=len(categories),
        categories=categories,
    )


@router.get(
    "/recycling-info/{class_name}",
    response_model=RecyclingInfoResponse,
    status_code=status.HTTP_200_OK,
    summary="Get detailed recycling information for a category",
    description="Returns recycling methods, potentially recoverable materials, safety precautions, and sources for the requested class.",
)
def get_recycling_info_by_class(
    class_name: str,
    request: Request,
) -> RecyclingInfoResponse:
    """Return detailed recycling guidance for a specific classification category."""
    service = _get_service(request)
    try:
        return service.get_category_info(class_name)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Category '{class_name}' is not supported.",
        ) from exc


@router.post(
    "/recommendations",
    response_model=RecommendationResponse,
    status_code=status.HTTP_200_OK,
    summary="Get recycling recommendations for a predicted class",
    description="Accepts a predicted class from POST /api/predict and returns structured recycling, safety, and disposal guidance.",
)
def get_recycling_recommendations(
    payload: RecommendationRequest,
    request: Request,
) -> RecommendationResponse:
    """Return structured recycling recommendations for a predicted classification label."""
    service = _get_service(request)
    try:
        info = service.get_category_info(payload.predicted_class)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Predicted class '{payload.predicted_class}' is not supported.",
        ) from exc

    return RecommendationResponse(
        success=True,
        predicted_class=info.class_name,
        category_info=info,
        message="Recycling recommendations retrieved successfully.",
    )
