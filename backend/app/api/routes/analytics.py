"""Admin-protected operational analytics API routes."""

from datetime import date

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from app.core.security import require_admin_api_key
from app.database.connection import get_db_session
from app.schemas.analytics import (
    AnalyticsSummaryResponse,
    AnalyticsTrendsResponse,
    CategoryDistributionResponse,
    ModelPerformanceResponse,
)
from app.services import analytics_service

router = APIRouter(
    prefix="/analytics",
    tags=["Operational Analytics"],
    dependencies=[Depends(require_admin_api_key)],
)


@router.get(
    "/summary",
    response_model=AnalyticsSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get overall prediction analytics summary",
)
def analytics_summary(db: Session = Depends(get_db_session)) -> AnalyticsSummaryResponse:
    """Return overall operational statistics from prediction history."""
    return analytics_service.get_summary(db)


@router.get(
    "/category-distribution",
    response_model=CategoryDistributionResponse,
    status_code=status.HTTP_200_OK,
    summary="Get category-wise prediction distribution",
)
def analytics_category_distribution(
    request: Request,
    db: Session = Depends(get_db_session),
) -> CategoryDistributionResponse:
    """Return prediction counts and percentages across all supported categories."""
    recycling_service = getattr(request.app.state, "recycling_service", None)
    valid_classes = recycling_service.valid_classes if recycling_service else None
    return analytics_service.get_category_distribution(db, valid_classes=valid_classes)


@router.get(
    "/trends",
    response_model=AnalyticsTrendsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get daily and weekly prediction trends",
)
def analytics_trends(
    start_date: date | None = Query(default=None, description="Start date YYYY-MM-DD (UTC)."),
    end_date: date | None = Query(default=None, description="End date YYYY-MM-DD (UTC)."),
    db: Session = Depends(get_db_session),
) -> AnalyticsTrendsResponse:
    """Return daily and weekly prediction counts."""
    return analytics_service.get_trends(db, start_date=start_date, end_date=end_date)


@router.get(
    "/model-performance",
    response_model=ModelPerformanceResponse,
    status_code=status.HTTP_200_OK,
    summary="Get operational model usage and latency metrics",
)
def analytics_model_performance(
    db: Session = Depends(get_db_session),
) -> ModelPerformanceResponse:
    """Return operational usage, inference latency, and average confidence by category."""
    return analytics_service.get_model_performance(db)
