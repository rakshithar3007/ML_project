"""Admin-protected prediction history API routes."""

from datetime import date
import math

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.security import require_admin_api_key
from app.database.connection import get_db_session
from app.schemas.history import (
    DeleteHistoryResponse,
    PaginatedHistoryResponse,
    PredictionHistoryItem,
)
from app.services import history_service

router = APIRouter(
    tags=["Prediction History"],
    dependencies=[Depends(require_admin_api_key)],
)


@router.get(
    "/history",
    response_model=PaginatedHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="List paginated prediction history",
    description="Retrieve recorded prediction metadata with pagination, category filtering, and UTC date filtering.",
)
def get_prediction_history(
    page: int = Query(default=1, ge=1, description="1-indexed page number."),
    page_size: int = Query(default=20, ge=1, le=100, description="Number of records per page."),
    predicted_class: str | None = Query(default=None, description="Filter by predicted class name."),
    start_date: date | None = Query(default=None, description="Filter records on or after YYYY-MM-DD (UTC)."),
    end_date: date | None = Query(default=None, description="Filter records on or before YYYY-MM-DD (UTC)."),
    db: Session = Depends(get_db_session),
) -> PaginatedHistoryResponse:
    """Return paginated prediction history."""
    items, total_count = history_service.list_predictions(
        db,
        page=page,
        page_size=page_size,
        predicted_class=predicted_class,
        start_date=start_date,
        end_date=end_date,
    )
    total_pages = math.ceil(total_count / page_size) if total_count > 0 else 0
    return PaginatedHistoryResponse(
        total_count=total_count,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=[PredictionHistoryItem.model_validate(item) for item in items],
    )


@router.get(
    "/history/{prediction_id}",
    response_model=PredictionHistoryItem,
    status_code=status.HTTP_200_OK,
    summary="Get prediction history record by ID",
)
def get_prediction_history_item(
    prediction_id: int,
    db: Session = Depends(get_db_session),
) -> PredictionHistoryItem:
    """Return details for a single prediction history record."""
    record = history_service.get_prediction_by_id(db, prediction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record {prediction_id} not found.",
        )
    return PredictionHistoryItem.model_validate(record)


@router.delete(
    "/history/{prediction_id}",
    response_model=DeleteHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a prediction history record",
)
def delete_prediction_history_item(
    prediction_id: int,
    db: Session = Depends(get_db_session),
) -> DeleteHistoryResponse:
    """Delete a single prediction history record by ID."""
    deleted = history_service.delete_prediction(db, prediction_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record {prediction_id} not found.",
        )
    return DeleteHistoryResponse(
        success=True,
        deleted_id=prediction_id,
        message=f"Prediction record {prediction_id} deleted successfully.",
    )
