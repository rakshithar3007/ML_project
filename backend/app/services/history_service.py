"""Repository and service layer for prediction history persistence."""

from datetime import date, datetime, time, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.prediction import PredictionHistory


def create_prediction_record(
    db: Session,
    *,
    predicted_class: str,
    confidence: float,
    top_predictions: list[dict[str, Any]],
    model_name: str,
    model_version: str,
    inference_time_ms: float,
    status: str = "success",
) -> PredictionHistory:
    """Persist a successful prediction record with safe transaction rollback."""
    record = PredictionHistory(
        predicted_class=predicted_class,
        confidence=confidence,
        top_predictions=top_predictions,
        model_name=model_name,
        model_version=model_version,
        inference_time_ms=inference_time_ms,
        created_at=datetime.now(timezone.utc),
        status=status,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except Exception:
        db.rollback()
        raise


def get_prediction_by_id(db: Session, prediction_id: int) -> PredictionHistory | None:
    """Retrieve a single prediction record by ID."""
    stmt = select(PredictionHistory).where(PredictionHistory.id == prediction_id)
    return db.execute(stmt).scalar_one_or_none()


def list_predictions(
    db: Session,
    *,
    page: int = 1,
    page_size: int = 20,
    predicted_class: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[list[PredictionHistory], int]:
    """Return paginated prediction records and total matching count."""
    conditions = []
    if predicted_class:
        conditions.append(PredictionHistory.predicted_class == predicted_class)
    if start_date:
        start_dt = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        conditions.append(PredictionHistory.created_at >= start_dt)
    if end_date:
        end_dt = datetime.combine(end_date, time.max, tzinfo=timezone.utc)
        conditions.append(PredictionHistory.created_at <= end_dt)

    count_stmt = select(func.count(PredictionHistory.id)).where(*conditions)
    total_count = int(db.execute(count_stmt).scalar_one())

    offset = (page - 1) * page_size
    items_stmt = (
        select(PredictionHistory)
        .where(*conditions)
        .order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
        .offset(offset)
        .limit(page_size)
    )
    items = list(db.execute(items_stmt).scalars().all())
    return items, total_count


def delete_prediction(db: Session, prediction_id: int) -> bool:
    """Delete a prediction history record by ID. Returns False if not found."""
    record = get_prediction_by_id(db, prediction_id)
    if record is None:
        return False
    try:
        db.delete(record)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise
