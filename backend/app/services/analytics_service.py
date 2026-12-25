"""Operational analytics service computed from prediction history records."""

from collections import Counter, defaultdict
from datetime import date, datetime, time, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.prediction import PredictionHistory
from app.schemas.analytics import (
    AnalyticsSummaryResponse,
    AnalyticsTrendsResponse,
    CategoryConfidenceItem,
    CategoryDistributionItem,
    CategoryDistributionResponse,
    ModelOperationalItem,
    ModelPerformanceResponse,
    TrendPoint,
)


def get_summary(db: Session) -> AnalyticsSummaryResponse:
    """Compute overall operational statistics from prediction_history."""
    agg_stmt = select(
        func.count(PredictionHistory.id),
        func.count(func.distinct(PredictionHistory.predicted_class)),
        func.avg(PredictionHistory.confidence),
        func.avg(PredictionHistory.inference_time_ms),
    )
    total_preds, unique_cats, avg_conf, avg_lat = db.execute(agg_stmt).one()
    total_preds = int(total_preds or 0)
    unique_cats = int(unique_cats or 0)

    if total_preds == 0:
        return AnalyticsSummaryResponse(
            total_predictions=0,
            unique_predicted_categories=0,
            most_frequent_category=None,
            average_confidence=0.0,
            average_inference_time_ms=0.0,
            predictions_today=0,
        )

    top_cat_stmt = (
        select(PredictionHistory.predicted_class, func.count(PredictionHistory.id).label("cnt"))
        .group_by(PredictionHistory.predicted_class)
        .order_by(func.count(PredictionHistory.id).desc())
        .limit(1)
    )
    top_cat_row = db.execute(top_cat_stmt).first()
    most_freq = top_cat_row[0] if top_cat_row else None

    today_start = datetime.combine(datetime.now(timezone.utc).date(), time.min, tzinfo=timezone.utc)
    today_count = int(
        db.execute(
            select(func.count(PredictionHistory.id)).where(
                PredictionHistory.created_at >= today_start
            )
        ).scalar_one()
    )

    return AnalyticsSummaryResponse(
        total_predictions=total_preds,
        unique_predicted_categories=unique_cats,
        most_frequent_category=most_freq,
        average_confidence=round(float(avg_conf or 0.0), 4),
        average_inference_time_ms=round(float(avg_lat or 0.0), 2),
        predictions_today=today_count,
    )


def get_category_distribution(
    db: Session,
    valid_classes: list[str] | None = None,
) -> CategoryDistributionResponse:
    """Compute prediction counts and percentage shares for each category."""
    rows = db.execute(
        select(PredictionHistory.predicted_class, func.count(PredictionHistory.id))
        .group_by(PredictionHistory.predicted_class)
    ).all()
    counts_map = {str(cls_name): int(cnt) for cls_name, cnt in rows}
    total = sum(counts_map.values())

    ordered_classes = list(valid_classes) if valid_classes else []
    for cls_name in sorted(counts_map.keys()):
        if cls_name not in ordered_classes:
            ordered_classes.append(cls_name)

    items = [
        CategoryDistributionItem(
            class_name=cls_name,
            count=counts_map.get(cls_name, 0),
            percentage=round((counts_map.get(cls_name, 0) * 100.0 / total), 2) if total > 0 else 0.0,
        )
        for cls_name in ordered_classes
    ]

    non_zero = [(cls_name, cnt) for cls_name, cnt in counts_map.items() if cnt > 0]
    highest = max(non_zero, key=lambda x: x[1])[0] if non_zero else None
    lowest = min(non_zero, key=lambda x: x[1])[0] if non_zero else None

    return CategoryDistributionResponse(
        total_predictions=total,
        highest_frequency_category=highest,
        lowest_frequency_non_zero_category=lowest,
        categories=items,
    )


def get_trends(
    db: Session,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> AnalyticsTrendsResponse:
    """Compute daily and weekly prediction counts over an optional date range."""
    conditions = []
    if start_date:
        conditions.append(
            PredictionHistory.created_at >= datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        )
    if end_date:
        conditions.append(
            PredictionHistory.created_at <= datetime.combine(end_date, time.max, tzinfo=timezone.utc)
        )

    timestamps = list(
        db.execute(
            select(PredictionHistory.created_at)
            .where(*conditions)
            .order_by(PredictionHistory.created_at.asc())
        ).scalars().all()
    )

    if not timestamps:
        return AnalyticsTrendsResponse(
            start_date=start_date.isoformat() if start_date else None,
            end_date=end_date.isoformat() if end_date else None,
            daily_trends=[],
            weekly_trends=[],
        )

    daily_counter: Counter[str] = Counter()
    weekly_counter: Counter[str] = Counter()
    for ts in timestamps:
        ts_utc = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        daily_counter[ts_utc.date().isoformat()] += 1
        iso_year, iso_week, _ = ts_utc.isocalendar()
        weekly_counter[f"{iso_year}-W{iso_week:02d}"] += 1

    min_d = timestamps[0].date().isoformat()
    max_d = timestamps[-1].date().isoformat()

    return AnalyticsTrendsResponse(
        start_date=start_date.isoformat() if start_date else min_d,
        end_date=end_date.isoformat() if end_date else max_d,
        daily_trends=[TrendPoint(period=k, count=v) for k, v in sorted(daily_counter.items())],
        weekly_trends=[TrendPoint(period=k, count=v) for k, v in sorted(weekly_counter.items())],
    )


def get_model_performance(db: Session) -> ModelPerformanceResponse:
    """Compute operational model usage, average inference duration, and confidence by category."""
    model_rows = db.execute(
        select(
            PredictionHistory.model_name,
            func.count(PredictionHistory.id),
            func.avg(PredictionHistory.inference_time_ms),
            func.avg(PredictionHistory.confidence),
        ).group_by(PredictionHistory.model_name)
    ).all()

    models = [
        ModelOperationalItem(
            model_name=str(name),
            usage_count=int(cnt),
            average_inference_time_ms=round(float(avg_lat or 0.0), 2),
            average_confidence=round(float(avg_conf or 0.0), 4),
        )
        for name, cnt, avg_lat, avg_conf in model_rows
    ]

    cat_rows = db.execute(
        select(
            PredictionHistory.predicted_class,
            func.count(PredictionHistory.id),
            func.avg(PredictionHistory.confidence),
        ).group_by(PredictionHistory.predicted_class)
    ).all()

    cat_conf = [
        CategoryConfidenceItem(
            class_name=str(cls_name),
            count=int(cnt),
            average_confidence=round(float(avg_conf or 0.0), 4),
        )
        for cls_name, cnt, avg_conf in sorted(cat_rows, key=lambda r: str(r[0]))
    ]

    return ModelPerformanceResponse(
        models=models,
        confidence_by_category=cat_conf,
    )
