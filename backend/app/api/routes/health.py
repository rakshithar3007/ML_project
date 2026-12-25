"""Health check API route."""

from fastapi import APIRouter, Depends, status

from app.config import Settings, get_settings
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Check backend service health",
    description="Returns the operational status, project name, and API version.",
)
def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return the current health status of the E-Waste Vision backend."""
    return HealthResponse(
        status="healthy",
        project=settings.PROJECT_NAME,
        backend="running",
        version=settings.API_VERSION,
    )
