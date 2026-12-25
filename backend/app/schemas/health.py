"""Pydantic response schemas for health and API status endpoints."""

from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    """Response schema for the root API information endpoint."""

    name: str = Field(..., description="API title.")
    project: str = Field(..., description="Project name.")
    version: str = Field(..., description="API version.")
    status: str = Field(..., description="Operational status.")
    docs_url: str = Field(..., description="Swagger UI documentation path.")
    health_url: str = Field(..., description="Health check endpoint path.")


class HealthResponse(BaseModel):
    """Response schema for the service health check endpoint."""

    status: str = Field(..., description="Current health state of the service.")
    project: str = Field(..., description="Project name.")
    backend: str = Field(..., description="Backend runtime state.")
    version: str = Field(..., description="Current API version.")
