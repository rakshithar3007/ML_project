"""Application configuration management using Pydantic Settings."""

from functools import lru_cache
from typing import Any

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    PROJECT_NAME: str = Field(
        default="E-Waste Vision",
        min_length=1,
        description="Human-readable project name.",
    )
    API_VERSION: str = Field(
        default="1.0.0",
        min_length=1,
        description="Semantic version of the API.",
    )
    DEBUG: bool = Field(
        default=False,
        description="Enable debug mode for local development.",
    )
    ALLOWED_ORIGINS: list[str] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ],
        description="CORS allowed origins.",
    )
    MAX_UPLOAD_SIZE_MB: int = Field(
        default=10,
        gt=0,
        le=100,
        description="Maximum allowed image upload size in megabytes.",
    )
    MODEL_PATH: str = Field(
        default="models/mobilenet_v3/best_model.pth",
        min_length=1,
        description="Filesystem path for the trained classification checkpoint.",
    )
    CLASS_MAPPING_PATH: str = Field(
        default="models/mobilenet_v3/class_mapping.json",
        min_length=1,
        description="Filesystem path for the class mapping JSON.",
    )
    IMAGE_SIZE: int = Field(
        default=224,
        gt=0,
        description="Target square input resolution for model inference.",
    )
    DATABASE_URL: str = Field(
        default="sqlite:///./data/ewaste.db",
        min_length=1,
        description="SQLAlchemy database connection URL.",
    )
    ADMIN_API_KEY: str = Field(
        default="",
        description="Administrator API key required for history and analytics endpoints.",
    )

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_allowed_origins(cls, value: Any) -> list[str]:
        """Accept either a comma-separated string or a list of origin URLs."""
        if isinstance(value, str):
            origins = [origin.strip() for origin in value.split(",") if origin.strip()]
            if not origins:
                raise ValueError("ALLOWED_ORIGINS must contain at least one origin.")
            return origins
        if isinstance(value, list):
            origins = [str(origin).strip() for origin in value if str(origin).strip()]
            if not origins:
                raise ValueError("ALLOWED_ORIGINS must contain at least one origin.")
            return origins
        raise ValueError("ALLOWED_ORIGINS must be a comma-separated string or list.")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings or raise a clear configuration error."""
    try:
        return Settings()
    except ValidationError as exc:
        raise RuntimeError(
            f"Invalid backend configuration. Check your environment variables or .env file:\n{exc}"
        ) from exc
