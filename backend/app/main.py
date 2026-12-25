"""FastAPI application entry point for E-Waste Vision."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import Depends, FastAPI, status
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.analytics import router as analytics_router
from app.api.routes.health import router as health_router
from app.api.routes.history import router as history_router
from app.api.routes.predict import router as predict_router
from app.api.routes.recycling import router as recycling_router
from app.config import Settings, get_settings
from app.database.connection import build_engine, init_db
from app.schemas.health import RootResponse
from app.services.model_service import ModelService
from app.services.recycling_service import RecyclingService

logger = logging.getLogger(__name__)

API_DESCRIPTION = (
    "Backend API for E-Waste Vision, an intelligent electronic waste "
    "image classification and recycling guidance system. Provides health "
    "monitoring and PyTorch image classification via POST /api/predict."
)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the trained classification model once at startup and release on shutdown."""
    settings = get_settings()
    model_service = ModelService(
        checkpoint_path=settings.MODEL_PATH,
        class_mapping_path=settings.CLASS_MAPPING_PATH,
        image_size=settings.IMAGE_SIZE,
    )
    try:
        model_service.load()
    except Exception as exc:
        logger.error("Failed to initialize ModelService at startup: %s", exc)
        raise RuntimeError(f"Model startup failed: {exc}") from exc

    application.state.model_service = model_service

    recycling_service = RecyclingService(
        class_mapping_path=settings.CLASS_MAPPING_PATH,
    )
    try:
        recycling_service.load()
    except Exception as exc:
        logger.error("Failed to initialize RecyclingService at startup: %s", exc)
        model_service.unload()
        raise RuntimeError(f"Recycling service startup failed: {exc}") from exc

    application.state.recycling_service = recycling_service

    engine = build_engine(settings.DATABASE_URL)
    session_factory = init_db(engine)
    application.state.db_engine = engine
    application.state.session_factory = session_factory

    logger.info(
        "Loaded %s (%d classes) on device=%s",
        model_service.model_display_name,
        model_service.num_classes,
        model_service.device,
    )
    try:
        yield
    finally:
        model_service.unload()
        engine.dispose()
        application.state.model_service = None
        application.state.recycling_service = None
        application.state.session_factory = None
        application.state.db_engine = None


def create_application() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title="E-Waste Vision API",
        version=settings.API_VERSION,
        description=API_DESCRIPTION,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router, prefix="/api")
    application.include_router(predict_router, prefix="/api")
    application.include_router(recycling_router, prefix="/api")
    application.include_router(history_router, prefix="/api")
    application.include_router(analytics_router, prefix="/api")

    @application.get(
        "/",
        response_model=RootResponse,
        status_code=status.HTTP_200_OK,
        tags=["Root"],
        summary="Get API overview",
        description="Returns basic metadata and navigation links for the E-Waste Vision API.",
    )
    def read_root(
        current_settings: Settings = Depends(get_settings),
    ) -> RootResponse:
        """Return basic API metadata."""
        return RootResponse(
            name=application.title,
            project=current_settings.PROJECT_NAME,
            version=current_settings.API_VERSION,
            status="running",
            docs_url="/docs",
            health_url="/api/health",
        )

    return application


app = create_application()
