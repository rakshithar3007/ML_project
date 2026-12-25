"""Image classification prediction API route."""

import io

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings, get_settings
from app.schemas.prediction import PredictionErrorResponse, PredictionResponse
from app.services.history_service import create_prediction_record

router = APIRouter(tags=["Prediction"])

ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": PredictionErrorResponse, "description": "Empty or invalid image file"},
        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE: {"model": PredictionErrorResponse, "description": "File exceeds maximum upload size"},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": PredictionErrorResponse, "description": "Unsupported image format (JPEG/JPG/PNG only)"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": PredictionErrorResponse, "description": "Model service is not initialized"},
    },
    summary="Classify an uploaded e-waste image",
    description=(
        "Upload a single **JPEG**, **JPG**, or **PNG** image (within the configured "
        "`MAX_UPLOAD_SIZE_MB` limit) to classify electronic waste using the loaded PyTorch model. "
        "Images are validated in memory, converted to RGB, preprocessed with deterministic "
        "224x224 ImageNet normalization, and never stored permanently.\n\n"
        "**Note:** `confidence` and `probability` values are softmax model scores across the "
        "trained e-waste classes, not calibrated correctness guarantees, and the model does not "
        "automatically reject arbitrary out-of-domain images."
    ),
)
async def predict_image_endpoint(
    request: Request,
    file: UploadFile = File(..., description="E-waste image file (JPEG, JPG, or PNG)."),
    settings: Settings = Depends(get_settings),
) -> PredictionResponse:
    """Validate an uploaded image and return top-3 e-waste classification predictions."""
    model_service = getattr(request.app.state, "model_service", None)
    if model_service is None or not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classification model is not initialized.",
        )

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    raw_bytes = await file.read()

    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded file exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            img_format = (img_verify.format or "").upper()
            img_verify.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        ) from exc

    if img_format not in ALLOWED_IMAGE_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image format. Please upload a JPEG, JPG, or PNG image.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_image = ImageOps.exif_transpose(img).convert("RGB")
        result = await run_in_threadpool(model_service.predict, rgb_image, 3)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Image classification failed due to an internal inference error.",
        ) from exc

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is not None:
        db = None
        try:
            db = session_factory()
            create_prediction_record(
                db,
                predicted_class=result["predicted_class"],
                confidence=result["confidence"],
                top_predictions=result["top_predictions"],
                model_name=result["model_name"],
                model_version=result.get("model_version", settings.API_VERSION),
                inference_time_ms=float(result.get("inference_time_ms", 0.0)),
                status="success",
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction succeeded, but failed to persist prediction history.",
            ) from exc
        finally:
            if db is not None:
                db.close()

    return PredictionResponse(
        success=True,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        top_predictions=result["top_predictions"],
        model_name=result["model_name"],
        message="Image classification completed successfully.",
    )
