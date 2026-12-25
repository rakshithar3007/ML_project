"""Reusable YOLOv8n multi-object inference utility for CV-2."""

import argparse
import json
from pathlib import Path
import time
from typing import Any

import cv2
from PIL import Image, UnidentifiedImageError
import torch
from ultralytics import YOLO

CV_DIR = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = CV_DIR / "models" / "yolov8n_ewaste_best.pt"
DEFAULT_PREDICTIONS_DIR = CV_DIR / "runs" / "predictions"


def detect_objects(
    image_path: Path | str,
    weights_path: Path | str = DEFAULT_WEIGHTS,
    conf: float = 0.25,
    iou: float = 0.45,
    save_dir: Path | str = DEFAULT_PREDICTIONS_DIR,
    device: str | None = None,
) -> dict[str, Any]:
    """Run YOLOv8n object detection on an image and save annotated output."""
    weights_file = Path(weights_path)
    if not weights_file.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_file}")

    img_file = Path(image_path)
    if not img_file.is_file():
        raise FileNotFoundError(f"Image file not found: {img_file}")

    try:
        with Image.open(img_file) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupt image '{img_file}': {exc}") from exc

    resolved_device: str | int = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(str(weights_file))

    t0 = time.perf_counter()
    results = model.predict(
        source=str(img_file),
        conf=conf,
        iou=iou,
        device=resolved_device,
        verbose=False,
    )
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result = results[0]
    names = result.names or {}
    detections: list[dict[str, Any]] = []

    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            cls_id = int(box.cls.item())
            score = float(box.conf.item())
            xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": str(names.get(cls_id, cls_id)),
                    "confidence": round(score, 4),
                    "bbox_xyxy": xyxy,
                }
            )

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated_bgr = result.plot()
    annotated_path = out_dir / f"{img_file.stem}_pred.jpg"
    cv2.imwrite(str(annotated_path), annotated_bgr)

    return {
        "image_path": str(img_file.resolve()),
        "annotated_image_path": str(annotated_path.resolve()),
        "weights_path": str(weights_file.resolve()),
        "device": str(resolved_device),
        "inference_time_ms": inference_ms,
        "num_detections": len(detections),
        "detections": detections,
    }


def main() -> None:
    """CLI entry point for YOLOv8n object detection."""
    parser = argparse.ArgumentParser(description="Run YOLOv8n object detection on an image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    args = parser.parse_args()

    res = detect_objects(
        image_path=args.image,
        weights_path=args.weights,
        conf=args.conf,
        save_dir=args.save_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
