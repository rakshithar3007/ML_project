"""Train YOLOv8n on the prepared E-Waste detection dataset with RTX 2050 OOM protection."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from typing import Any

import torch
from ultralytics import YOLO
import yaml

CV_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_YAML = CV_DIR / "datasets" / "e_waste_detection" / "dataset.yaml"
DEFAULT_RUNS_DIR = CV_DIR / "runs" / "detect"
DEFAULT_MODELS_DIR = CV_DIR / "models"
DEFAULT_REPORTS_DIR = CV_DIR / "reports"


def train_yolov8n(
    dataset_yaml: Path = DEFAULT_DATASET_YAML,
    weights: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch_size: int = 4,
    patience: int = 8,
    workers: int = 0,
    seed: int = 42,
    device: str | None = None,
) -> dict[str, Any]:
    """Train YOLOv8n and automatically fall back from batch=4 to batch=2 on CUDA OOM."""
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"dataset.yaml not found: {dataset_yaml}")

    ds_cfg = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
    resolved_device: str | int = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    run_name = f"yolov8n_ewaste_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    DEFAULT_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    current_batch = batch_size
    start_time = time.perf_counter()

    for attempt in range(2):
        model = YOLO(weights)
        try:
            results = model.train(
                data=str(dataset_yaml.resolve()),
                epochs=epochs,
                imgsz=imgsz,
                batch=current_batch,
                patience=patience,
                device=resolved_device,
                workers=workers,
                seed=seed,
                project=str(DEFAULT_RUNS_DIR.resolve()),
                name=f"{run_name}_b{current_batch}" if attempt > 0 else run_name,
                exist_ok=False,
                amp=True,
                verbose=True,
            )
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and torch.cuda.is_available() and current_batch > 2:
                torch.cuda.empty_cache()
                print(f"CUDA OOM at batch={current_batch}; retrying with batch=2...")
                current_batch = 2
                continue
            raise

    duration_sec = round(time.perf_counter() - start_time, 2)
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"

    exported_best = DEFAULT_MODELS_DIR / "yolov8n_ewaste_best.pt"
    if best_pt.is_file():
        shutil.copy2(best_pt, exported_best)

    results_dict = getattr(results, "results_dict", {}) or {}
    summary = {
        "model": "yolov8n",
        "pretrained_weights": weights,
        "dataset_yaml": str(dataset_yaml.resolve()),
        "num_classes": int(ds_cfg.get("nc", 0)),
        "device": str(resolved_device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "imgsz": imgsz,
        "epochs_configured": epochs,
        "batch_size_used": current_batch,
        "patience": patience,
        "workers": workers,
        "training_duration_sec": duration_sec,
        "run_dir": str(save_dir.resolve()),
        "best_weights_path": str(best_pt.resolve()) if best_pt.is_file() else None,
        "exported_best_path": str(exported_best.resolve()) if exported_best.is_file() else None,
        "last_weights_path": str(last_pt.resolve()) if last_pt.is_file() else None,
        "best_model_size_mb": round(best_pt.stat().st_size / (1024 * 1024), 2) if best_pt.is_file() else 0.0,
        "val_metrics": {k: round(float(v), 4) for k, v in results_dict.items() if isinstance(v, (int, float))},
    }
    (DEFAULT_REPORTS_DIR / "yolov8n_training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    """CLI entry point for YOLOv8n training."""
    parser = argparse.ArgumentParser(description="Train YOLOv8n on E-Waste detection dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_YAML)
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    res = train_yolov8n(
        dataset_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
