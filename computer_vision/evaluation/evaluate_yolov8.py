"""Evaluate trained YOLOv8n model on validation and held-out test splits."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

CV_DIR = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = CV_DIR / "models" / "yolov8n_ewaste_best.pt"
DEFAULT_DATASET_YAML = CV_DIR / "datasets" / "e_waste_detection" / "dataset.yaml"
DEFAULT_REPORTS_DIR = CV_DIR / "reports"
DEFAULT_EVAL_RUNS_DIR = CV_DIR / "runs" / "eval"


def _extract_split_metrics(val_res: Any) -> dict[str, Any]:
    """Extract precision, recall, mAP50, mAP50-95, per-class metrics, and speed."""
    box = val_res.box
    names = val_res.names or {}
    per_class = []
    for idx, cls_idx in enumerate(box.ap_class_index.tolist() if hasattr(box, "ap_class_index") else []):
        p_val, r_val, ap50_val, ap_val = box.class_result(idx)
        per_class.append(
            {
                "class_id": int(cls_idx),
                "class_name": str(names.get(int(cls_idx), cls_idx)),
                "precision": round(float(p_val), 4),
                "recall": round(float(r_val), 4),
                "map50": round(float(ap50_val), 4),
                "map50_95": round(float(ap_val), 4),
            }
        )

    speed = getattr(val_res, "speed", {}) or {}
    latency_ms = round(
        float(speed.get("preprocess", 0.0))
        + float(speed.get("inference", 0.0))
        + float(speed.get("postprocess", 0.0)),
        2,
    )

    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "avg_latency_ms_per_image": latency_ms,
        "per_class": per_class,
        "save_dir": str(Path(val_res.save_dir).resolve()),
    }


def evaluate_yolov8n(
    weights_path: Path = DEFAULT_WEIGHTS,
    dataset_yaml: Path = DEFAULT_DATASET_YAML,
    batch_size: int = 4,
    imgsz: int = 640,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate YOLOv8n on val and held-out test splits and save reports."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"dataset.yaml not found: {dataset_yaml}")

    DEFAULT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_device: str | int = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(dataset_yaml.resolve()),
        split="val",
        imgsz=imgsz,
        batch=batch_size,
        device=resolved_device,
        workers=0,
        project=str(DEFAULT_EVAL_RUNS_DIR.resolve()),
        name="val_eval",
        exist_ok=True,
    )
    test_res = model.val(
        data=str(dataset_yaml.resolve()),
        split="test",
        imgsz=imgsz,
        batch=batch_size,
        device=resolved_device,
        workers=0,
        project=str(DEFAULT_EVAL_RUNS_DIR.resolve()),
        name="test_eval",
        exist_ok=True,
    )

    val_metrics = _extract_split_metrics(val_res)
    test_metrics = _extract_split_metrics(test_res)

    report = {
        "weights_path": str(weights_path.resolve()),
        "model_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "device": str(resolved_device),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (DEFAULT_REPORTS_DIR / "yolov8n_evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    csv_path = DEFAULT_REPORTS_DIR / "yolov8n_per_class_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["class_id", "class_name", "precision", "recall", "map50", "map50_95"],
        )
        writer.writeheader()
        writer.writerows(test_metrics["per_class"])

    return report


def main() -> None:
    """CLI entry point for YOLOv8n evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained YOLOv8n on val and test splits.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_YAML)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_yolov8n(
        weights_path=args.weights,
        dataset_yaml=args.data,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device,
    )
    print("VAL :", {k: v for k, v in report["val_metrics"].items() if k != "per_class"})
    print("TEST:", {k: v for k, v in report["test_metrics"].items() if k != "per_class"})


if __name__ == "__main__":
    main()
