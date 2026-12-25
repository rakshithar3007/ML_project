"""Local inference latency and memory benchmark for the production model."""

import csv
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

from app.services.model_service import BACKEND_DIR, ModelService
from ml.config import get_dataset_config as _get_dataset_config


def run_benchmark(num_samples: int = 100) -> dict[str, Any]:
    """Measure average, median, and p95 inference latency on validation images."""
    dataset_cfg = _get_dataset_config()
    val_manifest = dataset_cfg.splits_dir / "val_manifest.csv"
    ckpt_path = BACKEND_DIR / "models" / "mobilenet_v3" / "best_model.pth"
    mapping_path = BACKEND_DIR / "models" / "mobilenet_v3" / "class_mapping.json"

    service = ModelService(
        checkpoint_path=ckpt_path,
        class_mapping_path=mapping_path,
        image_size=dataset_cfg.image_size,
    )
    service.load()

    with val_manifest.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))[:num_samples]

    images: list[Image.Image] = []
    for row in rows:
        with Image.open(row["image_path"]) as img:
            images.append(img.convert("RGB"))

    # Warm-up pass
    if images:
        service.predict(images[0], top_k=3)

    latencies_ms: list[float] = []
    for img in images:
        t0 = time.perf_counter()
        service.predict(img, top_k=3)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=float)
    rss_mb = None
    try:
        import psutil  # type: ignore[import-not-found]
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except ImportError:
        pass

    report = {
        "environment": "local_benchmark",
        "model_name": service.model_display_name,
        "checkpoint_path": str(ckpt_path),
        "model_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "device": str(service.device),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "num_samples": len(latencies_ms),
        "avg_inference_ms": round(float(arr.mean()), 2),
        "median_inference_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_inference_ms": round(float(np.percentile(arr, 95)), 2),
        "process_rss_mb": rss_mb,
    }

    out_path = dataset_cfg.output_dir / "evaluation" / "performance_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_benchmark(num_samples=100)
    print(json.dumps(res, indent=2))
