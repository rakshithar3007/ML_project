"""Reusable PyTorch model inference service for FastAPI."""

import json
from pathlib import Path
import time
from typing import Any

from PIL import Image, ImageOps
import torch

from ml.compare_models import build_comparison_model
from ml.model import MODEL_ARCHITECTURE as EFFICIENTNET_ARCH
from ml.model import load_model_checkpoint, resolve_device
from ml.preprocessing import get_eval_transforms

BACKEND_DIR = Path(__file__).resolve().parents[2]

MODEL_DISPLAY_NAMES = {
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_large": "MobileNetV3-Large",
    "resnet50": "ResNet50",
}


class ModelService:
    """Manages loading a trained PyTorch checkpoint once and running thread-safe inference."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        class_mapping_path: Path | str | None = None,
        image_size: int = 224,
        device_str: str = "auto",
    ) -> None:
        self.checkpoint_path = self._resolve_path(checkpoint_path)
        self.class_mapping_path = (
            self._resolve_path(class_mapping_path) if class_mapping_path else None
        )
        self.image_size = image_size
        self.device = resolve_device(device_str)
        self.model: torch.nn.Module | None = None
        self.architecture: str = ""
        self.model_display_name: str = ""
        self.idx_to_class: dict[str, str] = {}
        self.num_classes: int = 0
        self.transform = get_eval_transforms(image_size=self.image_size)

    @staticmethod
    def _resolve_path(raw_path: Path | str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            return (BACKEND_DIR / path).resolve()
        return path.resolve()

    @property
    def is_loaded(self) -> bool:
        """Return True when the model and class mapping are loaded and ready."""
        return self.model is not None and self.num_classes > 0

    def load(self) -> None:
        """Load the trained checkpoint and validate class mapping consistency."""
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found at '{self.checkpoint_path}'."
            )

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        arch = str(ckpt.get("model_architecture", "")).strip()
        if not arch:
            raise ValueError("Checkpoint is missing 'model_architecture' metadata.")

        ckpt_mapping = ckpt.get("class_mapping")
        if not ckpt_mapping or "num_classes" not in ckpt_mapping or "idx_to_class" not in ckpt_mapping:
            raise ValueError("Checkpoint is missing valid 'class_mapping' metadata.")

        if self.class_mapping_path is not None:
            if not self.class_mapping_path.is_file():
                raise FileNotFoundError(
                    f"Class mapping file not found at '{self.class_mapping_path}'."
                )
            disk_mapping = json.loads(self.class_mapping_path.read_text(encoding="utf-8"))
            if disk_mapping.get("class_to_idx") != ckpt_mapping.get("class_to_idx"):
                raise ValueError(
                    "Class mapping mismatch between checkpoint and class_mapping.json."
                )

        num_classes = int(ckpt_mapping["num_classes"])
        if arch == EFFICIENTNET_ARCH:
            model, _ = load_model_checkpoint(self.checkpoint_path, device=self.device)
        elif arch in {"mobilenet_v3_large", "resnet50"}:
            model = build_comparison_model(
                architecture=arch,
                num_classes=num_classes,
                pretrained=False,
                device=self.device,
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
        else:
            raise ValueError(f"Unsupported model architecture '{arch}'.")

        self.model = model
        self.architecture = arch
        self.model_display_name = MODEL_DISPLAY_NAMES.get(arch, arch)
        self.idx_to_class = {str(k): str(v) for k, v in ckpt_mapping["idx_to_class"].items()}
        self.num_classes = num_classes

    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        """Run deterministic preprocessing and return top-k predictions."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Model service is not initialized.")

        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        input_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(input_tensor)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            probabilities = torch.softmax(logits, dim=1).squeeze(0)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        k = min(top_k, self.num_classes)
        top_probs, top_indices = torch.topk(probabilities, k=k)

        top_predictions = [
            {
                "class_name": self.idx_to_class[str(int(idx.item()))],
                "probability": round(float(prob.item()), 4),
            }
            for prob, idx in zip(top_probs, top_indices)
        ]

        return {
            "predicted_class": top_predictions[0]["class_name"],
            "confidence": top_predictions[0]["probability"],
            "top_predictions": top_predictions,
            "model_name": self.model_display_name,
            "model_version": f"{self.architecture}:{self.checkpoint_path.name}",
            "inference_time_ms": inference_ms,
        }

    def unload(self) -> None:
        """Release loaded model resources on application shutdown."""
        self.model = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
