"""EfficientNet-B0 model architecture and checkpoint utilities for E-Waste Vision."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

MODEL_ARCHITECTURE = "efficientnet_b0"


def resolve_device(requested_device: str = "auto") -> torch.device:
    """Resolve PyTorch compute device from 'auto', 'cpu', or 'cuda'."""
    normalized = requested_device.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{requested_device}'. Expected 'auto', 'cpu', or 'cuda'.")


def build_efficientnet_b0(
    num_classes: int,
    pretrained: bool = True,
    dropout_p: float = 0.2,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Initialize torchvision EfficientNet-B0 and replace the classification head."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        model = efficientnet_b0(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load EfficientNet-B0 (pretrained={pretrained}): {exc}"
        ) from exc

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    if device is not None:
        model = model.to(device)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze EfficientNet-B0 feature extractor parameters for Stage A head training."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all EfficientNet-B0 parameters for Stage B fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def load_model_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a saved EfficientNet-B0 checkpoint and return (model, metadata)."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    target_device = (
        torch.device(device) if device is not None else resolve_device("auto")
    )
    checkpoint = torch.load(ckpt_file, map_location=target_device, weights_only=False)

    arch = checkpoint.get("model_architecture")
    if arch != MODEL_ARCHITECTURE:
        raise ValueError(
            f"Unexpected model architecture '{arch}' in checkpoint (expected '{MODEL_ARCHITECTURE}')."
        )

    class_mapping = checkpoint.get("class_mapping")
    if not class_mapping or "num_classes" not in class_mapping:
        raise ValueError("Checkpoint is missing valid 'class_mapping' metadata.")

    num_classes = int(class_mapping["num_classes"])
    dropout_p = float(checkpoint.get("training_config", {}).get("dropout_p", 0.2))
    model = build_efficientnet_b0(
        num_classes=num_classes,
        pretrained=False,
        dropout_p=dropout_p,
        device=target_device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
