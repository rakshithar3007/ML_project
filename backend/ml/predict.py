"""Local single-image inference utility for trained EfficientNet-B0."""

import argparse
import json
from pathlib import Path
import time
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from ml.config import BACKEND_DIR
from ml.model import load_model_checkpoint, resolve_device
from ml.preprocessing import get_eval_transforms


def predict_image(
    image_path: Path | str,
    checkpoint_path: Path | str | None = None,
    class_mapping_path: Path | str | None = None,
    top_k: int = 3,
    device: str = "auto",
) -> dict[str, Any]:
    """Run deterministic preprocessing and return top-k class predictions."""
    img_file = Path(image_path)
    if not img_file.is_file():
        raise FileNotFoundError(f"Image file not found: {img_file}")

    default_model_dir = BACKEND_DIR / "models" / "efficientnet_b0"
    ckpt_file = Path(checkpoint_path) if checkpoint_path else default_model_dir / "best_model.pth"
    mapping_file = Path(class_mapping_path) if class_mapping_path else default_model_dir / "class_mapping.json"

    target_device = resolve_device(device)
    model, checkpoint = load_model_checkpoint(ckpt_file, device=target_device)

    ckpt_mapping = checkpoint["class_mapping"]
    if mapping_file.is_file():
        disk_mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        if disk_mapping.get("class_to_idx") != ckpt_mapping.get("class_to_idx"):
            raise ValueError("Mismatch between checkpoint class_mapping and class_mapping.json.")

    idx_to_class: dict[str, str] = ckpt_mapping["idx_to_class"]
    num_classes = int(ckpt_mapping["num_classes"])
    image_size = int(checkpoint.get("training_config", {}).get("image_size", 224))

    try:
        with Image.open(img_file) as img:
            rgb_image = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise RuntimeError(f"Invalid or unreadable image '{img_file}': {exc}") from exc

    transform = get_eval_transforms(image_size=image_size)
    input_tensor = transform(rgb_image).unsqueeze(0).to(target_device)

    start_time = time.perf_counter()
    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)
    inference_ms = (time.perf_counter() - start_time) * 1000.0

    k = min(top_k, num_classes)
    top_probs, top_indices = torch.topk(probabilities, k=k)

    predictions = [
        {
            "class_index": int(idx.item()),
            "class_name": idx_to_class[str(int(idx.item()))],
            "probability": round(float(prob.item()), 4),
        }
        for prob, idx in zip(top_probs, top_indices)
    ]

    return {
        "image_path": str(img_file.resolve()),
        "device": str(target_device),
        "inference_time_ms": round(inference_ms, 2),
        "predictions": predictions,
    }


def main() -> None:
    """CLI entry point for local image prediction."""
    parser = argparse.ArgumentParser(description="Run local EfficientNet-B0 inference on an image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to display (default: 3).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    args = parser.parse_args()

    result = predict_image(image_path=args.image, top_k=args.top_k, device=args.device)
    print(f"Image: {result['image_path']}")
    print(f"Device: {result['device']} | Inference time: {result['inference_time_ms']} ms")
    print("Top predictions:")
    for rank, item in enumerate(result["predictions"], start=1):
        print(f"  {rank}. {item['class_name']} ({item['probability'] * 100:.2f}%)")
    print("Note: Softmax probabilities are relative to the trained e-waste classes only.")


if __name__ == "__main__":
    main()
