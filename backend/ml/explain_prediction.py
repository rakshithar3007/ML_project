"""Grad-CAM prediction explanation CLI and batch visualization generator."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ml.config import BACKEND_DIR, get_dataset_config
from ml.gradcam import EfficientNetGradCAM, create_gradcam_visuals
from ml.model import load_model_checkpoint, resolve_device
from ml.preprocessing import get_eval_transforms


def explain_single_image(
    image_path: Path | str,
    output_dir: Path | str | None = None,
    ground_truth_class: str | None = None,
    checkpoint_path: Path | str | None = None,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Generate original, Grad-CAM heatmap, and overlay images for one input image."""
    img_file = Path(image_path)
    if not img_file.is_file():
        raise FileNotFoundError(f"Image file not found: {img_file}")

    dataset_cfg = get_dataset_config()
    ckpt_file = Path(checkpoint_path) if checkpoint_path else (BACKEND_DIR / "models" / "efficientnet_b0" / "best_model.pth")
    out_base = Path(output_dir) if output_dir else (dataset_cfg.output_dir / "evaluation" / "gradcam")

    for sub in ("original", "heatmaps", "overlays"):
        (out_base / sub).mkdir(parents=True, exist_ok=True)

    device = resolve_device(device_str)
    model, ckpt = load_model_checkpoint(ckpt_file, device=device)
    idx_to_class: dict[str, str] = ckpt["class_mapping"]["idx_to_class"]
    image_size = int(ckpt.get("training_config", {}).get("image_size", 224))

    with Image.open(img_file) as img:
        orig_rgb = ImageOps.exif_transpose(img).convert("RGB")

    transform = get_eval_transforms(image_size=image_size)
    input_tensor = transform(orig_rgb).unsqueeze(0).to(device)

    with EfficientNetGradCAM(model) as gradcam:
        cam_map, pred_idx, confidence = gradcam.generate(input_tensor)

    pred_class = idx_to_class[str(pred_idx)]
    heatmap_img, overlay_img = create_gradcam_visuals(orig_rgb, cam_map)

    stem = img_file.stem
    orig_out = out_base / "original" / f"{stem}_original.png"
    heat_out = out_base / "heatmaps" / f"{stem}_heatmap.png"
    over_out = out_base / "overlays" / f"{stem}_overlay.png"

    orig_rgb.save(orig_out)
    heatmap_img.save(heat_out)
    overlay_img.save(over_out)

    is_correct = (pred_class == ground_truth_class) if ground_truth_class is not None else None
    return {
        "image_path": str(img_file.resolve()),
        "ground_truth_class": ground_truth_class,
        "predicted_class": pred_class,
        "confidence": round(confidence, 4),
        "correct": is_correct,
        "original_output": str(orig_out),
        "heatmap_output": str(heat_out),
        "overlay_output": str(over_out),
    }


def generate_test_gradcam_examples(
    max_correct: int = 3,
    max_incorrect: int = 3,
    device_str: str = "auto",
) -> list[dict[str, Any]]:
    """Generate Grad-CAM examples for both correctly and incorrectly classified test images."""
    dataset_cfg = get_dataset_config()
    test_manifest = dataset_cfg.splits_dir / "test_manifest.csv"
    ckpt_file = BACKEND_DIR / "models" / "efficientnet_b0" / "best_model.pth"
    out_base = dataset_cfg.output_dir / "evaluation" / "gradcam"

    device = resolve_device(device_str)
    model, ckpt = load_model_checkpoint(ckpt_file, device=device)
    idx_to_class: dict[str, str] = ckpt["class_mapping"]["idx_to_class"]
    image_size = int(ckpt.get("training_config", {}).get("image_size", 224))
    transform = get_eval_transforms(image_size=image_size)

    with test_manifest.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    selected_correct: list[dict[str, Any]] = []
    selected_incorrect: list[dict[str, Any]] = []

    with EfficientNetGradCAM(model) as gradcam:
        for row in rows:
            if len(selected_correct) >= max_correct and len(selected_incorrect) >= max_incorrect:
                break
            img_path = Path(row["image_path"])
            gt_class = row["class_name"]
            with Image.open(img_path) as img:
                orig_rgb = ImageOps.exif_transpose(img).convert("RGB")
            input_tensor = transform(orig_rgb).unsqueeze(0).to(device)
            cam_map, pred_idx, confidence = gradcam.generate(input_tensor)
            pred_class = idx_to_class[str(pred_idx)]
            is_correct = pred_class == gt_class

            if is_correct and len(selected_correct) < max_correct:
                bucket = selected_correct
            elif not is_correct and len(selected_incorrect) < max_incorrect:
                bucket = selected_incorrect
            else:
                continue

            for sub in ("original", "heatmaps", "overlays"):
                (out_base / sub).mkdir(parents=True, exist_ok=True)
            tag = "correct" if is_correct else "incorrect"
            stem = f"{tag}_{len(bucket)+1}_{img_path.stem[:32]}"
            heatmap_img, overlay_img = create_gradcam_visuals(orig_rgb, cam_map)

            orig_out = out_base / "original" / f"{stem}_original.png"
            heat_out = out_base / "heatmaps" / f"{stem}_heatmap.png"
            over_out = out_base / "overlays" / f"{stem}_overlay.png"
            orig_rgb.save(orig_out)
            heatmap_img.save(heat_out)
            overlay_img.save(over_out)

            bucket.append(
                {
                    "image_path": str(img_path.resolve()),
                    "ground_truth_class": gt_class,
                    "predicted_class": pred_class,
                    "confidence": round(confidence, 4),
                    "correct": is_correct,
                    "original_output": str(orig_out),
                    "heatmap_output": str(heat_out),
                    "overlay_output": str(over_out),
                }
            )

    summary = selected_correct + selected_incorrect
    (out_base / "gradcam_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entry point for Grad-CAM visualization."""
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visual explanations for EfficientNet-B0.")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image to explain.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    args = parser.parse_args()

    if args.image:
        res = explain_single_image(image_path=args.image, device_str=args.device)
        print(f"Predicted: {res['predicted_class']} ({res['confidence']*100:.2f}%)")
        print(f"Overlay saved to: {res['overlay_output']}")
    else:
        results = generate_test_gradcam_examples(device_str=args.device)
        print(f"Generated {len(results)} Grad-CAM test examples (correct & incorrect).")


if __name__ == "__main__":
    main()
