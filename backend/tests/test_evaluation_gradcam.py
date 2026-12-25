"""Automated tests for Phase 4 evaluation, confusion matrix, Grad-CAM, and comparison models."""

import csv
import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader

from ml.compare_models import build_comparison_model
from ml.dataset import EWasteClassificationDataset
from ml.evaluate import evaluate_model_on_loader, run_evaluation
from ml.explain_prediction import explain_single_image
from ml.gradcam import EfficientNetGradCAM, create_gradcam_visuals
from ml.model import build_efficientnet_b0, load_model_checkpoint


def _create_eval_fixture(tmp_path: Path) -> tuple[Path, Path, Path, list[Path]]:
    """Create a tiny checkpoint, class mapping, and test manifest for fast unit tests."""
    img_dir = tmp_path / "test_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    classes = ["Battery_Waste", "Keyboard", "PCB"]
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    idx_to_class = {str(idx): name for name, idx in class_to_idx.items()}
    class_mapping = {
        "num_classes": len(classes),
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
    }

    mapping_path = tmp_path / "class_mapping.json"
    mapping_path.write_text(json.dumps(class_mapping, indent=2), encoding="utf-8")

    manifest_path = tmp_path / "test_manifest.csv"
    image_paths: list[Path] = []
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "class_name", "class_index", "split"])
        for cls_idx, cls_name in enumerate(classes):
            for i in range(2):
                p = img_dir / f"{cls_name}_{i}.jpg"
                Image.new("RGB", (128, 96), color=(60 * cls_idx, 90 + i * 20, 140)).save(p)
                image_paths.append(p)
                writer.writerow([str(p), cls_name, cls_idx, "test"])

    model = build_efficientnet_b0(num_classes=len(classes), pretrained=False, device="cpu")
    ckpt_path = tmp_path / "best_model.pth"
    torch.save(
        {
            "model_architecture": "efficientnet_b0",
            "model_state_dict": model.state_dict(),
            "class_mapping": class_mapping,
            "training_config": {"image_size": 224, "dropout_p": 0.2},
        },
        ckpt_path,
    )
    return ckpt_path, manifest_path, mapping_path, image_paths


def test_evaluation_metrics_and_confusion_matrix(tmp_path: Path) -> None:
    """Verify checkpoint loading, test loader evaluation, confusion matrix, and output files."""
    ckpt_path, manifest_path, mapping_path, _ = _create_eval_fixture(tmp_path)
    out_dir = tmp_path / "eval_out"

    model, ckpt = load_model_checkpoint(ckpt_path, device="cpu")
    assert ckpt["class_mapping"]["num_classes"] == 3

    ds = EWasteClassificationDataset(manifest_path, mapping_path, image_size=224)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    metrics = evaluate_model_on_loader(
        model=model,
        loader=loader,
        class_names=["Battery_Waste", "Keyboard", "PCB"],
        device=torch.device("cpu"),
        checkpoint_path=ckpt_path,
    )
    assert metrics["num_test_samples"] == 6
    assert len(metrics["confusion_matrix"]) == 3
    assert len(metrics["confusion_matrix"][0]) == 3

    full_metrics = run_evaluation(
        checkpoint_path=ckpt_path,
        test_manifest_path=manifest_path,
        output_dir=out_dir,
        batch_size=2,
        device_str="cpu",
        include_robustness=False,
    )
    assert full_metrics["num_test_samples"] == 6
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "classification_report.csv").is_file()
    assert (out_dir / "confusion_matrix.png").is_file()
    assert (out_dir / "classwise_metrics.png").is_file()
    assert (out_dir / "evaluation_summary.md").is_file()


def test_gradcam_dimensions_and_overlay(tmp_path: Path) -> None:
    """Verify Grad-CAM heatmap generation, resizing to original dimensions, and overlay files."""
    ckpt_path, _, _, image_paths = _create_eval_fixture(tmp_path)
    model, _ = load_model_checkpoint(ckpt_path, device="cpu")

    with EfficientNetGradCAM(model) as cam:
        cam_map, pred_idx, conf = cam.generate(torch.randn(1, 3, 224, 224))
    assert cam_map.ndim == 2
    assert 0 <= pred_idx < 3
    assert 0.0 <= conf <= 1.0
    assert float(cam_map.min()) >= 0.0 and float(cam_map.max()) <= 1.0 + 1e-6

    orig_rgb = Image.new("RGB", (128, 96), color=(100, 120, 140))
    heatmap_img, overlay_img = create_gradcam_visuals(orig_rgb, cam_map)
    assert heatmap_img.size == (128, 96)
    assert overlay_img.size == (128, 96)

    gradcam_out = tmp_path / "gradcam"
    res = explain_single_image(
        image_path=image_paths[0],
        output_dir=gradcam_out,
        ground_truth_class="Battery_Waste",
        checkpoint_path=ckpt_path,
        device_str="cpu",
    )
    assert Path(res["original_output"]).is_file()
    assert Path(res["heatmap_output"]).is_file()
    assert Path(res["overlay_output"]).is_file()


def test_alternative_model_initialization() -> None:
    """Verify MobileNetV3-Large and ResNet50 initialize with the exact target class count."""
    for arch in ("mobilenet_v3_large", "resnet50"):
        model = build_comparison_model(arch, num_classes=12, pretrained=False, device="cpu")
        model.eval()
        with torch.inference_mode():
            out = model(torch.randn(1, 3, 224, 224))
        assert out.shape == (1, 12)
