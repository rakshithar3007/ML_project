"""Automated tests for Phase 3 EfficientNet-B0 model, training pipeline, checkpoints, and prediction."""

import csv
import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from ml.model import (
    MODEL_ARCHITECTURE,
    build_efficientnet_b0,
    freeze_backbone,
    load_model_checkpoint,
    unfreeze_backbone,
)
from ml.predict import predict_image
from ml.trainer import EfficientNetTrainer, TrainingConfig


def _create_tiny_training_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny temporary dataset and Phase 2 split manifests for fast training tests."""
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    classes = ["Battery_Waste", "Keyboard", "PCB"]
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    idx_to_class = {str(idx): name for name, idx in class_to_idx.items()}
    (splits_dir / "class_mapping.json").write_text(
        json.dumps(
            {
                "num_classes": len(classes),
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    train_rows = []
    val_rows = []
    for cls_idx, cls_name in enumerate(classes):
        for i in range(4):
            img_path = img_dir / f"{cls_name}_{i}.jpg"
            Image.new("RGB", (64, 64), color=(50 * cls_idx + i * 10, 100, 150)).save(img_path)
            row = [str(img_path), cls_name, cls_idx]
            if i < 3:
                train_rows.append(row + ["train"])
            else:
                val_rows.append(row + ["val"])

    for filename, rows in (("train_manifest.csv", train_rows), ("val_manifest.csv", val_rows)):
        with (splits_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_path", "class_name", "class_index", "split"])
            writer.writerows(rows)

    return splits_dir, img_dir


def test_efficientnet_b0_init_forward_and_freeze() -> None:
    """Verify EfficientNet-B0 initialization, output shape, CPU compatibility, and freeze/unfreeze."""
    model = build_efficientnet_b0(num_classes=5, pretrained=False, device="cpu")
    model.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        out = model(x)
    assert out.shape == (2, 5)

    freeze_backbone(model)
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    unfreeze_backbone(model)
    assert all(p.requires_grad for p in model.parameters())


def test_training_pipeline_checkpoint_resume_and_predict(tmp_path: Path) -> None:
    """Verify end-to-end training, checkpoint saving/loading, resume, and local prediction."""
    splits_dir, img_dir = _create_tiny_training_artifacts(tmp_path)
    models_dir = tmp_path / "models" / "efficientnet_b0"
    artifacts_dir = tmp_path / "artifacts" / "training"

    cfg = TrainingConfig(
        batch_size=3,
        stage_a_epochs=1,
        stage_b_epochs=1,
        early_stopping_patience=2,
        device="cpu",
        random_seed=42,
    )
    trainer = EfficientNetTrainer(
        config=cfg,
        splits_dir=splits_dir,
        models_dir=models_dir,
        training_artifacts_dir=artifacts_dir,
        pretrained=False,
    )
    report = trainer.fit(resume=False)

    assert report["model_architecture"] == MODEL_ARCHITECTURE
    assert report["num_classes"] == 3
    assert report["epochs_completed"] == 2
    assert (models_dir / "best_model.pth").is_file()
    assert (models_dir / "last_checkpoint.pth").is_file()
    assert (models_dir / "class_mapping.json").is_file()
    assert (models_dir / "model_config.json").is_file()
    assert (artifacts_dir / "training_history.csv").is_file()
    assert (artifacts_dir / "loss_curve.png").is_file()
    assert (artifacts_dir / "accuracy_curve.png").is_file()
    assert (artifacts_dir / "training_report.json").is_file()

    # Verify checkpoint loading and class mapping consistency
    loaded_model, ckpt = load_model_checkpoint(models_dir / "best_model.pth", device="cpu")
    assert ckpt["class_mapping"]["num_classes"] == 3
    with torch.inference_mode():
        logits = loaded_model(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, 3)

    # Verify resume training from last_checkpoint.pth
    resume_cfg = TrainingConfig(
        batch_size=3,
        stage_a_epochs=1,
        stage_b_epochs=2,
        early_stopping_patience=2,
        device="cpu",
        random_seed=42,
    )
    resume_trainer = EfficientNetTrainer(
        config=resume_cfg,
        splits_dir=splits_dir,
        models_dir=models_dir,
        training_artifacts_dir=artifacts_dir,
        pretrained=False,
    )
    resumed_report = resume_trainer.fit(resume=True)
    assert resumed_report["epochs_completed"] == 3

    # Verify local prediction utility
    sample_img = next(img_dir.glob("*.jpg"))
    pred = predict_image(
        image_path=sample_img,
        checkpoint_path=models_dir / "best_model.pth",
        class_mapping_path=models_dir / "class_mapping.json",
        top_k=3,
        device="cpu",
    )
    assert len(pred["predictions"]) == 3
    assert abs(sum(p["probability"] for p in pred["predictions"]) - 1.0) < 0.02

    # Verify missing image handling
    with pytest.raises(FileNotFoundError):
        predict_image(
            image_path=tmp_path / "does_not_exist.jpg",
            checkpoint_path=models_dir / "best_model.pth",
            class_mapping_path=models_dir / "class_mapping.json",
            device="cpu",
        )
