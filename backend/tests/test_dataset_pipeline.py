"""Automated tests for Phase 2 dataset discovery, cleaning, splitting, preprocessing, and loading."""

import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from ml.clean_dataset import run_cleaning_analysis
from ml.config import DatasetConfig
from ml.dataset import EWasteClassificationDataset, create_dataloaders
from ml.discovery import discover_dataset
from ml.preprocessing import get_transforms
from ml.split_dataset import run_split
from ml.verify_dataset import run_verification


def _create_temp_class_dataset(base_dir: Path) -> Path:
    """Create a small temporary class-folder dataset with valid, duplicate, and corrupt images."""
    dataset_dir = base_dir / "temp_dataset"
    classes = {
        "Battery_Waste": (200, 40, 40),
        "Keyboard": (40, 180, 40),
        "PCB": (40, 40, 200),
    }

    for cls_name, base_rgb in classes.items():
        cls_dir = dataset_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(10):
            color = (
                (base_rgb[0] + idx * 5) % 255,
                (base_rgb[1] + idx * 7) % 255,
                (base_rgb[2] + idx * 9) % 255,
            )
            img = Image.new("RGB", (64 + idx * 4, 64 + idx * 2), color=color)
            img.save(cls_dir / f"{cls_name}_{idx}.jpg", format="JPEG")

    # Add an exact duplicate of Battery_Waste_0.jpg into Keyboard to test leakage prevention
    dup_src = (dataset_dir / "Battery_Waste" / "Battery_Waste_0.jpg").read_bytes()
    (dataset_dir / "Battery_Waste" / "Battery_Waste_dup.jpg").write_bytes(dup_src)

    # Add a corrupted image file
    (dataset_dir / "PCB" / "corrupt_image.jpg").write_bytes(b"not-a-valid-jpeg-stream")

    return dataset_dir


def test_dataset_discovery_and_cleaning(tmp_path: Path) -> None:
    """Verify class-folder discovery, valid counts, corrupt detection, and exact duplicate detection."""
    dataset_dir = _create_temp_class_dataset(tmp_path)
    output_dir = tmp_path / "artifacts"
    cfg = DatasetConfig(dataset_dir=dataset_dir, output_dir=output_dir)

    discovery = discover_dataset(dataset_dir)
    assert discovery.dataset_format == "class_folders"
    assert discovery.class_names == ["Battery_Waste", "Keyboard", "PCB"]
    assert len(discovery.samples) == 32  # 30 unique + 1 exact dup + 1 corrupt

    cleaning = run_cleaning_analysis(cfg)
    assert cleaning["summary"]["corrupted_or_invalid_count"] == 1
    assert cleaning["summary"]["exact_duplicate_pairs"] == 1
    assert len(cleaning["corrupted_or_invalid_images"]) == 1


def test_stratified_split_and_no_duplicate_leakage(tmp_path: Path) -> None:
    """Verify stratified splitting, class_mapping.json, and zero cross-split duplicate leakage."""
    dataset_dir = _create_temp_class_dataset(tmp_path)
    output_dir = tmp_path / "artifacts"
    cfg = DatasetConfig(dataset_dir=dataset_dir, output_dir=output_dir)

    split_report = run_split(cfg)
    assert split_report["excluded_exact_duplicates"] == 1
    assert split_report["cross_split_duplicate_leakage"] == 0
    assert split_report["total_unique_valid_images"] == 30

    mapping = json.loads((cfg.splits_dir / "class_mapping.json").read_text(encoding="utf-8"))
    assert mapping["num_classes"] == 3
    assert set(mapping["class_to_idx"].keys()) == {"Battery_Waste", "Keyboard", "PCB"}

    verify_report = run_verification(cfg)
    assert verify_report["passed"] is True


def test_preprocessing_and_pytorch_dataset_loading(tmp_path: Path) -> None:
    """Verify EfficientNet-B0 preprocessing, DataLoader shapes, and invalid image error handling."""
    dataset_dir = _create_temp_class_dataset(tmp_path)
    output_dir = tmp_path / "artifacts"
    cfg = DatasetConfig(dataset_dir=dataset_dir, output_dir=output_dir)
    run_split(cfg)

    loaders = create_dataloaders(cfg.splits_dir, batch_size=4, num_workers=0, image_size=224)
    batch_images, batch_labels = next(iter(loaders["val"]))
    assert isinstance(batch_images, torch.Tensor)
    assert tuple(batch_images.shape[1:]) == (3, 224, 224)
    assert batch_labels.ndim == 1

    # Deterministic eval transforms must produce identical tensors for the same image
    sample_img = Image.new("RGB", (300, 300), color=(120, 80, 200))
    eval_tf = get_transforms("val", image_size=224)
    t1 = eval_tf(sample_img)
    t2 = eval_tf(sample_img)
    assert torch.allclose(t1, t2)

    # Invalid image handling in EWasteClassificationDataset
    bad_manifest = tmp_path / "bad_manifest.csv"
    bad_img = dataset_dir / "PCB" / "corrupt_image.jpg"
    bad_manifest.write_text(
        f"image_path,class_name,class_index,split\n{bad_img},PCB,2,val\n",
        encoding="utf-8",
    )
    bad_ds = EWasteClassificationDataset(bad_manifest, cfg.splits_dir / "class_mapping.json")
    with pytest.raises(RuntimeError, match="Failed to load image"):
        _ = bad_ds[0]
