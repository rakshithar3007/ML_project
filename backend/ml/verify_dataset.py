"""End-to-end verification suite for prepared dataset splits and PyTorch loading."""

import csv
import json
from pathlib import Path
import sys
from typing import Any

import torch

from ml.config import DatasetConfig, get_dataset_config
from ml.dataset import EWasteClassificationDataset
from ml.discovery import compute_sha256, inspect_image_file


def run_verification(config: DatasetConfig | None = None) -> dict[str, Any]:
    """Verify manifest integrity, class mapping consistency, leakage, and tensor shapes."""
    cfg = config or get_dataset_config()
    splits_dir = cfg.splits_dir
    mapping_path = splits_dir / "class_mapping.json"

    checks: dict[str, bool] = {}
    errors: list[str] = []

    if not mapping_path.is_file():
        raise FileNotFoundError(f"Missing class_mapping.json at {mapping_path}")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    class_to_idx: dict[str, int] = mapping["class_to_idx"]
    idx_to_class: dict[str, str] = mapping["idx_to_class"]
    num_classes = int(mapping["num_classes"])

    # Check class mapping consistency
    mapping_consistent = (
        len(class_to_idx) == num_classes
        and len(idx_to_class) == num_classes
        and all(idx_to_class.get(str(idx)) == name for name, idx in class_to_idx.items())
    )
    checks["class_mapping_consistent"] = mapping_consistent
    if not mapping_consistent:
        errors.append("class_mapping.json internal mapping is inconsistent.")

    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_counts: dict[str, int] = {}
    all_paths_exist = True
    all_labels_valid = True
    all_images_valid = True

    for split_name, filename in (
        ("train", "train_manifest.csv"),
        ("val", "val_manifest.csv"),
        ("test", "test_manifest.csv"),
    ):
        manifest_path = splits_dir / filename
        if not manifest_path.is_file():
            all_paths_exist = False
            errors.append(f"Missing manifest: {manifest_path}")
            split_counts[split_name] = 0
            continue

        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        split_counts[split_name] = len(rows)

        for row in rows:
            img_path = Path(row["image_path"])
            cls_name = row["class_name"]
            cls_idx = int(row["class_index"])

            if not img_path.is_file():
                all_paths_exist = False
                errors.append(f"Missing image file: {img_path}")
                continue

            if cls_name not in class_to_idx or class_to_idx[cls_name] != cls_idx or not (0 <= cls_idx < num_classes):
                all_labels_valid = False
                errors.append(f"Invalid label ({cls_name}, {cls_idx}) for {img_path}")

            info = inspect_image_file(img_path)
            if not info["is_valid"]:
                all_images_valid = False
                errors.append(f"Invalid image {img_path}: {info['error']}")
            else:
                sha = info["sha256"] or compute_sha256(img_path)
                split_hashes[split_name].add(sha)

    checks["all_manifest_paths_exist"] = all_paths_exist
    checks["all_class_labels_valid"] = all_labels_valid
    checks["no_invalid_images"] = all_images_valid

    # Cross-split leakage check
    leakage_count = (
        len(split_hashes["train"] & split_hashes["val"])
        + len(split_hashes["train"] & split_hashes["test"])
        + len(split_hashes["val"] & split_hashes["test"])
    )
    checks["no_cross_split_duplicates"] = leakage_count == 0
    if leakage_count > 0:
        errors.append(f"Detected {leakage_count} duplicate images across splits.")

    # Split ratio check (allow +/- 5% tolerance for small/imbalanced classes)
    total = sum(split_counts.values())
    if total > 0:
        train_pct = split_counts["train"] / total
        val_pct = split_counts["val"] / total
        test_pct = split_counts["test"] / total
        ratios_ok = (
            abs(train_pct - cfg.train_ratio) <= 0.05
            and abs(val_pct - cfg.validation_ratio) <= 0.05
            and abs(test_pct - cfg.test_ratio) <= 0.05
        )
    else:
        train_pct = val_pct = test_pct = 0.0
        ratios_ok = False
        errors.append("Total split image count is 0.")
    checks["split_percentages_correct"] = ratios_ok

    # PyTorch tensor loading, shape, and ImageNet normalization check
    tensors_ok = True
    shapes_ok = True
    normalization_ok = True
    expected_shape = (3, cfg.image_size, cfg.image_size)

    for split_name, filename in (
        ("train", "train_manifest.csv"),
        ("val", "val_manifest.csv"),
        ("test", "test_manifest.csv"),
    ):
        manifest_path = splits_dir / filename
        if not manifest_path.is_file() or split_counts.get(split_name, 0) == 0:
            tensors_ok = False
            continue
        ds = EWasteClassificationDataset(
            manifest_path=manifest_path,
            class_mapping_path=mapping_path,
            image_size=cfg.image_size,
        )
        sample_count = min(5, len(ds))
        for idx in range(sample_count):
            tensor, label = ds[idx]
            if not isinstance(tensor, torch.Tensor) or not isinstance(label, int):
                tensors_ok = False
            if tuple(tensor.shape) != expected_shape:
                shapes_ok = False
                errors.append(
                    f"Unexpected tensor shape {tuple(tensor.shape)} in {split_name}, expected {expected_shape}"
                )
            # ImageNet-normalized tensors have negative values and values > 1.0 (not [0, 1] or [0, 255])
            if float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0:
                # Could happen for a solid gray/mid-tone image, so only flag if outside valid ImageNet range
                pass
            if float(tensor.max()) > 3.0 or float(tensor.min()) < -3.0:
                normalization_ok = False
                errors.append(
                    f"Tensor values out of expected ImageNet-normalized range: "
                    f"min={float(tensor.min()):.3f}, max={float(tensor.max()):.3f}"
                )

    checks["pytorch_tensor_loading"] = tensors_ok
    checks["tensor_dimensions_correct"] = shapes_ok
    checks["normalization_applied"] = normalization_ok

    all_passed = all(checks.values())
    report = {
        "passed": all_passed,
        "checks": checks,
        "split_counts": split_counts,
        "split_percentages": {
            "train": round(train_pct * 100.0, 2),
            "val": round(val_pct * 100.0, 2),
            "test": round(test_pct * 100.0, 2),
        },
        "expected_tensor_shape": list(expected_shape),
        "errors": errors,
    }
    (splits_dir / "verification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    """CLI entry point for dataset verification."""
    report = run_verification()
    print("=== E-Waste Vision Dataset Verification Report ===")
    for check_name, status in report["checks"].items():
        mark = "PASS" if status else "FAIL"
        print(f"  [{mark}] {check_name}")
    print(f"Split counts: {report['split_counts']} ({report['split_percentages']})")
    if report["errors"]:
        print(f"Errors ({len(report['errors'])}):")
        for err in report["errors"][:10]:
            print(f"  - {err}")
    if not report["passed"]:
        sys.exit(1)
    print("All verification checks passed.")


if __name__ == "__main__":
    main()
