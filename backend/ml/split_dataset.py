"""Stratified dataset splitting with duplicate-leakage prevention."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
from typing import Any

from sklearn.model_selection import train_test_split

from ml.config import DatasetConfig, get_dataset_config
from ml.discovery import DiscoveredSample, discover_dataset


def _deduplicate_exact(
    samples: list[DiscoveredSample],
) -> tuple[list[DiscoveredSample], int]:
    """Keep one representative sample per unique SHA-256 content hash."""
    seen_hashes: set[str] = set()
    unique_samples: list[DiscoveredSample] = []
    skipped_duplicates = 0

    for sample in samples:
        if not sample.is_valid or sample.class_name is None or sample.class_index is None:
            continue
        if sample.sha256:
            if sample.sha256 in seen_hashes:
                skipped_duplicates += 1
                continue
            seen_hashes.add(sample.sha256)
        unique_samples.append(sample)

    return unique_samples, skipped_duplicates


def _write_manifest(
    samples: list[DiscoveredSample],
    split_name: str,
    output_path: Path,
) -> None:
    """Write a split CSV manifest."""
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "class_name", "class_index", "split"])
        for sample in samples:
            writer.writerow(
                [
                    str(sample.image_path),
                    sample.class_name,
                    sample.class_index,
                    split_name,
                ]
            )


def _materialize_split_folders(
    manifests: dict[str, list[DiscoveredSample]],
    target_dir: Path,
) -> None:
    """Copy split images into train/val/test class subdirectories without modifying originals."""
    for split_name, split_samples in manifests.items():
        for sample in split_samples:
            if not sample.class_name:
                continue
            dest_dir = target_dir / split_name / sample.class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / sample.image_path.name
            if not dest_file.exists():
                shutil.copy2(sample.image_path, dest_file)


def run_split(
    config: DatasetConfig | None = None,
    copy_folders: bool = False,
) -> dict[str, Any]:
    """Perform stratified train/val/test split and save CSV manifests and class mapping."""
    cfg = config or get_dataset_config()
    cfg.splits_dir.mkdir(parents=True, exist_ok=True)

    discovery = discover_dataset(cfg.dataset_dir)
    unique_samples, skipped_exact_duplicates = _deduplicate_exact(discovery.samples)

    if not unique_samples:
        raise RuntimeError("No valid labeled samples found to split.")

    # Build contiguous class mapping for classes present in valid samples
    present_classes = sorted({s.class_name for s in unique_samples if s.class_name})
    if discovery.dataset_format == "yolo":
        # Preserve canonical order from data.yaml for classes that have samples
        present_classes = [c for c in discovery.class_names if c in set(present_classes)]

    class_to_idx = {name: idx for idx, name in enumerate(present_classes)}
    idx_to_class = {str(idx): name for name, idx in class_to_idx.items()}
    for sample in unique_samples:
        sample.class_index = class_to_idx[sample.class_name]  # type: ignore[index]

    class_counts = Counter(s.class_index for s in unique_samples)
    non_stratifiable_classes = [
        present_classes[idx]
        for idx, count in class_counts.items()
        if idx is not None and count < 3
    ]

    stratifiable = [
        s for s in unique_samples if class_counts[s.class_index] >= 3
    ]
    rare_samples = [
        s for s in unique_samples if class_counts[s.class_index] < 3
    ]

    train_samples: list[DiscoveredSample] = []
    val_samples: list[DiscoveredSample] = []
    test_samples: list[DiscoveredSample] = []

    if stratifiable:
        strat_labels = [s.class_index for s in stratifiable]
        val_test_ratio = cfg.validation_ratio + cfg.test_ratio
        train_part, temp_part = train_test_split(
            stratifiable,
            test_size=val_test_ratio,
            random_state=cfg.random_seed,
            stratify=strat_labels,
        )

        relative_test_ratio = cfg.test_ratio / val_test_ratio
        temp_labels = [s.class_index for s in temp_part]
        try:
            val_part, test_part = train_test_split(
                temp_part,
                test_size=relative_test_ratio,
                random_state=cfg.random_seed,
                stratify=temp_labels,
            )
        except ValueError:
            # Fallback if a class has only 1 sample in temp_part
            val_part, test_part = train_test_split(
                temp_part,
                test_size=relative_test_ratio,
                random_state=cfg.random_seed,
                stratify=None,
            )

        train_samples.extend(train_part)
        val_samples.extend(val_part)
        test_samples.extend(test_part)

    # Assign rare (<3 samples) classes to train so they are not lost
    train_samples.extend(rare_samples)

    # Verify zero SHA-256 overlap across splits
    train_hashes = {s.sha256 for s in train_samples if s.sha256}
    val_hashes = {s.sha256 for s in val_samples if s.sha256}
    test_hashes = {s.sha256 for s in test_samples if s.sha256}
    cross_split_overlap = (
        len(train_hashes & val_hashes)
        + len(train_hashes & test_hashes)
        + len(val_hashes & test_hashes)
    )
    if cross_split_overlap > 0:
        raise RuntimeError(f"Detected {cross_split_overlap} duplicate hashes across splits!")

    _write_manifest(train_samples, "train", cfg.splits_dir / "train_manifest.csv")
    _write_manifest(val_samples, "val", cfg.splits_dir / "val_manifest.csv")
    _write_manifest(test_samples, "test", cfg.splits_dir / "test_manifest.csv")

    all_manifest_path = cfg.splits_dir / "all_manifest.csv"
    with all_manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "class_name", "class_index", "split"])
        for split_name, group in (
            ("train", train_samples),
            ("val", val_samples),
            ("test", test_samples),
        ):
            for sample in group:
                writer.writerow(
                    [str(sample.image_path), sample.class_name, sample.class_index, split_name]
                )

    class_mapping = {
        "num_classes": len(present_classes),
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
    }
    (cfg.splits_dir / "class_mapping.json").write_text(
        json.dumps(class_mapping, indent=2), encoding="utf-8"
    )

    if copy_folders:
        _materialize_split_folders(
            {"train": train_samples, "val": val_samples, "test": test_samples},
            cfg.output_dir / "split_images",
        )

    total = len(train_samples) + len(val_samples) + len(test_samples)
    split_report = {
        "random_seed": cfg.random_seed,
        "total_unique_valid_images": total,
        "excluded_exact_duplicates": skipped_exact_duplicates,
        "cross_split_duplicate_leakage": cross_split_overlap,
        "non_stratifiable_classes": non_stratifiable_classes,
        "counts": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
        "percentages": {
            "train": round(len(train_samples) * 100.0 / total, 2),
            "val": round(len(val_samples) * 100.0 / total, 2),
            "test": round(len(test_samples) * 100.0 / total, 2),
        },
        "per_class_counts": {
            name: {
                "train": sum(1 for s in train_samples if s.class_name == name),
                "val": sum(1 for s in val_samples if s.class_name == name),
                "test": sum(1 for s in test_samples if s.class_name == name),
            }
            for name in present_classes
        },
    }
    (cfg.splits_dir / "split_report.json").write_text(
        json.dumps(split_report, indent=2), encoding="utf-8"
    )
    return split_report


def main() -> None:
    """CLI entry point for dataset splitting."""
    parser = argparse.ArgumentParser(description="Create stratified train/val/test manifests.")
    parser.add_argument(
        "--copy-folders",
        action="store_true",
        help="Optionally copy split images into backend/artifacts/split_images/.",
    )
    args = parser.parse_args()
    report = run_split(copy_folders=args.copy_folders)
    print(f"Split complete (seed={report['random_seed']}):")
    print(f"  Train: {report['counts']['train']} ({report['percentages']['train']}%)")
    print(f"  Val:   {report['counts']['val']} ({report['percentages']['val']}%)")
    print(f"  Test:  {report['counts']['test']} ({report['percentages']['test']}%)")
    print(f"  Excluded exact duplicates: {report['excluded_exact_duplicates']}")
    print(f"  Cross-split leakage: {report['cross_split_duplicate_leakage']}")


if __name__ == "__main__":
    main()
