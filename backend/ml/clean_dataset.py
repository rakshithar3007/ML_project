"""Non-destructive dataset cleaning analysis script."""

import csv
import json
from typing import Any

from ml.config import DatasetConfig, get_dataset_config
from ml.discovery import discover_dataset, find_duplicates


def run_cleaning_analysis(config: DatasetConfig | None = None) -> dict[str, Any]:
    """Inspect dataset for corrupted, unsupported, empty, and duplicate files without deleting anything."""
    cfg = config or get_dataset_config()
    cfg.analysis_dir.mkdir(parents=True, exist_ok=True)

    discovery = discover_dataset(cfg.dataset_dir)
    corrupted_or_invalid = [
        {"path": str(s.image_path), "reason": s.error}
        for s in discovery.samples
        if not s.is_valid
    ]
    unsupported_files = [str(p) for p in discovery.unsupported_files]
    dup_info = find_duplicates(discovery.samples, phash_threshold=cfg.phash_threshold)

    cleaning_report: dict[str, Any] = {
        "dataset_root": str(discovery.root_dir),
        "dataset_format": discovery.dataset_format,
        "non_destructive_mode": True,
        "summary": {
            "total_images_scanned": len(discovery.samples),
            "corrupted_or_invalid_count": len(corrupted_or_invalid),
            "unsupported_format_count": len(unsupported_files),
            "empty_classes_count": len(discovery.empty_class_folders),
            "exact_duplicate_pairs": len(dup_info["exact_pairs"]),
            "near_duplicate_pairs": len(dup_info["near_pairs"]),
        },
        "corrupted_or_invalid_images": corrupted_or_invalid,
        "unsupported_files": unsupported_files,
        "empty_classes": discovery.empty_class_folders,
        "exact_duplicates": dup_info["exact_pairs"],
        "near_duplicates_for_review": dup_info["near_pairs"],
        "recommended_actions": [
            "Review corrupted_or_invalid_images (including unlabeled images) before excluding from training.",
            "Keep exact duplicates deduplicated during dataset splitting to prevent data leakage.",
            "Manually review near_duplicates_for_review to distinguish true duplicates from augmented variants.",
        ],
    }

    report_path = cfg.analysis_dir / "cleaning_report.json"
    report_path.write_text(json.dumps(cleaning_report, indent=2), encoding="utf-8")

    dup_csv_path = cfg.analysis_dir / "duplicate_report.csv"
    with dup_csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "duplicate_type",
            "primary_path",
            "primary_class",
            "duplicate_path",
            "duplicate_class",
            "hamming_distance",
            "sha256",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dup_info["all_pairs"])

    return cleaning_report


def main() -> None:
    """CLI entry point for non-destructive dataset cleaning analysis."""
    report = run_cleaning_analysis()
    summary = report["summary"]
    print("Cleaning analysis complete (non-destructive; no original files modified).")
    print(f"  Images scanned: {summary['total_images_scanned']}")
    print(f"  Corrupted/invalid/unlabeled: {summary['corrupted_or_invalid_count']}")
    print(f"  Unsupported formats: {summary['unsupported_format_count']}")
    print(f"  Empty classes: {summary['empty_classes_count']}")
    print(f"  Exact duplicate pairs: {summary['exact_duplicate_pairs']}")
    print(f"  Near-duplicate pairs for review: {summary['near_duplicate_pairs']}")


if __name__ == "__main__":
    main()
