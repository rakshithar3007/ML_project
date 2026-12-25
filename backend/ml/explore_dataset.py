"""Dataset exploration and exploratory data analysis (EDA) script."""

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from ml.config import DatasetConfig, get_dataset_config
from ml.discovery import DatasetDiscoveryResult, discover_dataset, find_duplicates


def _compute_imbalance_metrics(counts: list[int]) -> dict[str, Any]:
    """Compute class imbalance summary statistics."""
    if not counts:
        return {
            "min_count": 0,
            "max_count": 0,
            "mean_count": 0.0,
            "std_count": 0.0,
            "imbalance_ratio": 0.0,
        }
    arr = np.array(counts, dtype=float)
    min_c = int(arr.min())
    max_c = int(arr.max())
    return {
        "min_count": min_c,
        "max_count": max_c,
        "mean_count": round(float(arr.mean()), 2),
        "std_count": round(float(arr.std()), 2),
        "imbalance_ratio": round(float(max_c / min_c), 2) if min_c > 0 else float("inf"),
    }


def _save_class_distribution_chart(
    class_counts: dict[str, int],
    mean_count: float,
    output_path: Path,
) -> None:
    """Save bar chart and imbalance visualization of class distribution."""
    names = list(class_counts.keys())
    values = list(class_counts.values())
    total = sum(values) or 1
    percentages = [v * 100.0 / total for v in values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    bars = ax1.barh(names, values, color="#2b7bba", edgecolor="#1b4f72")
    ax1.axvline(mean_count, color="#d35400", linestyle="--", linewidth=1.5, label=f"Mean ({mean_count:.1f})")
    ax1.set_xlabel("Image Count")
    ax1.set_title("Class Distribution (Valid Images)")
    ax1.invert_yaxis()
    ax1.legend()
    for bar, val in zip(bars, values):
        ax1.text(val + max(values) * 0.01, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)

    ax2.barh(names, percentages, color="#27ae60", edgecolor="#196f3d")
    ax2.axvline(100.0 / max(len(names), 1), color="#c0392b", linestyle="--", linewidth=1.5, label="Balanced Share (%)")
    ax2.set_xlabel("Share of Dataset (%)")
    ax2.set_title("Class Imbalance Visualization (%)")
    ax2.invert_yaxis()
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_dimensions_and_formats_chart(
    widths: list[int],
    heights: list[int],
    aspect_ratios: list[float],
    format_counts: dict[str, int],
    output_path: Path,
) -> None:
    """Save image dimension, aspect ratio, and format distribution charts."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    if widths and heights:
        axes[0].scatter(widths, heights, alpha=0.4, s=15, color="#2980b9")
    axes[0].set_title("Image Dimensions (Width vs Height)")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")

    if aspect_ratios:
        axes[1].hist(aspect_ratios, bins=20, color="#8e44ad", edgecolor="white")
    axes[1].set_title("Aspect Ratio Distribution (W / H)")
    axes[1].set_xlabel("Aspect Ratio")
    axes[1].set_ylabel("Frequency")

    if format_counts:
        axes[2].bar(list(format_counts.keys()), list(format_counts.values()), color="#16a085")
    axes[2].set_title("Image Format Distribution")
    axes[2].set_xlabel("Format")
    axes[2].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_sample_grid(
    discovery: DatasetDiscoveryResult,
    output_path: Path,
) -> None:
    """Save a grid of one representative valid image per class."""
    samples_by_class: dict[str, Path] = {}
    for sample in discovery.samples:
        if sample.is_valid and sample.class_name and sample.class_name not in samples_by_class:
            samples_by_class[sample.class_name] = sample.image_path

    if not samples_by_class:
        return

    items = list(samples_by_class.items())
    cols = min(4, len(items))
    rows = (len(items) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, (cls_name, img_path) in zip(axes_flat, items):
        with Image.open(img_path) as img:
            img_rgb = ImageOps.exif_transpose(img).convert("RGB")
            ax.imshow(img_rgb)
            ax.set_title(cls_name, fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def run_exploration(config: DatasetConfig | None = None) -> dict[str, Any]:
    """Run full dataset exploration and save reports and charts."""
    cfg = config or get_dataset_config()
    cfg.analysis_dir.mkdir(parents=True, exist_ok=True)

    discovery = discover_dataset(cfg.dataset_dir)
    valid_samples = [s for s in discovery.samples if s.is_valid and s.class_name is not None]
    invalid_samples = [s for s in discovery.samples if not s.is_valid]

    class_counter = Counter(s.class_name for s in valid_samples if s.class_name is not None)
    ordered_class_counts = {name: class_counter.get(name, 0) for name in discovery.class_names}

    imbalance = _compute_imbalance_metrics(list(ordered_class_counts.values()))
    format_counter = Counter(s.image_format for s in valid_samples if s.image_format)
    widths = [s.width for s in valid_samples if s.width is not None]
    heights = [s.height for s in valid_samples if s.height is not None]
    aspect_ratios = [
        round(w / h, 3) for w, h in zip(widths, heights) if h > 0
    ]

    dup_info = find_duplicates(discovery.samples, phash_threshold=cfg.phash_threshold)

    report: dict[str, Any] = {
        "dataset_root": str(discovery.root_dir),
        "dataset_format": discovery.dataset_format,
        "total_discovered_images": len(discovery.samples),
        "total_valid_images": len(valid_samples),
        "total_invalid_or_unlabeled_images": len(invalid_samples),
        "unsupported_files_count": len(discovery.unsupported_files),
        "num_classes": len(discovery.class_names),
        "class_names": discovery.class_names,
        "empty_classes": discovery.empty_class_folders,
        "class_distribution": ordered_class_counts,
        "imbalance_analysis": imbalance,
        "image_formats": dict(format_counter),
        "dimensions": {
            "width_min": min(widths) if widths else 0,
            "width_max": max(widths) if widths else 0,
            "width_mean": round(float(np.mean(widths)), 2) if widths else 0.0,
            "height_min": min(heights) if heights else 0,
            "height_max": max(heights) if heights else 0,
            "height_mean": round(float(np.mean(heights)), 2) if heights else 0.0,
        },
        "aspect_ratio": {
            "min": min(aspect_ratios) if aspect_ratios else 0.0,
            "max": max(aspect_ratios) if aspect_ratios else 0.0,
            "mean": round(float(np.mean(aspect_ratios)), 3) if aspect_ratios else 0.0,
        },
        "duplicates": {
            "exact_duplicate_pairs": len(dup_info["exact_pairs"]),
            "near_duplicate_pairs": len(dup_info["near_pairs"]),
            "phash_threshold": cfg.phash_threshold,
        },
        "invalid_images": [
            {"path": str(s.image_path), "error": s.error} for s in invalid_samples
        ],
    }

    # Save JSON report
    report_path = cfg.analysis_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save CSV class distribution
    total_valid = len(valid_samples) or 1
    csv_path = cfg.analysis_dir / "class_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_index", "class_name", "image_count", "percentage"])
        for idx, name in enumerate(discovery.class_names):
            count = ordered_class_counts.get(name, 0)
            writer.writerow([idx, name, count, round(count * 100.0 / total_valid, 2)])

    # Save duplicate report CSV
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

    # Generate visualizations
    _save_class_distribution_chart(
        ordered_class_counts,
        imbalance["mean_count"],
        cfg.analysis_dir / "class_distribution.png",
    )
    _save_dimensions_and_formats_chart(
        widths,
        heights,
        aspect_ratios,
        dict(format_counter),
        cfg.analysis_dir / "image_dimensions.png",
    )
    _save_sample_grid(discovery, cfg.analysis_dir / "sample_images.png")

    return report


def main() -> None:
    """CLI entry point for dataset exploration."""
    report = run_exploration()
    print(f"Dataset root: {report['dataset_root']} (format={report['dataset_format']})")
    print(f"Valid images: {report['total_valid_images']} / {report['total_discovered_images']}")
    print(f"Detected classes ({report['num_classes']}): {report['class_names']}")
    print(f"Invalid/unlabeled images: {report['total_invalid_or_unlabeled_images']}")
    print(
        f"Duplicates: exact={report['duplicates']['exact_duplicate_pairs']}, "
        f"near={report['duplicates']['near_duplicate_pairs']}"
    )
    print(f"Reports saved to: {get_dataset_config().analysis_dir}")


if __name__ == "__main__":
    main()
