"""YOLO annotation and image integrity validator for CV-1 and CV-1.5."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import yaml

CV_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DETECTION_ROOT = CV_DIR / "datasets" / "e_waste_detection"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_yolo_annotations(
    dataset_root: Path | None = None,
    dataset_yaml_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Validate YOLO labels, image integrity, and cross-split leakage."""
    root = (dataset_root or DEFAULT_DETECTION_ROOT).resolve()
    yaml_file = dataset_yaml_path or (
        root / "dataset.yaml" if (root / "dataset.yaml").is_file() else root / "data.yaml"
    )
    if not yaml_file.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_file}")

    cfg = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
    num_classes = int(cfg["nc"])

    issues: list[dict[str, Any]] = []
    missing_labels: list[str] = []
    empty_labels: list[str] = []
    polygon_labels: list[str] = []
    corrupt_images: list[str] = []
    split_hashes: dict[str, set[str]] = {}
    valid_bbox_count = 0
    total_images_checked = 0

    for split in ("train", "valid", "val", "test"):
        # Support both images/<split> (CV-1.5) and <split>/images (original Roboflow)
        if (root / "images" / split).is_dir():
            img_dir = root / "images" / split
            lbl_dir = root / "labels" / split
        elif (root / split / "images").is_dir():
            img_dir = root / split / "images"
            lbl_dir = root / split / "labels"
        else:
            continue

        split_key = "val" if split == "valid" else split
        split_hashes.setdefault(split_key, set())

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_EXTS:
                continue
            total_images_checked += 1

            try:
                with Image.open(img_path) as img:
                    img.verify()
                split_hashes[split_key].add(_sha256(img_path))
            except (UnidentifiedImageError, OSError):
                corrupt_images.append(str(img_path))

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                missing_labels.append(str(img_path))
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels.append(str(lbl_path))
                continue

            for line_num, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) < 5:
                    issues.append({"file": str(lbl_path), "line": line_num, "error": "Too few tokens (<5)"})
                    continue

                try:
                    cls_id = int(parts[0])
                except ValueError:
                    issues.append({"file": str(lbl_path), "line": line_num, "error": f"Non-integer class ID: {parts[0]}"})
                    continue

                if cls_id < 0 or cls_id >= num_classes:
                    issues.append({"file": str(lbl_path), "line": line_num, "error": f"Class ID {cls_id} out of range [0, {num_classes - 1}]"})
                    continue

                if len(parts) > 5:
                    polygon_labels.append(f"{lbl_path}:{line_num}")
                    continue

                try:
                    xc, yc, w, h = (float(x) for x in parts[1:5])
                except ValueError:
                    issues.append({"file": str(lbl_path), "line": line_num, "error": "Non-numeric bbox coordinates"})
                    continue

                if w <= 0.0 or h <= 0.0:
                    issues.append({"file": str(lbl_path), "line": line_num, "error": f"Zero/negative box size (w={w}, h={h})"})
                    continue

                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    issues.append({"file": str(lbl_path), "line": line_num, "error": "Normalized coordinates outside [0, 1]"})
                    continue

                x_min, x_max = xc - w / 2.0, xc + w / 2.0
                y_min, y_max = yc - h / 2.0, yc + h / 2.0
                if x_min < -1e-4 or x_max > 1.0 + 1e-4 or y_min < -1e-4 or y_max > 1.0 + 1e-4:
                    issues.append({"file": str(lbl_path), "line": line_num, "error": "Box extends outside image boundaries"})
                    continue

                valid_bbox_count += 1

    cross_split_duplicates = 0
    split_names = list(split_hashes.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            cross_split_duplicates += len(split_hashes[split_names[i]] & split_hashes[split_names[j]])

    is_ready = (
        total_images_checked > 0
        and len(issues) == 0
        and len(missing_labels) == 0
        and len(empty_labels) == 0
        and len(polygon_labels) == 0
        and len(corrupt_images) == 0
        and cross_split_duplicates == 0
    )

    report = {
        "dataset_root": str(root),
        "total_images_checked": total_images_checked,
        "valid_bbox_lines": valid_bbox_count,
        "polygon_segmentation_lines": len(polygon_labels),
        "missing_label_files_count": len(missing_labels),
        "empty_label_files_count": len(empty_labels),
        "corrupt_images_count": len(corrupt_images),
        "cross_split_duplicate_images_count": cross_split_duplicates,
        "malformed_bbox_issues_count": len(issues),
        "empty_label_files": empty_labels,
        "sample_issues": issues[:20],
        "is_pure_yolo_detect_ready": is_ready,
    }

    default_out = (
        root / "reports" / "annotation_validation_report.json"
        if (root / "reports").is_dir() or root == DEFAULT_DETECTION_ROOT.resolve()
        else CV_DIR / "reports" / "annotation_validation_report.json"
    )
    out_file = output_path or default_out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """CLI entry point for YOLO annotation validation."""
    parser = argparse.ArgumentParser(description="Validate YOLO object-detection dataset.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DETECTION_ROOT)
    parser.add_argument("--dataset-yaml", type=Path, default=None)
    args = parser.parse_args()

    res = validate_yolo_annotations(dataset_root=args.dataset_root, dataset_yaml_path=args.dataset_yaml)
    print(f"Dataset root: {res['dataset_root']}")
    print(f"Images checked: {res['total_images_checked']} | Valid 5-token bbox lines: {res['valid_bbox_lines']}")
    print(
        f"Polygons: {res['polygon_segmentation_lines']} | Empty: {res['empty_label_files_count']} | "
        f"Corrupt: {res['corrupt_images_count']} | Cross-split dups: {res['cross_split_duplicate_images_count']} | "
        f"Malformed: {res['malformed_bbox_issues_count']}"
    )
    print(f"is_pure_yolo_detect_ready: {res['is_pure_yolo_detect_ready']}")


if __name__ == "__main__":
    main()
