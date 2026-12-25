"""Dataset audit script for the Computer Vision track (read-only on original dataset)."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import yaml

CV_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CV_DIR.parent
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dataset_audit(
    dataset_root: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Audit images, formats, dimensions, duplicates, and annotation types without modifying source files."""
    root = (dataset_root or REPO_ROOT).resolve()
    data_yaml_path = root / "data.yaml"
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml not found at {data_yaml_path}")

    data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
    class_names: list[str] = list(data_cfg.get("names", []))

    total_images = 0
    corrupt_images: list[str] = []
    formats: Counter[str] = Counter()
    dimensions: Counter[str] = Counter()
    sha_counts: Counter[str] = Counter()
    class_object_counts: Counter[str] = Counter()
    split_summary: dict[str, dict[str, int]] = {}

    bbox_lines = 0
    polygon_lines = 0
    empty_label_files = 0
    missing_label_files = 0
    multi_object_images = 0

    for split in ("train", "valid", "test"):
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        if not img_dir.is_dir():
            continue

        split_imgs = 0
        split_boxes = 0
        split_polys = 0
        split_empty = 0

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_EXTS:
                continue
            total_images += 1
            split_imgs += 1

            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    formats[str(img.format or img_path.suffix).upper()] += 1
                    dimensions[f"{img.width}x{img.height}"] += 1
                sha_counts[_sha256(img_path)] += 1
            except (UnidentifiedImageError, OSError):
                corrupt_images.append(str(img_path))

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                missing_label_files += 1
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_label_files += 1
                split_empty += 1
                continue

            if len(lines) > 1:
                multi_object_images += 1

            for ln in lines:
                tokens = ln.split()
                cls_idx = int(float(tokens[0]))
                if 0 <= cls_idx < len(class_names):
                    class_object_counts[class_names[cls_idx]] += 1
                if len(tokens) == 5:
                    bbox_lines += 1
                    split_boxes += 1
                elif len(tokens) > 5:
                    polygon_lines += 1
                    split_polys += 1

        split_summary[split] = {
            "images": split_imgs,
            "bbox_annotations": split_boxes,
            "polygon_annotations": split_polys,
            "empty_labels": split_empty,
        }

    exact_duplicates = sum(cnt - 1 for cnt in sha_counts.values() if cnt > 1)
    annotation_type = (
        "mixed_yolo_bbox_and_polygon_segmentation"
        if bbox_lines > 0 and polygon_lines > 0
        else ("yolo_object_detection" if bbox_lines > 0 else "yolo_polygon_segmentation")
    )

    report = {
        "dataset_root": str(root),
        "total_images": total_images,
        "corrupt_images_count": len(corrupt_images),
        "exact_duplicate_count": exact_duplicates,
        "num_classes": len(class_names),
        "class_names": class_names,
        "class_object_counts": {name: class_object_counts.get(name, 0) for name in class_names},
        "image_formats": dict(formats),
        "image_dimensions": dict(dimensions),
        "annotation_audit": {
            "annotation_type": annotation_type,
            "has_bounding_boxes": bbox_lines > 0,
            "bbox_annotation_lines": bbox_lines,
            "polygon_segmentation_lines": polygon_lines,
            "empty_label_files": empty_label_files,
            "missing_label_files": missing_label_files,
            "multi_object_images": multi_object_images,
            "ready_for_yolo_detect_without_conversion": polygon_lines == 0 and empty_label_files == 0,
        },
        "splits": split_summary,
    }

    out_file = output_path or (CV_DIR / "reports" / "dataset_audit_report.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_dataset_audit()
    print(f"Total images: {res['total_images']} | Classes: {res['num_classes']}")
    print(f"Annotation type: {res['annotation_audit']['annotation_type']}")
    print(
        f"BBox lines: {res['annotation_audit']['bbox_annotation_lines']}, "
        f"Polygon lines: {res['annotation_audit']['polygon_segmentation_lines']}, "
        f"Empty: {res['annotation_audit']['empty_label_files']}, "
        f"Multi-object images: {res['annotation_audit']['multi_object_images']}"
    )
