"""Convert mixed YOLO polygon/bbox annotations into a clean YOLO object-detection dataset."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from typing import Any

import yaml

CV_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CV_DIR.parent
DEFAULT_OUTPUT_DATASET = CV_DIR / "datasets" / "e_waste_detection"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_DOMAIN_GROUPS = {
    "electronic_waste": ["Battery_Waste", "Keyboard", "Light_Bulb", "Mobile", "Mouse", "PCB"],
    "general_recyclable_materials": ["Glass_Waste", "Metal_Waste", "Paper_Waste", "Plastic_Waste"],
    "other_waste": ["Medical_Waste", "Organic_Waste"],
}

EMPTY_LABEL_INVESTIGATION = {
    "IMG_20250803_220115": {
        "classification": "missing_annotations",
        "observation": "Image depicts a mobile phone on a green background; label file is empty across 3 augmented variants in train.",
        "action": "Excluded from detection dataset; requires manual bounding-box annotation before inclusion.",
    },
    "IMG_20250822_230556": {
        "classification": "uncertain_requiring_manual_review",
        "observation": "Image depicts white cloth/gauze-like material on a green background in test; label file is empty.",
        "action": "Excluded from detection dataset; requires manual label verification.",
    },
}


def _convert_polygon_tokens(tokens: list[str], num_classes: int) -> tuple[str | None, str | None]:
    """Convert polygon tokens [cls_id, x1, y1, ...] to 5-token YOLO bbox string."""
    try:
        cls_id = int(float(tokens[0]))
    except ValueError:
        return None, f"Non-integer class ID: {tokens[0]}"

    if cls_id < 0 or cls_id >= num_classes:
        return None, f"Class ID {cls_id} out of range [0, {num_classes - 1}]"

    coords_raw = tokens[1:]
    if len(coords_raw) < 6 or len(coords_raw) % 2 != 0:
        return None, f"Invalid polygon coordinate count ({len(coords_raw)})"

    try:
        coords = [float(v) for v in coords_raw]
    except ValueError:
        return None, "Non-numeric polygon coordinates"

    xs = coords[0::2]
    ys = coords[1::2]

    if min(xs) < -1e-4 or max(xs) > 1.0 + 1e-4 or min(ys) < -1e-4 or max(ys) > 1.0 + 1e-4:
        return None, "Polygon coordinates outside normalized [0, 1] bounds"

    x_min = max(0.0, min(xs))
    x_max = min(1.0, max(xs))
    y_min = max(0.0, min(ys))
    y_max = min(1.0, max(ys))

    w = x_max - x_min
    h = y_max - y_min
    if w <= 1e-6 or h <= 1e-6:
        return None, f"Degenerate polygon bounding box (w={w:.6f}, h={h:.6f})"

    xc = (x_min + x_max) / 2.0
    yc = (y_min + y_max) / 2.0
    return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}", None


def _validate_bbox_tokens(tokens: list[str], num_classes: int) -> tuple[str | None, str | None]:
    """Validate an existing 5-token YOLO bounding-box line."""
    try:
        cls_id = int(float(tokens[0]))
        xc, yc, w, h = (float(v) for v in tokens[1:5])
    except ValueError:
        return None, "Malformed numeric values in 5-token bbox"

    if cls_id < 0 or cls_id >= num_classes:
        return None, f"Class ID {cls_id} out of range [0, {num_classes - 1}]"
    if w <= 0.0 or h <= 0.0:
        return None, f"Non-positive bbox dimensions (w={w}, h={h})"
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return None, "BBox coordinates outside [0, 1]"
    if (xc - w / 2.0) < -1e-4 or (xc + w / 2.0) > 1.0 + 1e-4 or (yc - h / 2.0) < -1e-4 or (yc + h / 2.0) > 1.0 + 1e-4:
        return None, "BBox extends outside image boundaries"

    return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}", None


def run_conversion(
    source_root: Path | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Convert polygons to YOLO boxes and write clean dataset under e_waste_detection/."""
    src = (source_root or REPO_ROOT).resolve()
    dst = (output_root or DEFAULT_OUTPUT_DATASET).resolve()

    data_yaml_path = src / "data.yaml"
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"Source data.yaml not found at {data_yaml_path}")

    data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
    class_names: list[str] = list(data_cfg["names"])
    num_classes = len(class_names)

    # Write clean dataset.yaml preserving exact class IDs and names
    dst.mkdir(parents=True, exist_ok=True)
    reports_dir = dst / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    target_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": num_classes,
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    (dst / "dataset.yaml").write_text(yaml.safe_dump(target_yaml, sort_keys=False), encoding="utf-8")

    total_scanned = 0
    preserved_boxes = 0
    converted_polygons = 0
    rejected_annotations: list[dict[str, Any]] = []
    manual_review_items: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}
    class_box_counts: Counter[str] = Counter()
    multi_object_images = 0

    for src_split, dst_split in (("train", "train"), ("valid", "val"), ("test", "test")):
        src_img_dir = src / src_split / "images"
        src_lbl_dir = src / src_split / "labels"
        if not src_img_dir.is_dir():
            continue

        dst_img_dir = dst / "images" / dst_split
        dst_lbl_dir = dst / "labels" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        kept_imgs = 0
        kept_boxes = 0

        for img_path in sorted(src_img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_EXTS:
                continue
            total_scanned += 1
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"

            if not lbl_path.is_file():
                manual_review_items.append(
                    {
                        "split": src_split,
                        "image_path": str(img_path),
                        "label_path": None,
                        "classification": "missing_label_file",
                        "action": "Excluded from detection dataset.",
                    }
                )
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                matched_note = next(
                    (v for k, v in EMPTY_LABEL_INVESTIGATION.items() if k in img_path.stem),
                    {
                        "classification": "uncertain_requiring_manual_review",
                        "observation": "Empty annotation file.",
                        "action": "Excluded from detection dataset.",
                    },
                )
                manual_review_items.append(
                    {
                        "split": src_split,
                        "image_path": str(img_path),
                        "label_path": str(lbl_path),
                        **matched_note,
                    }
                )
                continue

            out_lines: list[str] = []
            for line_num, line in enumerate(lines, start=1):
                tokens = line.split()
                if len(tokens) == 5:
                    converted, err = _validate_bbox_tokens(tokens, num_classes)
                    if converted is not None:
                        preserved_boxes += 1
                        out_lines.append(converted)
                    else:
                        rejected_annotations.append(
                            {"label_file": str(lbl_path), "line": line_num, "type": "bbox", "reason": err}
                        )
                elif len(tokens) > 5:
                    converted, err = _convert_polygon_tokens(tokens, num_classes)
                    if converted is not None:
                        converted_polygons += 1
                        out_lines.append(converted)
                    else:
                        rejected_annotations.append(
                            {"label_file": str(lbl_path), "line": line_num, "type": "polygon", "reason": err}
                        )
                else:
                    rejected_annotations.append(
                        {"label_file": str(lbl_path), "line": line_num, "type": "unknown", "reason": "Fewer than 5 tokens"}
                    )

            if not out_lines:
                manual_review_items.append(
                    {
                        "split": src_split,
                        "image_path": str(img_path),
                        "label_path": str(lbl_path),
                        "classification": "all_annotations_rejected",
                        "action": "Excluded from detection dataset.",
                    }
                )
                continue

            if len(out_lines) > 1:
                multi_object_images += 1

            for ln in out_lines:
                cls_id = int(ln.split()[0])
                class_box_counts[class_names[cls_id]] += 1

            shutil.copy2(img_path, dst_img_dir / img_path.name)
            (dst_lbl_dir / f"{img_path.stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            kept_imgs += 1
            kept_boxes += len(out_lines)

        split_counts[dst_split] = {"images": kept_imgs, "boxes": kept_boxes}

    conversion_report = {
        "source_root": str(src),
        "output_dataset_root": str(dst),
        "total_images_scanned": total_scanned,
        "total_images_written": sum(v["images"] for v in split_counts.values()),
        "original_bboxes_preserved": preserved_boxes,
        "polygon_annotations_converted": converted_polygons,
        "rejected_annotations_count": len(rejected_annotations),
        "rejected_annotations": rejected_annotations,
        "excluded_for_manual_review_count": len(manual_review_items),
        "splits": split_counts,
    }
    (reports_dir / "annotation_conversion_report.json").write_text(
        json.dumps(conversion_report, indent=2), encoding="utf-8"
    )

    dataset_report = {
        "num_classes": num_classes,
        "class_mapping": {str(idx): name for idx, name in enumerate(class_names)},
        "class_domain_grouping": CLASS_DOMAIN_GROUPS,
        "splits": split_counts,
        "class_box_counts": {name: class_box_counts.get(name, 0) for name in class_names},
        "multi_object_images_count": multi_object_images,
        "multi_object_limitation_assessment": (
            f"Only {multi_object_images} images contain multiple objects (all in train; 0 in val/test). "
            "For realistic conveyor/bin sorting simulation with overlapping e-waste items, additional "
            "multi-object cluttered scenes should be captured and manually annotated in CVAT/Roboflow."
        ),
    }
    (reports_dir / "detection_dataset_report.json").write_text(
        json.dumps(dataset_report, indent=2), encoding="utf-8"
    )

    manual_report = {
        "total_items_requiring_review": len(manual_review_items),
        "items": manual_review_items,
    }
    (reports_dir / "manual_review_report.json").write_text(
        json.dumps(manual_report, indent=2), encoding="utf-8"
    )

    return {
        "conversion_report": conversion_report,
        "dataset_report": dataset_report,
        "manual_review_report": manual_report,
    }


def main() -> None:
    """CLI entry point for polygon-to-bbox dataset conversion."""
    parser = argparse.ArgumentParser(description="Convert YOLO polygon annotations to 5-token bounding boxes.")
    parser.add_argument("--source", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DATASET)
    args = parser.parse_args()

    res = run_conversion(source_root=args.source, output_root=args.output)
    conv = res["conversion_report"]
    print(f"Scanned: {conv['total_images_scanned']} | Written: {conv['total_images_written']}")
    print(f"Preserved bboxes: {conv['original_bboxes_preserved']} | Converted polygons: {conv['polygon_annotations_converted']}")
    print(f"Rejected: {conv['rejected_annotations_count']} | Manual review excluded: {conv['excluded_for_manual_review_count']}")
    print(f"Splits: {conv['splits']}")


if __name__ == "__main__":
    main()
