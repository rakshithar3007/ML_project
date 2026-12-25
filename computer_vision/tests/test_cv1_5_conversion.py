"""Automated tests for CV-1.5 polygon-to-bbox conversion and detection dataset validation."""

from pathlib import Path

from PIL import Image
import yaml

from computer_vision.annotations.convert_polygons_to_boxes import run_conversion
from computer_vision.annotations.validate_annotations import validate_yolo_annotations


def _create_mixed_source_dataset(tmp_path: Path) -> Path:
    """Create a temporary mixed bbox + polygon + empty + invalid YOLO dataset."""
    src = tmp_path / "src_ds"
    (src / "train" / "images").mkdir(parents=True)
    (src / "train" / "labels").mkdir(parents=True)
    (src / "valid" / "images").mkdir(parents=True)
    (src / "valid" / "labels").mkdir(parents=True)
    (src / "test" / "images").mkdir(parents=True)
    (src / "test" / "labels").mkdir(parents=True)

    (src / "data.yaml").write_text(
        yaml.safe_dump({"nc": 3, "names": ["Battery_Waste", "Keyboard", "PCB"]}),
        encoding="utf-8",
    )

    # Train: 1 valid bbox, 1 multi-object (1 bbox + 1 polygon), 1 empty, 1 malformed polygon
    Image.new("RGB", (64, 64), (10, 20, 30)).save(src / "train" / "images" / "img1.jpg")
    (src / "train" / "labels" / "img1.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    Image.new("RGB", (64, 64), (20, 30, 40)).save(src / "train" / "images" / "img2_multi.jpg")
    (src / "train" / "labels" / "img2_multi.txt").write_text(
        "1 0.25 0.25 0.2 0.2\n2 0.6 0.6 0.8 0.6 0.8 0.8 0.6 0.8\n",
        encoding="utf-8",
    )

    Image.new("RGB", (64, 64), (30, 40, 50)).save(src / "train" / "images" / "img3_empty.jpg")
    (src / "train" / "labels" / "img3_empty.txt").write_text("", encoding="utf-8")

    Image.new("RGB", (64, 64), (40, 50, 60)).save(src / "train" / "images" / "img4_badpoly.jpg")
    (src / "train" / "labels" / "img4_badpoly.txt").write_text(
        "1 0.5 0.5 0.5 0.5 0.5 0.5\n",  # degenerate zero-area polygon
        encoding="utf-8",
    )

    # Valid -> maps to val
    Image.new("RGB", (64, 64), (50, 60, 70)).save(src / "valid" / "images" / "val1.jpg")
    (src / "valid" / "labels" / "val1.txt").write_text(
        "2 0.2 0.2 0.5 0.2 0.5 0.6 0.2 0.6\n",
        encoding="utf-8",
    )

    # Test
    Image.new("RGB", (64, 64), (60, 70, 80)).save(src / "test" / "images" / "test1.jpg")
    (src / "test" / "labels" / "test1.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    return src


def test_polygon_conversion_and_validation(tmp_path: Path) -> None:
    """Verify polygon conversion, bbox preservation, rejection, and pure YOLO validation."""
    src = _create_mixed_source_dataset(tmp_path)
    dst = tmp_path / "e_waste_detection"

    res = run_conversion(source_root=src, output_root=dst)
    conv = res["conversion_report"]

    assert conv["total_images_scanned"] == 6
    assert conv["total_images_written"] == 4
    assert conv["original_bboxes_preserved"] == 3
    assert conv["polygon_annotations_converted"] == 2
    assert conv["rejected_annotations_count"] == 1
    assert conv["excluded_for_manual_review_count"] == 2
    assert conv["splits"]["train"]["images"] == 2
    assert conv["splits"]["val"]["images"] == 1
    assert conv["splits"]["test"]["images"] == 1

    # Check converted polygon coordinates in val1.txt: [0.2..0.5] -> xc=0.35, w=0.30; [0.2..0.6] -> yc=0.40, h=0.40
    val_lbl = (dst / "labels" / "val" / "val1.txt").read_text(encoding="utf-8").strip().split()
    assert len(val_lbl) == 5
    assert val_lbl[0] == "2"
    assert abs(float(val_lbl[1]) - 0.35) < 1e-5
    assert abs(float(val_lbl[2]) - 0.40) < 1e-5
    assert abs(float(val_lbl[3]) - 0.30) < 1e-5
    assert abs(float(val_lbl[4]) - 0.40) < 1e-5

    # Validate converted dataset
    val_report = validate_yolo_annotations(dataset_root=dst)
    assert val_report["is_pure_yolo_detect_ready"] is True
    assert val_report["polygon_segmentation_lines"] == 0
    assert val_report["empty_label_files_count"] == 0
    assert val_report["corrupt_images_count"] == 0
    assert val_report["cross_split_duplicate_images_count"] == 0

    # Check generated reports exist
    assert (dst / "reports" / "annotation_conversion_report.json").is_file()
    assert (dst / "reports" / "detection_dataset_report.json").is_file()
    assert (dst / "reports" / "manual_review_report.json").is_file()
