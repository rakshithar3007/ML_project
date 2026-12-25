"""Automated tests for CV-1 dataset audit, annotation validation, frame processor, and camera."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import pytest
import yaml

from computer_vision.annotations.dataset_audit import run_dataset_audit
from computer_vision.annotations.validate_annotations import validate_yolo_annotations
from computer_vision.camera.camera_capture import CameraCapture, CameraConfig, detect_available_cameras
from computer_vision.camera.frame_processor import FrameProcessor


def _create_mini_yolo_dataset(tmp_path: Path) -> Path:
    """Create a small temporary YOLO dataset with valid, empty, polygon, and invalid labels."""
    (tmp_path / "data.yaml").write_text(
        yaml.safe_dump({"nc": 3, "names": ["Battery_Waste", "Keyboard", "PCB"]}),
        encoding="utf-8",
    )
    img_dir = tmp_path / "train" / "images"
    lbl_dir = tmp_path / "train" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Valid 5-token bbox
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img_dir / "valid.jpg")
    (lbl_dir / "valid.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    # 2. Empty label file
    Image.new("RGB", (64, 64), (40, 50, 60)).save(img_dir / "empty.jpg")
    (lbl_dir / "empty.txt").write_text("", encoding="utf-8")

    # 3. Polygon segmentation (>5 tokens)
    Image.new("RGB", (64, 64), (70, 80, 90)).save(img_dir / "poly.jpg")
    (lbl_dir / "poly.txt").write_text("1 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n", encoding="utf-8")

    # 4. Malformed bbox (out-of-range class + zero width)
    Image.new("RGB", (64, 64), (100, 110, 120)).save(img_dir / "bad.jpg")
    (lbl_dir / "bad.txt").write_text("9 0.5 0.5 0.4 0.4\n2 0.5 0.5 0.0 0.4\n", encoding="utf-8")

    return tmp_path


def test_dataset_audit_and_class_mapping(tmp_path: Path) -> None:
    """Verify dataset audit counts images, formats, dimensions, and annotation types."""
    ds_root = _create_mini_yolo_dataset(tmp_path)
    out_file = tmp_path / "audit.json"
    report = run_dataset_audit(dataset_root=ds_root, output_path=out_file)

    assert out_file.is_file()
    assert report["total_images"] == 4
    assert report["num_classes"] == 3
    assert report["class_names"] == ["Battery_Waste", "Keyboard", "PCB"]
    assert report["annotation_audit"]["bbox_annotation_lines"] == 3
    assert report["annotation_audit"]["polygon_segmentation_lines"] == 1
    assert report["annotation_audit"]["empty_label_files"] == 1


def test_annotation_validator_detects_issues(tmp_path: Path) -> None:
    """Verify validator detects invalid class IDs, zero-width boxes, polygons, and empty files."""
    ds_root = _create_mini_yolo_dataset(tmp_path)
    out_file = tmp_path / "val_report.json"
    report = validate_yolo_annotations(dataset_root=ds_root, output_path=out_file)

    assert out_file.is_file()
    assert report["total_images_checked"] == 4
    assert report["valid_bbox_lines"] == 1
    assert report["polygon_segmentation_lines"] == 1
    assert report["empty_label_files_count"] == 1
    assert report["malformed_bbox_issues_count"] == 2
    assert report["is_pure_yolo_detect_ready"] is False


def test_frame_processor_utilities() -> None:
    """Verify frame validation, resizing, BGR/RGB conversion, frame skipping, and FPS."""
    proc = FrameProcessor(target_width=320, target_height=240, frame_skip=1)
    assert proc.validate_frame(None) is False
    assert proc.validate_frame(np.zeros((10, 10), dtype=np.uint8)) is False

    frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_bgr[:, :, 2] = 255  # Red in BGR
    assert proc.validate_frame(frame_bgr) is True
    assert proc.get_dimensions(frame_bgr) == (640, 480, 3)

    resized = proc.resize_frame(frame_bgr)
    assert resized.shape == (240, 320, 3)

    rgb = proc.bgr_to_rgb(resized)
    assert rgb[0, 0, 0] == 255 and rgb[0, 0, 2] == 0
    back_bgr = proc.rgb_to_bgr(rgb)
    assert back_bgr[0, 0, 2] == 255

    assert proc.should_process_frame() is True
    assert proc.should_process_frame() is False
    assert proc.should_process_frame() is True
    assert proc.tick_fps() >= 0.0


def test_camera_capture_unavailable_and_mocked_release() -> None:
    """Verify camera error handling when unavailable and proper resource release when mocked."""
    mock_cap_fail = MagicMock()
    mock_cap_fail.isOpened.return_value = False
    with patch("computer_vision.camera.camera_capture.cv2.VideoCapture", return_value=mock_cap_fail):
        assert detect_available_cameras(max_index=1) == []
        with pytest.raises(RuntimeError, match="Unable to open camera"):
            with CameraCapture(CameraConfig(camera_index=0)):
                pass
        mock_cap_fail.release.assert_called()

    mock_cap_ok = MagicMock()
    mock_cap_ok.isOpened.return_value = True
    mock_cap_ok.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
    with patch("computer_vision.camera.camera_capture.cv2.VideoCapture", return_value=mock_cap_ok):
        with CameraCapture(CameraConfig(camera_index=0)) as cam:
            frame = cam.read_frame()
            assert frame.shape == (480, 640, 3)
        mock_cap_ok.release.assert_called_once()
