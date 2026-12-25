"""Automated tests for CV-2 YOLOv8n inference, class mapping, and error handling."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from computer_vision.inference.detect_objects import detect_objects

CV_DIR = Path(__file__).resolve().parents[1]
DATASET_YAML = CV_DIR / "datasets" / "e_waste_detection" / "dataset.yaml"


def test_dataset_yaml_class_mapping() -> None:
    """Verify dataset.yaml preserves all 12 classes."""
    cfg = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8"))
    assert cfg["nc"] == 12
    assert len(cfg["names"]) == 12
    assert cfg["names"][0] == "Battery_Waste"
    assert cfg["names"][9] == "PCB"
    assert cfg["names"][11] == "Plastic_Waste"


def test_detect_objects_missing_weights_and_invalid_image(tmp_path: Path) -> None:
    """Verify clear FileNotFoundError and ValueError for missing weights and invalid images."""
    valid_img = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(valid_img)

    # Missing model weights
    with pytest.raises(FileNotFoundError, match="Model weights not found"):
        detect_objects(image_path=valid_img, weights_path=tmp_path / "missing.pt")

    # Dummy weights file exists, but image is missing
    dummy_pt = tmp_path / "best.pt"
    dummy_pt.write_bytes(b"dummy")
    with pytest.raises(FileNotFoundError, match="Image file not found"):
        detect_objects(image_path=tmp_path / "no_image.jpg", weights_path=dummy_pt)

    # Corrupt image bytes
    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"not-a-valid-image")
    with pytest.raises(ValueError, match="Invalid or corrupt image"):
        detect_objects(image_path=corrupt_img, weights_path=dummy_pt)


def test_detect_objects_output_structure_and_annotated_image(tmp_path: Path) -> None:
    """Verify detect_objects returns class names, confidences, bbox_xyxy, and saves annotated image."""
    img_path = tmp_path / "test_pcb.jpg"
    Image.new("RGB", (128, 128), (40, 80, 120)).save(img_path)
    dummy_pt = tmp_path / "best.pt"
    dummy_pt.write_bytes(b"dummy")
    pred_dir = tmp_path / "preds"

    mock_box = SimpleNamespace(
        cls=torch.tensor([9]),
        conf=torch.tensor([0.88]),
        xyxy=torch.tensor([[10.0, 20.0, 110.0, 100.0]]),
    )
    mock_result = MagicMock()
    mock_result.names = {9: "PCB", 0: "Battery_Waste"}
    mock_result.boxes = [mock_box]
    mock_result.plot.return_value = np.zeros((128, 128, 3), dtype=np.uint8)

    mock_model = MagicMock()
    mock_model.predict.return_value = [mock_result]

    with patch("computer_vision.inference.detect_objects.YOLO", return_value=mock_model):
        res = detect_objects(
            image_path=img_path,
            weights_path=dummy_pt,
            save_dir=pred_dir,
            device="cpu",
        )

    assert res["num_detections"] == 1
    assert res["detections"][0]["class_id"] == 9
    assert res["detections"][0]["class_name"] == "PCB"
    assert res["detections"][0]["confidence"] == 0.88
    assert res["detections"][0]["bbox_xyxy"] == [10.0, 20.0, 110.0, 100.0]
    assert Path(res["annotated_image_path"]).is_file()
