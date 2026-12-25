# E-Waste Vision – Computer Vision Track (CV-1)

## 1. Architecture Overview

`computer_vision/` is a modular pipeline for real-time object detection and virtual segregation, kept completely separate from the existing Phase 1–8 classification backend (`backend/`) and Manus frontend (`client/`).

```text
computer_vision/
├── annotations/
│   ├── dataset_audit.py         # Audits images, formats, duplicates, and label types
│   ├── validate_annotations.py  # Validates YOLO bounding boxes and class IDs
│   └── README.md                # CVAT/Roboflow annotation guide
├── camera/
│   ├── camera_capture.py        # OpenCV VideoCapture prototype & camera probing
│   └── frame_processor.py       # Frame validation, resizing, RGB/BGR, skip, FPS
├── datasets/
│   └── e_waste_detection/
│       └── dataset.yaml         # 12-class YOLO configuration template
├── models/                      # Reserved for CV-2 YOLO weights
├── reports/                     # Generated audit & validation JSON reports
├── runs/                        # Reserved for CV-2 training runs
├── tests/
│   └── test_cv1_foundation.py   # Automated CV-1 unit & validation tests
└── README.md
```

## 2. Dataset Findings

- **Images:** `2,157` total (`640x640`, `JPG`, `0` corrupt, `0` exact duplicates)
- **Classes (`12`):** `Battery_Waste`, `Glass_Waste`, `Keyboard`, `Light_Bulb`, `Medical_Waste`, `Metal_Waste`, `Mobile`, `Mouse`, `Organic_Waste`, `PCB`, `Paper_Waste`, `Plastic_Waste`
- **Annotations:** Mixed YOLO bounding-box (`752` lines) and YOLO polygon segmentation (`1,407` lines), plus `4` empty label files and `6` multi-object images.

## 3. Environment Setup (Windows PowerShell)

For GPU training on **NVIDIA RTX 2050 (4 GB VRAM)** without modifying `backend/.venv`, use the dedicated `computer_vision/.venv`:

```powershell
cd "d:\ml frontend"
.\computer_vision\.venv\Scripts\Activate.ps1
```

## 4. Running CV-1 & CV-2 Tools (Windows PowerShell)

```powershell
# CV-1 / CV-1.5: Audit, convert polygons, and validate detection dataset
python -m computer_vision.annotations.dataset_audit
python -m computer_vision.annotations.convert_polygons_to_boxes
python -m computer_vision.annotations.validate_annotations

# CV-2: Train YOLOv8n (imgsz=640, epochs=30, batch=4, patience=8, CUDA if available)
python -m computer_vision.training.train_yolov8

# CV-2: Evaluate on val and held-out test splits
python -m computer_vision.evaluation.evaluate_yolov8

# CV-2: Run multi-object inference on an image (saves to computer_vision/runs/predictions/)
python -m computer_vision.inference.detect_objects --image "path\to\image.jpg"

# Run all CV-1, CV-1.5, and CV-2 tests
pytest computer_vision/tests -v
```

### Model Checkpoints & Reports

- **Exported Best Checkpoint:** `computer_vision/models/yolov8n_ewaste_best.pt`
- **Training Runs & Curves:** `computer_vision/runs/detect/yolov8n_ewaste_*/`
- **Evaluation Reports:** `computer_vision/reports/yolov8n_evaluation_report.json`, `computer_vision/reports/yolov8n_per_class_metrics.csv`
- **Troubleshooting:** If CUDA OOM occurs on 4 GB VRAM, `train_yolov8.py` automatically retries with `batch=2`. Use `--workers 0` on Windows to avoid multiprocessing DataLoader issues.

## 5. Known Limitations

- **CPU PyTorch Build:** `torch.cuda.is_available()` is `False` (`torch 2.16.0+cpu`). For RTX 2050 GPU training in CV-2, install a CUDA-enabled PyTorch wheel in `backend/.venv`.
- **Mixed Annotation Format:** `1,407` label lines use polygon segmentation (`>5` tokens) rather than 5-token bounding boxes; normalize/convert or re-export as YOLO detection labels before CV-2 training.
- **No Physical Webcam Detected:** Camera probing (`index 0..2`) found no connected webcam in this environment; `CameraCapture` was tested with mocked/diagnostic paths and `FrameProcessor` with image tensors.
